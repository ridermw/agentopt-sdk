"""Deterministic verifiers and EvalOpt-style structured rubric evaluators."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from hammer.auth import configure_session_account, make_copilot_client
from hammer.bash import resolve_shell, run_bash_sync
from hammer.config import copilot_state_dir, default_account
from hammer.media import images_to_blob_attachments
from hammer.sandbox import SandboxConfig
from hammer.tasks import EvalTask


@dataclass
class EvalScore:
    """Outcome of scoring one task trajectory or candidate output."""

    hard: float  # 0.0 or 1.0 (or pass fraction)
    soft: float  # continuous utility / partial credit
    rationale: str
    observations: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hard": self.hard,
            "soft": self.soft,
            "rationale": self.rationale,
            "observations": self.observations,
            "details": self.details,
        }


# --------------------------------------------------------------------------- #
# Deterministic verifiers
# --------------------------------------------------------------------------- #

def _normalize_tokens(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return " ".join(cleaned.split())


def score_exact_match(reference: str, reply: str) -> EvalScore:
    ref_norm = _normalize_tokens(reference)
    rep_norm = _normalize_tokens(reply)
    if not ref_norm:
        return EvalScore(0.0, 0.0, "empty reference")
    hit = f" {ref_norm} " in f" {rep_norm} "
    ref_words = {w for w in ref_norm.split() if len(w) > 2}
    rep_words = set(rep_norm.split())
    soft = 1.0 if hit else (len(ref_words & rep_words) / len(ref_words) if ref_words else 0.0)
    return EvalScore(1.0 if hit else 0.0, round(soft, 4), f"exact_match={hit}")


def _score_contains(spec: dict[str, Any], reply: str) -> EvalScore:
    required = list(spec.get("required") or ([] if "substring" not in spec else [spec["substring"]]))
    forbidden = list(spec.get("forbidden") or [])
    case_sensitive = bool(spec.get("case_sensitive", False))
    haystack = reply if case_sensitive else reply.lower()

    missing = [s for s in required if (s if case_sensitive else s.lower()) not in haystack]
    present_bad = [s for s in forbidden if (s if case_sensitive else s.lower()) in haystack]
    total_checks = max(len(required) + len(forbidden), 1)
    passed = total_checks - len(missing) - len(present_bad)
    hard = 1.0 if (not missing and not present_bad) else 0.0
    soft = round(passed / total_checks, 4)
    parts = [p for p in (f"missing={missing}" if missing else "", f"forbidden_found={present_bad}" if present_bad else "") if p]
    return EvalScore(hard, soft, "; ".join(parts) or "all substring checks passed")


def _score_regex(spec: dict[str, Any], reply: str) -> EvalScore:
    pattern = str(spec["pattern"])
    flags = 0 if spec.get("case_sensitive", False) else re.IGNORECASE
    matched = bool(re.search(pattern, reply, flags))
    return EvalScore(1.0 if matched else 0.0, 1.0 if matched else 0.0, f"regex matched={matched}")


def _score_shell(
    spec: dict[str, Any],
    workdir: Path,
    *,
    sandbox: SandboxConfig | None = None,
    copilot_home: Path | None = None,
) -> EvalScore:
    shell_choice = spec.get("shell", "auto")
    cmd = str(spec["command"])
    # Optional PowerShell variant so one suite runs natively on POSIX (bash) and Windows (PowerShell).
    if spec.get("command_powershell") and resolve_shell(shell_choice).is_powershell:
        cmd = str(spec["command_powershell"])
    timeout_s = int(spec.get("timeout_s") or 60)
    res = run_bash_sync(
        cmd,
        workdir=workdir,
        timeout_s=timeout_s,
        shell=shell_choice,
        sandbox=sandbox,
        copilot_home=copilot_home,
    )
    passed = (not res.timed_out) and (res.exit_code == 0)
    snippet = (res.raw_output or "").strip()[:400]
    reason = f"shell verifier exit={res.exit_code}" + (f": {snippet}" if snippet else "")
    return EvalScore(
        1.0 if passed else 0.0,
        1.0 if passed else 0.0,
        reason,
        details={"exit_code": res.exit_code, "timed_out": res.timed_out, "output": res.raw_output[:2000]},
    )


def _score_composite(
    task: EvalTask,
    spec: dict[str, Any],
    *,
    reply: str,
    workdir: Path,
    trajectory_events: list[dict[str, Any]] | None,
    skills_read: list[str] | None,
    sandbox: SandboxConfig | None = None,
    copilot_home: Path | None = None,
) -> EvalScore:
    sub_specs = list(spec.get("checks") or [])
    if not sub_specs:
        return EvalScore(0.0, 0.0, "empty composite verifier")
    scores: list[EvalScore] = []
    for sub in sub_specs:
        sub_task = EvalTask(id=task.id, prompt=task.prompt, reference=task.reference, verifier=sub)
        score = score_deterministic(
            sub_task,
            reply=reply,
            workdir=workdir,
            trajectory_events=trajectory_events,
            skills_read=skills_read,
            sandbox=sandbox,
            copilot_home=copilot_home,
        )
        if score is not None:
            scores.append(score)
    hard = 1.0 if all(s.hard >= 1.0 for s in scores) else 0.0
    soft = round(sum(s.soft for s in scores) / len(scores), 4) if scores else 0.0
    return EvalScore(hard, soft, " | ".join(s.rationale for s in scores))


def _score_skill_used(spec: dict[str, Any], skills_read: list[str] | None) -> EvalScore:
    expected = list(spec.get("skills") or [])
    used = set(skills_read or [])
    missing = [s for s in expected if s not in used]
    ok = not missing
    return EvalScore(1.0 if ok else 0.0, 1.0 if ok else 0.0, f"skills_used={sorted(used)} missing={missing}")


def _score_tool_called(spec: dict[str, Any], trajectory_events: list[dict[str, Any]] | None) -> EvalScore:
    expected = list(spec.get("tools") or [])
    called = {str(e.get("tool")) for e in (trajectory_events or []) if e.get("kind") == "tool_call"}
    # The single shell tool is "bash" on POSIX and "powershell" on Windows: treat them as one.
    shell_tools = {"bash", "powershell"}
    missing = [
        t for t in expected
        if t not in called and not (t in shell_tools and called & shell_tools)
    ]
    ok = not missing
    return EvalScore(1.0 if ok else 0.0, 1.0 if ok else 0.0, f"tools_called={sorted(called)} missing={missing}")


def score_deterministic(
    task: EvalTask,
    *,
    reply: str,
    workdir: Path,
    trajectory_events: list[dict[str, Any]] | None = None,
    skills_read: list[str] | None = None,
    sandbox: SandboxConfig | None = None,
    copilot_home: Path | None = None,
) -> EvalScore | None:
    """Run any deterministic verifier configured on *task*, or return None if none is defined."""
    spec = task.verifier
    if spec is None:
        return score_exact_match(task.reference, reply) if task.reference is not None else None

    kind = str(spec.get("type") or "").lower()
    if kind == "exact":
        return score_exact_match(str(spec.get("expected") or task.reference or ""), reply)
    if kind == "contains":
        return _score_contains(spec, reply)
    if kind == "regex":
        return _score_regex(spec, reply)
    if kind == "shell":
        return _score_shell(spec, workdir, sandbox=sandbox, copilot_home=copilot_home)
    if kind == "composite":
        return _score_composite(
            task, spec, reply=reply, workdir=workdir,
            trajectory_events=trajectory_events, skills_read=skills_read,
            sandbox=sandbox, copilot_home=copilot_home,
        )
    if kind == "skill_used":
        return _score_skill_used(spec, skills_read)
    if kind == "tool_called":
        return _score_tool_called(spec, trajectory_events)
    raise ValueError(f"Unknown deterministic verifier type: {kind!r}")


# --------------------------------------------------------------------------- #
# EvalOpt-style structured evaluator spec (observations -> preference program)
# --------------------------------------------------------------------------- #

def object_schema(**properties: dict[str, Any]) -> dict[str, Any]:
    """A closed JSON object with required properties, as expected by strict providers."""
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def array_schema(items: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "items": items}


@dataclass
class ObservationField:
    """One observable quality dimension recorded about a single candidate output."""

    name: str
    description: str
    levels: list[str]  # ordered discrete levels, e.g. ["low", "medium", "high"] or ["no", "yes"]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ObservationField":
        return cls(
            name=str(data["name"]),
            description=str(data.get("description") or ""),
            levels=[str(x) for x in data["levels"]],
        )

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "levels": list(self.levels)}


@dataclass
class ScoringRule:
    """Maps an observation field's discrete level to a numeric utility contribution."""

    field: str
    weights: dict[str, float]
    when_tag: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScoringRule":
        return cls(
            field=str(data["field"]),
            weights={str(k): float(v) for k, v in (data.get("weights") or {}).items()},
            when_tag=data.get("when_tag"),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"field": self.field, "weights": dict(self.weights)}
        if self.when_tag is not None:
            out["when_tag"] = self.when_tag
        return out


@dataclass
class EvaluatorSpec:
    """Serializable EvalOpt-style evaluator specification."""

    domain: str
    observations: list[ObservationField]
    scoring_rules: list[ScoringRule]
    pass_threshold: float = 0.0
    model: str | None = None
    instructions: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvaluatorSpec":
        return cls(
            domain=str(data.get("domain") or "general"),
            observations=[ObservationField.from_dict(o) for o in data.get("observations") or []],
            scoring_rules=[ScoringRule.from_dict(r) for r in data.get("scoring_rules") or []],
            pass_threshold=float(data.get("pass_threshold", 0.0)),
            model=data.get("model"),
            instructions=str(data.get("instructions") or ""),
        )

    @classmethod
    def load(cls, path: Path) -> "EvaluatorSpec":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "domain": self.domain,
            "observations": [o.to_dict() for o in self.observations],
            "scoring_rules": [r.to_dict() for r in self.scoring_rules],
            "pass_threshold": self.pass_threshold,
        }
        if self.model is not None:
            out["model"] = self.model
        if self.instructions:
            out["instructions"] = self.instructions
        return out

    def compute_utility(self, observed: dict[str, str], *, tags: list[str] | None = None) -> float:
        """Deterministically evaluate the preference program over recorded observations."""
        tag_set = set(tags or [])
        total = 0.0
        for rule in self.scoring_rules:
            if rule.when_tag and rule.when_tag not in tag_set:
                continue
            val = observed.get(rule.field)
            if val is not None and str(val) in rule.weights:
                total += float(rule.weights[str(val)])
        return round(total, 6)

    def build_observation_schema(self) -> dict[str, Any]:
        levels = {o.name: {"type": "string", "enum": list(o.levels)} for o in self.observations}
        return object_schema(
            observations=object_schema(**levels),
            evidence=object_schema(**{o.name: {"type": "string"} for o in self.observations}),
        )

    def build_observation_prompt(self, task_text: str, candidate_text: str) -> str:
        """Build a strict JSON-only prompt asking a judge model to record each observation."""
        field_lines = []
        for obs in self.observations:
            levels = ", ".join(json.dumps(lvl) for lvl in obs.levels)
            field_lines.append(f"- {obs.name} (allowed values: [{levels}]): {obs.description}")
        extra = f"\nDomain guidance:\n{self.instructions}\n" if self.instructions else ""
        return (
            f"You are an objective evaluator for the '{self.domain}' domain.\n"
            "Inspect the task and candidate output, then record each observation field below.\n"
            f"{extra}\n"
            "Observation fields:\n"
            + "\n".join(field_lines)
            + "\n\nRespond ONLY with a single valid JSON object matching:\n"
            '{"observations": {"<field_name>": "<allowed_level>", ...}, "evidence": {"<field_name>": "<short justification>"}}\n\n'
            f"=== TASK ===\n{task_text}\n\n"
            f"=== CANDIDATE OUTPUT ===\n{candidate_text}\n"
        )


def extract_json_object(raw: str) -> dict[str, Any]:
    """Extract the first JSON object from a model reply (handling optional markdown fences)."""
    text = (raw or "").strip()
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text, idx)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Model reply did not contain a valid JSON object: {text[:240]!r}")


async def _call_compatible(method: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Drop unsupported optional keywords at binding time. Never replay a started turn."""
    while True:
        try:
            pending = method(*args, **kwargs)
        except TypeError as exc:
            key = next((k for k in kwargs if f"unexpected keyword argument '{k}'" in str(exc)), None)
            droppable = (
                key in ("response_schema", "timeout")
                or (key in ("model", "images", "attachments", "workdir") and kwargs[key] is None)
            )
            if not droppable:
                raise
            del kwargs[key]
        else:
            return await pending


async def complete_with_schema(
    caller: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    schema: dict[str, Any],
    model: str | None = None,
    images: Sequence[str | Path] | None = None,
    workdir: Path | None = None,
) -> str:
    """Request structured text while retaining support for plain text callers."""
    extra: dict[str, Any] = {}
    if images:
        extra["images"] = images
        if workdir is not None:
            extra["workdir"] = workdir
    return await _call_compatible(
        caller.complete,
        system_prompt,
        user_prompt,
        model=model,
        response_schema=schema,
        **extra,
    )


class CopilotSdkTextCaller:
    """Lightweight single-turn text caller backed by CopilotClient(mode='empty', no tools).

    Reused by CopilotJudge, EvalOpt evolution, and Phase 3 SkillOpt reflection/editing.
    """

    def __init__(
        self,
        *,
        model: str = "auto",
        copilot_home: Path | None = None,
        account: str | None = None,
        fetch_managed_settings: bool = True,
        client_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.model = model
        self.copilot_home = copilot_home
        self.account = account or default_account()
        self.fetch_managed_settings = fetch_managed_settings
        self._client_factory = client_factory or make_copilot_client
        self._client: Any | None = None

    async def start(self) -> None:
        if self._client is None:
            self._client = self._client_factory(copilot_state_dir(self.copilot_home))
            await self._client.start()

    async def close(self) -> None:
        if self._client is not None:
            await self._client.stop()
            self._client = None

    async def __aenter__(self) -> "CopilotSdkTextCaller":
        await self.start()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    @asynccontextmanager
    async def _session(self, system_prompt: str, model: str | None) -> AsyncIterator[Any]:
        from copilot.rpc import PermissionDecisionReject

        await self.start()
        assert self._client is not None
        session = await self._client.create_session(
            model=model or self.model,
            system_message={"mode": "replace", "content": system_prompt},
            tools={"definitions": [], "available_tools": []},
            permissions={"on_request": lambda r, i: PermissionDecisionReject(feedback="No tools allowed in judge.")},
            enable_config_discovery=False,
            instructions={"skip_custom_instructions": True},
            hooks={"enable_repository_hooks": False, "enable_host_hooks": False},
            state={"infinite_sessions": {"enabled": False}, "memory": {"enabled": False}},
            skills={"enabled": False},
            github={"fetch_managed_settings": self.fetch_managed_settings},
        )
        try:
            await configure_session_account(self._client, session, self.account)
            yield session
        finally:
            await session.disconnect()
            await self._client.delete_session(session.session_id)

    @staticmethod
    async def _send_text(
        session: Any,
        prompt: str,
        schema: dict[str, Any] | type[Any] | None,
        attachments: list[dict[str, Any]] | None = None,
    ) -> str:
        extra = {"attachments": attachments} if attachments else {}
        res = await _call_compatible(
            session.send_and_wait,
            prompt,
            response_schema=schema,
            timeout=300.0,
            **extra,
        )
        return str(getattr(getattr(res, "data", None), "content", "") or "")

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: str | None = None,
        response_schema: dict[str, Any] | type[Any] | None = None,
        images: Sequence[str | Path] | None = None,
        workdir: Path | None = None,
    ) -> str:
        attachments = images_to_blob_attachments(images, workdir=workdir)[0] if images else None
        async with self._session(system_prompt, model) as session:
            return await self._send_text(session, user_prompt, response_schema, attachments=attachments)

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        schema: dict[str, Any] | type[Any],
        model: str | None = None,
        images: Sequence[str | Path] | None = None,
        workdir: Path | None = None,
    ) -> dict[str, Any]:
        """Return a JSON object, using SDK validation for typed responses when available."""
        from pydantic import BaseModel

        attachments = images_to_blob_attachments(images, workdir=workdir)[0] if images else None
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            async with self._session(system_prompt, model) as session:
                typed = getattr(session, "send_and_wait_typed", None)
                if callable(typed):
                    extra = {"attachments": attachments} if attachments else {}
                    result = await _call_compatible(
                        typed, user_prompt, schema, timeout=300.0, **extra
                    )
                    return result.model_dump()
                raw = await self._send_text(session, user_prompt, schema, attachments=attachments)
        else:
            raw = await self.complete(
                system_prompt, user_prompt, model=model, response_schema=schema, images=images, workdir=workdir
            )
        return extract_json_object(raw)


class CopilotJudge:
    """Scores candidate outputs using an EvaluatorSpec over the Copilot SDK."""

    def __init__(self, spec: EvaluatorSpec, caller: CopilotSdkTextCaller) -> None:
        self.spec = spec
        self.caller = caller
        self._cache: dict[str, EvalScore] = {}

    async def score(
        self,
        task_text: str,
        candidate_text: str,
        *,
        tags: list[str] | None = None,
        images: Sequence[str | Path] | None = None,
        workdir: Path | None = None,
    ) -> EvalScore:
        image_descriptors: list[dict[str, Any]] = []
        if images:
            _, image_descriptors = images_to_blob_attachments(images, workdir=workdir)
        key = json.dumps(
            [self.spec.to_dict(), task_text, candidate_text, sorted(tags or []), image_descriptors],
            sort_keys=True,
        )
        if key in self._cache:
            return self._cache[key]

        prompt = self.spec.build_observation_prompt(task_text, candidate_text)
        if image_descriptors:
            names = ", ".join(d["name"] for d in image_descriptors)
            prompt = f"{prompt}\n\nAttached visual artifacts for inspection: {names}\n"
        raw = await complete_with_schema(
            self.caller,
            "You are a precise structured evaluator. Output only valid JSON.",
            prompt,
            schema=self.spec.build_observation_schema(),
            model=self.spec.model,
            images=images,
            workdir=workdir,
        )
        parsed = extract_json_object(raw)
        raw_obs = parsed.get("observations") if isinstance(parsed.get("observations"), dict) else {}
        evidence = parsed.get("evidence") if isinstance(parsed.get("evidence"), dict) else {}

        observed: dict[str, str] = {}
        for field_def in self.spec.observations:
            val = raw_obs.get(field_def.name)
            if val is not None and str(val) in field_def.levels:
                observed[field_def.name] = str(val)

        utility = self.spec.compute_utility(observed, tags=tags)
        hard = 1.0 if utility >= self.spec.pass_threshold else 0.0
        rationale = "; ".join(f"{k}={observed.get(k)} ({evidence.get(k, '')})" for k in observed)
        result = EvalScore(
            hard=hard,
            soft=utility,
            rationale=rationale or f"utility={utility}",
            observations=observed,
            details={"evidence": evidence},
        )
        self._cache[key] = result
        return result
