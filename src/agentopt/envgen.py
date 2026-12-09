"""EnvOpt-lite: behavior maps and probed synthetic task/verifier generation.

Pipeline:
  1. Collect failure signals from an ``agentopt eval`` report or harvested sessions.
  2. Cluster them into a BehaviorMap of recurring failure modes (counts + examples).
  3. Ask a Copilot model to synthesize targeted EvalTasks with deterministic verifiers.
  4. Probe each task in an isolated temp directory so only well-posed tasks survive:
     setup must succeed, the verifier must fail before any solution runs, and an
     optional reference solution must make the verifier pass.
  5. Write accepted tasks as JSONL (optionally appending with ID dedup) and
     ``behavior_map.json`` next to them.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from agentopt.bash import resolve_shell, run_bash_sync
from agentopt.evaluators import (
    array_schema, complete_with_schema, extract_json_object, object_schema, score_deterministic,
)
from agentopt.sleep import SessionDigest, redact_secrets
from agentopt.tasks import EvalTask

SPLITS = ("train", "dev", "test")
SUPPORTED_VERIFIERS = ("shell", "contains", "regex", "exact", "composite")


class TextCaller(Protocol):
    async def complete(self, system_prompt: str, user_prompt: str, *, model: str | None = None) -> str: ...


# --------------------------------------------------------------------------- #
# Failure signals and behavior map
# --------------------------------------------------------------------------- #

@dataclass
class FailureSignal:
    """One observed failure: a verifier/judge rationale, a runtime error, or user feedback."""

    source: str  # "report" | "session"
    ref: str  # task_id or session_id
    text: str
    kind: str = "rationale"  # "rationale" | "error" | "feedback"
    tags: list[str] = field(default_factory=list)
    context: str = ""


# Ordered keyword rules: first match wins. Labels are stable IDs used in task metadata.
_MODE_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    ("timeout", "Commands or turns time out", re.compile(r"\btimed? ?out\b|deadline exceeded", re.I)),
    ("setup_failure", "Environment setup fails", re.compile(r"setup_cmd failed|setup failed", re.I)),
    ("missing_file", "Expected file or path is missing", re.compile(r"no such file|not found|missing file|does not exist|enoent", re.I)),
    ("permission", "Permission or access denied", re.compile(r"permission denied|not permitted|access denied|eacces", re.I)),
    ("syntax_error", "Syntax or parse errors in produced code", re.compile(r"syntaxerror|syntax error|parse error|unexpected token|indentationerror", re.I)),
    ("test_failure", "Tests or assertions fail", re.compile(r"assert|test(s)? fail|failed test|pytest|traceback", re.I)),
    ("skill_not_used", "Expected skill or tool was not used", re.compile(r"skills_used=.*missing=\[.+\]|tools_called=.*missing=\[.+\]", re.I)),
    ("missing_content", "Reply omits required content", re.compile(r"missing=|exact_match=false|regex matched=false", re.I)),
    ("forbidden_content", "Reply includes forbidden content", re.compile(r"forbidden_found", re.I)),
    ("verifier_failed", "Shell verifier rejects the end state", re.compile(r"shell verifier exit=", re.I)),
    ("user_correction", "User had to correct the agent", re.compile(r"\b(wrong|incorrect|didn't work|did not work|instead|don't|do not|never|fix that)\b", re.I)),
    ("judge_low_score", "Rubric judge scored the output low", re.compile(r"utility=|judge:", re.I)),
]

_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "was", "be", "with", "at", "by",
    "it", "this", "that", "not", "no", "exit", "error", "from", "as", "are",
}


def _tokens(text: str) -> set[str]:
    cleaned = re.sub(r"[/\\][\w./\\-]+", " ", text.lower())  # drop paths
    cleaned = re.sub(r"\d+", " ", cleaned)
    return {w for w in re.findall(r"[a-z_]{3,}", cleaned) if w not in _STOP}


def classify_signal(text: str) -> str | None:
    for mode_id, _, pattern in _MODE_RULES:
        if pattern.search(text):
            return mode_id
    return None


@dataclass
class FailureMode:
    id: str
    label: str
    count: int
    examples: list[str]
    refs: list[str]
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "count": self.count,
            "examples": self.examples,
            "refs": self.refs,
            "tags": self.tags,
        }


@dataclass
class BehaviorMap:
    source: str
    total_signals: int
    modes: list[FailureMode]
    contexts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "total_signals": self.total_signals,
            "modes": [m.to_dict() for m in self.modes],
            "contexts": self.contexts,
        }


def build_behavior_map(
    signals: list[FailureSignal],
    *,
    source: str = "",
    max_examples: int = 3,
    similarity: float = 0.4,
) -> BehaviorMap:
    """Cluster failure signals into failure modes, most frequent first.

    Known categories are matched by keyword rules; anything left over is grouped
    greedily by token Jaccard similarity so novel recurring errors still cluster.
    """
    buckets: dict[str, list[FailureSignal]] = {}
    labels: dict[str, str] = {mode_id: label for mode_id, label, _ in _MODE_RULES}
    leftovers: list[tuple[set[str], list[FailureSignal]]] = []

    for sig in signals:
        text = sig.text.strip()
        if not text:
            continue
        mode_id = classify_signal(text)
        if mode_id is not None:
            buckets.setdefault(mode_id, []).append(sig)
            continue
        toks = _tokens(text)
        placed = False
        for rep_toks, members in leftovers:
            union = rep_toks | toks
            if union and len(rep_toks & toks) / len(union) >= similarity:
                members.append(sig)
                placed = True
                break
        if not placed:
            leftovers.append((toks, [sig]))

    for rep_toks, members in leftovers:
        key_words = sorted(rep_toks)[:3] or ["misc"]
        mode_id = "other-" + "-".join(key_words)
        while mode_id in buckets:
            mode_id += "-x"
        buckets[mode_id] = members
        labels[mode_id] = f"Other: {members[0].text.strip()[:60]}"

    modes: list[FailureMode] = []
    for mode_id, members in buckets.items():
        examples: list[str] = []
        for m in members:
            ex = " ".join(m.text.split())[:300]
            if ex not in examples:
                examples.append(ex)
            if len(examples) >= max_examples:
                break
        refs = sorted({m.ref for m in members})
        tags = sorted({t for m in members for t in m.tags})
        modes.append(FailureMode(mode_id, labels[mode_id], len(members), examples, refs, tags))
    modes.sort(key=lambda m: (-m.count, m.id))

    contexts: list[str] = []
    for sig in signals:
        if sig.context and sig.context not in contexts:
            contexts.append(sig.context)
    return BehaviorMap(source=source, total_signals=sum(m.count for m in modes), modes=modes, contexts=contexts[:10])


def signals_from_report(report: dict[str, Any], tasks_by_id: dict[str, EvalTask] | None = None) -> list[FailureSignal]:
    """Extract failure signals from an ``agentopt eval`` JSON report (failed or partial outcomes)."""
    signals: list[FailureSignal] = []
    for outcome in report.get("outcomes") or []:
        score = outcome.get("score") or {}
        tid = str(outcome.get("task_id") or "")
        task = (tasks_by_id or {}).get(tid)
        tags = list(task.tags) if task else []
        context = task.prompt[:300] if task else ""
        errors = [str(e) for e in outcome.get("errors") or [] if str(e).strip()]
        if float(score.get("hard", 0.0)) >= 1.0 and not errors:
            continue
        rationale = str(score.get("rationale") or "").strip()
        if rationale and float(score.get("hard", 0.0)) < 1.0:
            signals.append(FailureSignal("report", tid, redact_secrets(rationale), "rationale", tags, context))
        for err in errors:
            signals.append(FailureSignal("report", tid, redact_secrets(err[:500]), "error", tags, context))
    return signals


def signals_from_sessions(digests: list[SessionDigest]) -> list[FailureSignal]:
    """Extract failure signals (runtime errors and corrective user feedback) from session digests."""
    signals: list[FailureSignal] = []
    for d in digests:
        ctx = d.intent[:300]
        for err in d.errors:
            signals.append(FailureSignal("session", d.session_id, err, "error", context=ctx))
        for fb in d.feedback_signals:
            signals.append(FailureSignal("session", d.session_id, fb, "feedback", context=ctx))
    return signals


# --------------------------------------------------------------------------- #
# Task synthesis
# --------------------------------------------------------------------------- #

SYNTH_SYSTEM = (
    "You design small, self-contained coding-agent evaluation tasks with deterministic verifiers. "
    "Output only valid JSON."
)


_TEXT = {"type": "string"}
_SYNTH_SCHEMA = object_schema(tasks=array_schema(object_schema(
    id=_TEXT, failure_mode=_TEXT, split={"type": "string", "enum": list(SPLITS)},
    prompt=_TEXT, setup_cmd=_TEXT, reference_solution_cmd=_TEXT, tags=array_schema(_TEXT),
    verifier={"anyOf": [
        object_schema(type={"type": "string", "enum": ["shell"]}, command=_TEXT),
        object_schema(type={"type": "string", "enum": ["contains"]}, required=array_schema(_TEXT)),
        object_schema(type={"type": "string", "enum": ["regex"]}, pattern=_TEXT),
    ]},
)))


def build_synthesis_prompt(bmap: BehaviorMap, count: int, shell: str | None = None) -> str:
    if resolve_shell(shell).is_powershell:
        shell_name, shell_rule = "PowerShell", "PowerShell"
    else:
        shell_name, shell_rule = "bash", "POSIX shell"
    return (
        f"Below is a behavior map of recurring agent failure modes. Write {count} new tasks that each "
        "target one failure mode so an agent that has that weakness is likely to fail and an agent "
        "without it passes.\n\n"
        "Rules:\n"
        f"- Each task runs in a fresh, empty temporary directory with {shell_name}. Create any input files with "
        f"setup_cmd ({shell_rule}, no network, no sudo, finishes in seconds).\n"
        "- Prefer a shell verifier that checks the end state of the directory and exits 0 only on success. "
        "It MUST fail when run right after setup_cmd, before the agent does anything.\n"
        "- Provide reference_solution_cmd: a shell command that solves the task so the verifier then exits 0.\n"
        "- Reply-based verifiers are allowed: {\"type\": \"contains\", \"required\": [...]} or "
        "{\"type\": \"regex\", \"pattern\": \"...\"}.\n"
        "- Spread tasks across splits train, dev, and test.\n"
        "- Never include secrets, personal data, internal hostnames, or network calls.\n\n"
        "Respond with exactly one JSON object:\n"
        '{"tasks": [{"id": "short-kebab-id", "failure_mode": "<mode id>", "split": "train|dev|test", '
        '"prompt": "...", "setup_cmd": "...", "verifier": {"type": "shell", "command": "..."}, '
        '"reference_solution_cmd": "...", "tags": ["..."]}]}\n\n'
        f"=== BEHAVIOR MAP ===\n{json.dumps(bmap.to_dict(), indent=2, ensure_ascii=False)}\n"
    )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48]


def normalize_synth_tasks(raw_tasks: list[Any], *, prefix: str = "envgen") -> tuple[list[EvalTask], list[dict[str, Any]]]:
    """Validate model-proposed task dicts into EvalTasks. Returns (tasks, dropped)."""
    tasks: list[EvalTask] = []
    dropped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, raw in enumerate(raw_tasks):
        if not isinstance(raw, dict):
            dropped.append({"id": f"#{idx}", "reason": "not a JSON object"})
            continue
        prompt = str(raw.get("prompt") or "").strip()
        verifier = raw.get("verifier")
        digest = hashlib.sha256(json.dumps(raw, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:8]
        base = _slug(str(raw.get("id") or "")) or f"task-{idx + 1}"
        tid = f"{prefix}-{base}" if not base.startswith(prefix) else base
        if tid in seen:
            tid = f"{tid}-{digest}"
        if not prompt:
            dropped.append({"id": tid, "reason": "missing prompt"})
            continue
        if not isinstance(verifier, dict) or str(verifier.get("type") or "").lower() not in SUPPORTED_VERIFIERS:
            dropped.append({"id": tid, "reason": "missing or unsupported deterministic verifier"})
            continue
        if str(verifier.get("type")).lower() == "shell" and not str(verifier.get("command") or "").strip():
            dropped.append({"id": tid, "reason": "shell verifier without command"})
            continue
        split = str(raw.get("split") or "").lower()
        if split not in SPLITS:
            split = SPLITS[len(tasks) % 3]
        metadata: dict[str, Any] = {"source": "envgen"}
        if raw.get("failure_mode"):
            metadata["failure_mode"] = str(raw["failure_mode"])
        if raw.get("reference_solution_cmd"):
            metadata["reference_solution_cmd"] = str(raw["reference_solution_cmd"])
        timeout = raw.get("timeout_s")
        seen.add(tid)
        tasks.append(
            EvalTask(
                id=tid,
                prompt=prompt,
                split=split,
                verifier=verifier,
                setup_cmd=str(raw["setup_cmd"]) if raw.get("setup_cmd") else None,
                timeout_s=int(timeout) if isinstance(timeout, (int, float)) and timeout > 0 else None,
                tags=[str(t) for t in raw.get("tags") or []],
                metadata=metadata,
            )
        )
    return tasks, dropped


async def synthesize_tasks(caller: TextCaller, bmap: BehaviorMap, *, count: int = 6, model: str | None = None) -> tuple[list[EvalTask], list[dict[str, Any]]]:
    raw = await complete_with_schema(
        caller, SYNTH_SYSTEM, build_synthesis_prompt(bmap, count), schema=_SYNTH_SCHEMA, model=model,
    )
    parsed = extract_json_object(raw)
    items = parsed.get("tasks")
    if not isinstance(items, list):
        raise ValueError("Synthesis reply did not contain a 'tasks' list.")
    return normalize_synth_tasks(items[: max(count, 0) or len(items)])


# --------------------------------------------------------------------------- #
# Probing
# --------------------------------------------------------------------------- #

@dataclass
class ProbeResult:
    task_id: str
    accepted: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "accepted": self.accepted, "reason": self.reason}


def _has_shell(verifier: dict[str, Any]) -> bool:
    kind = str(verifier.get("type") or "").lower()
    if kind == "shell":
        return True
    if kind == "composite":
        return any(isinstance(c, dict) and _has_shell(c) for c in verifier.get("checks") or [])
    return False


def probe_task(task: EvalTask) -> ProbeResult:
    """Check that a synthesized task is well posed, in an isolated temp directory.

    (a) setup_cmd exits 0, (b) the verifier does not pass vacuously before any
    solution runs, and (c) reference_solution_cmd (if given) makes it pass.
    """
    verifier = task.verifier or {}
    timeout = task.timeout_s or 60
    ref_cmd = str(task.metadata.get("reference_solution_cmd") or "").strip()
    reference_reply = task.reference
    shell = verifier.get("shell", "auto") if isinstance(verifier, dict) else "auto"
    with tempfile.TemporaryDirectory(prefix=f"agentopt-envgen-{task.id[:40]}-") as tmp:
        workdir = Path(tmp)
        if task.setup_cmd:
            res = run_bash_sync(task.setup_cmd, workdir=workdir, timeout_s=timeout, shell=shell)
            if res.timed_out or res.exit_code != 0:
                return ProbeResult(task.id, False, f"setup_cmd failed (exit={res.exit_code})")
        try:
            before = score_deterministic(task, reply="", workdir=workdir)
        except Exception as exc:  # malformed verifier (bad regex, missing keys)
            return ProbeResult(task.id, False, f"verifier error: {exc}")
        if before is None:
            return ProbeResult(task.id, False, "no deterministic verifier")
        if before.hard >= 1.0:
            return ProbeResult(task.id, False, "verifier passes vacuously before any solution")
        if ref_cmd:
            res = run_bash_sync(ref_cmd, workdir=workdir, timeout_s=timeout, shell=shell)
            if res.timed_out or res.exit_code != 0:
                return ProbeResult(task.id, False, f"reference_solution_cmd failed (exit={res.exit_code})")
            after = score_deterministic(task, reply=reference_reply or res.raw_output, workdir=workdir)
            if after is None or after.hard < 1.0:
                return ProbeResult(task.id, False, "verifier still fails after reference solution")
            return ProbeResult(task.id, True, "probed: fails before, passes after reference solution")
        if _has_shell(verifier):
            return ProbeResult(task.id, True, "probed: setup ok, verifier not vacuous (no reference solution)")
        return ProbeResult(task.id, True, "probed: reply verifier not vacuous")


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def write_tasks_jsonl(tasks: list[EvalTask], path: Path, *, append: bool = False) -> tuple[int, list[str]]:
    """Write tasks to JSONL. With append=True, keep existing lines and skip duplicate IDs.

    Returns (written_count, skipped_duplicate_ids).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_lines: list[str] = []
    existing_ids: set[str] = set()
    if append and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            existing_lines.append(line)
            try:
                existing_ids.add(str(json.loads(line).get("id")))
            except ValueError:
                continue
    new_lines: list[str] = []
    skipped: list[str] = []
    for task in tasks:
        if task.id in existing_ids:
            skipped.append(task.id)
            continue
        existing_ids.add(task.id)
        new_lines.append(json.dumps(task.to_dict(), ensure_ascii=False))
    all_lines = existing_lines + new_lines
    path.write_text("\n".join(all_lines) + ("\n" if all_lines else ""), encoding="utf-8")
    return len(new_lines), skipped


@dataclass
class EnvGenResult:
    behavior_map: BehaviorMap
    accepted: list[EvalTask]
    dropped: list[dict[str, Any]]
    written: int
    skipped_duplicates: list[str]
    out_path: Path
    behavior_map_path: Path


async def run_envgen(
    signals: list[FailureSignal],
    caller: TextCaller,
    *,
    out: Path,
    source: str,
    count: int = 6,
    model: str | None = None,
    append: bool = False,
) -> EnvGenResult:
    bmap = build_behavior_map(signals, source=source)
    if not bmap.modes:
        raise ValueError("No failure signals found; nothing to target.")
    candidates, dropped = await synthesize_tasks(caller, bmap, count=count, model=model)
    accepted: list[EvalTask] = []
    for task in candidates:
        probe = probe_task(task)
        if probe.accepted:
            task.metadata["probe"] = probe.reason
            accepted.append(task)
        else:
            dropped.append({"id": task.id, "reason": probe.reason})
    written, skipped = write_tasks_jsonl(accepted, out, append=append)
    bm_path = out.parent / "behavior_map.json"
    payload = bmap.to_dict()
    payload["synthesis"] = {
        "requested": count,
        "accepted": [t.id for t in accepted],
        "dropped": dropped,
        "skipped_duplicates": skipped,
        "out": str(out),
    }
    bm_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return EnvGenResult(bmap, accepted, dropped, written, skipped, out, bm_path)
