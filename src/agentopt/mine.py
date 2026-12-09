"""EvalOpt-style disagreement preference mining.

``select``: score every candidate in a pool with several independent signals
(deterministic heuristics plus optional EvaluatorSpec judges), pick the pairs
where those signals disagree most about which candidate is better, add a small
deterministic fraction of high-agreement "anchor" pairs for rater quality
control, and write blinded questions (A/B order randomized) plus a private key.

``ingest``: read rater answers, unblind them with the key, adjudicate a
majority winner with ``human_share``, drop ties, and emit PreferencePair JSONL
that ``agentopt evalopt --pairs`` consumes directly.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from agentopt.evaluators import CopilotJudge, EvaluatorSpec

QUESTIONS_FILE = "questions.jsonl"
BLIND_KEY_FILE = "blind_key.json"
VALID_ANSWERS = ("A", "B", "tie")


# --------------------------------------------------------------------------- #
# Pool loading
# --------------------------------------------------------------------------- #

@dataclass
class Candidate:
    id: str
    content: str


@dataclass
class PoolItem:
    input_id: str
    task: str
    candidates: list[Candidate]
    tags: list[str] = field(default_factory=list)


def _load_json_records(path: Path) -> list[Any]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    try:
        parsed = json.loads(raw)
    except ValueError:
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    if isinstance(parsed, dict):
        for key in ("pool", "items", "answers", "annotations"):
            if isinstance(parsed.get(key), list):
                return parsed[key]
        return [parsed]
    if not isinstance(parsed, list):
        raise ValueError(f"{path} must contain a JSON list or JSONL records.")
    return parsed


def load_pool(path: Path) -> list[PoolItem]:
    """Load ``[{input_id, task, candidates: [{id, content}, ...]}]`` from JSON or JSONL."""
    items: list[PoolItem] = []
    for idx, rec in enumerate(_load_json_records(path)):
        if not isinstance(rec, dict):
            raise ValueError(f"Pool record {idx} is not an object.")
        input_id = str(rec.get("input_id") or f"input-{idx + 1:04d}")
        cands: list[Candidate] = []
        for cidx, c in enumerate(rec.get("candidates") or []):
            if isinstance(c, dict):
                cands.append(Candidate(str(c.get("id") or f"c{cidx + 1}"), str(c.get("content") or c.get("text") or "")))
            else:
                cands.append(Candidate(f"c{cidx + 1}", str(c)))
        ids = [c.id for c in cands]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate candidate ids in {input_id}.")
        items.append(PoolItem(input_id, str(rec.get("task") or ""), cands, [str(t) for t in rec.get("tags") or []]))
    return items


# --------------------------------------------------------------------------- #
# Heuristic signals
# --------------------------------------------------------------------------- #

def length_signal(text: str) -> float:
    """Log-scaled word count: rewards substance with diminishing returns."""
    return round(math.log1p(len(text.split())), 6)


_STRUCT_RE = re.compile(r"^\s*(#{1,6}\s|[-*+]\s|\d+[.)]\s|\|.*\||>\s)")


def structure_signal(text: str) -> float:
    """Fraction of non-empty lines that are headings, list items, tables, or quotes."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    return round(sum(1 for ln in lines if _STRUCT_RE.match(ln)) / len(lines), 6)


def code_density_signal(text: str) -> float:
    """Fraction of characters inside fenced code blocks or inline code spans."""
    if not text:
        return 0.0
    fenced = sum(len(m) for m in re.findall(r"```.*?```", text, flags=re.S))
    rest = re.sub(r"```.*?```", "", text, flags=re.S)
    inline = sum(len(m) for m in re.findall(r"`[^`\n]+`", rest))
    return round((fenced + inline) / len(text), 6)


HEURISTIC_SIGNALS: dict[str, Callable[[str], float]] = {
    "length": length_signal,
    "structure": structure_signal,
    "code_density": code_density_signal,
}


async def score_candidates(
    pool: list[PoolItem],
    judges: list[EvaluatorSpec] | None = None,
    caller: Any = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Return ``{input_id: {candidate_id: {signal_name: score}}}``."""
    judge_objs: list[tuple[str, CopilotJudge]] = []
    for idx, spec in enumerate(judges or []):
        if caller is None:
            raise ValueError("A text caller is required when judges are supplied.")
        judge_objs.append((f"judge{idx + 1}:{spec.domain}", CopilotJudge(spec, caller)))

    scores: dict[str, dict[str, dict[str, float]]] = {}
    for item in pool:
        per: dict[str, dict[str, float]] = {}
        for cand in item.candidates:
            sig = {name: fn(cand.content) for name, fn in HEURISTIC_SIGNALS.items()}
            for name, judge in judge_objs:
                res = await judge.score(item.task, cand.content, tags=item.tags)
                sig[name] = float(res.soft)
            per[cand.id] = sig
        scores[item.input_id] = per
    return scores


# --------------------------------------------------------------------------- #
# Pair selection
# --------------------------------------------------------------------------- #

@dataclass
class PairStat:
    input_id: str
    a: str
    b: str
    votes_a: int
    votes_b: int
    ties: int
    disagreement: float  # 0 = all signals agree, 1 = evenly split
    margin: float  # mean absolute normalized gap (tie-breaker)

    @property
    def consensus(self) -> str | None:
        if self.votes_a > self.votes_b:
            return self.a
        if self.votes_b > self.votes_a:
            return self.b
        return None


def _normalized(scores: dict[str, dict[str, float]], signal: str) -> dict[str, float]:
    vals = {cid: s[signal] for cid, s in scores.items()}
    lo, hi = min(vals.values()), max(vals.values())
    span = hi - lo
    return {cid: ((v - lo) / span if span > 0 else 0.0) for cid, v in vals.items()}


def pair_stats(scores: dict[str, dict[str, dict[str, float]]]) -> list[PairStat]:
    """Compute per-pair ranking agreement across all signals for every input."""
    stats: list[PairStat] = []
    for input_id, per in scores.items():
        cids = list(per)
        if len(cids) < 2:
            continue
        signals = sorted(next(iter(per.values())).keys())
        norm = {s: _normalized(per, s) for s in signals}
        for a, b in itertools.combinations(cids, 2):
            va = vb = ties = 0
            gaps: list[float] = []
            for s in signals:
                diff = per[a][s] - per[b][s]
                gaps.append(abs(norm[s][a] - norm[s][b]))
                if abs(diff) < 1e-9:
                    ties += 1
                elif diff > 0:
                    va += 1
                else:
                    vb += 1
            decided = va + vb
            disagreement = round(2 * min(va, vb) / decided, 6) if decided else 0.0
            margin = round(sum(gaps) / len(gaps), 6) if gaps else 0.0
            stats.append(PairStat(input_id, a, b, va, vb, ties, disagreement, margin))
    return stats


def select_pairs(
    stats: list[PairStat],
    *,
    max_pairs: int = 20,
    anchor_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[PairStat], list[PairStat]]:
    """Pick (disagreement_pairs, anchor_pairs).

    Disagreement pairs: highest signal disagreement first (ties broken by larger
    margin, then stable IDs). Anchors: a seeded, deterministic sample from the
    remaining pairs where every decisive signal agrees, used to check raters.
    """
    if max_pairs <= 0 or not stats:
        return [], []
    anchor_ratio = min(max(anchor_ratio, 0.0), 1.0)
    n_anchor = int(round(max_pairs * anchor_ratio))
    n_dis = max_pairs - n_anchor

    ranked = sorted(
        (s for s in stats if s.disagreement > 0),
        key=lambda s: (-s.disagreement, -s.margin, s.input_id, s.a, s.b),
    )
    chosen = ranked[:n_dis]
    chosen_keys = {(s.input_id, s.a, s.b) for s in chosen}

    rng = random.Random(seed)
    agree = sorted(
        (s for s in stats if s.disagreement == 0 and s.consensus is not None and (s.input_id, s.a, s.b) not in chosen_keys),
        key=lambda s: (s.input_id, s.a, s.b),
    )
    rng.shuffle(agree)
    anchors = agree[:n_anchor]

    # Backfill unused budget so small pools still produce max_pairs questions when possible.
    shortfall = max_pairs - len(chosen) - len(anchors)
    if shortfall > 0:
        used = chosen_keys | {(s.input_id, s.a, s.b) for s in anchors}
        extra = [s for s in agree[n_anchor:] if (s.input_id, s.a, s.b) not in used]
        anchors.extend(extra[:shortfall])
    return chosen, anchors


def write_mining_dir(
    pool: list[PoolItem],
    disagreement_pairs: list[PairStat],
    anchors: list[PairStat],
    out_dir: Path,
    *,
    seed: int = 42,
    signal_scores: dict[str, dict[str, dict[str, float]]] | None = None,
) -> tuple[Path, Path]:
    """Write blinded questions.jsonl (A/B order and question order randomized) and blind_key.json."""
    rng = random.Random(seed + 1)
    by_id = {item.input_id: item for item in pool}
    tagged = [(s, False) for s in disagreement_pairs] + [(s, True) for s in anchors]
    rng.shuffle(tagged)

    questions: list[dict[str, Any]] = []
    key: dict[str, Any] = {"seed": seed, "questions": {}, "inputs": {}}
    for idx, (stat, is_anchor) in enumerate(tagged):
        qid = f"q-{idx + 1:04d}"
        item = by_id[stat.input_id]
        contents = {c.id: c.content for c in item.candidates}
        first, second = (stat.a, stat.b) if rng.random() < 0.5 else (stat.b, stat.a)
        questions.append(
            {"question_id": qid, "task": item.task, "A": contents[first], "B": contents[second]}
        )
        entry: dict[str, Any] = {
            "input_id": stat.input_id,
            "A": first,
            "B": second,
            "anchor": is_anchor,
            "disagreement": stat.disagreement,
            "margin": stat.margin,
        }
        if is_anchor and stat.consensus is not None:
            entry["expected"] = "A" if stat.consensus == first else "B"
        if signal_scores is not None:
            entry["signals"] = {first: signal_scores[stat.input_id][first], second: signal_scores[stat.input_id][second]}
        key["questions"][qid] = entry
        key["inputs"].setdefault(
            stat.input_id,
            {"task": item.task, "tags": item.tags, "candidates": contents},
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    q_path = out_dir / QUESTIONS_FILE
    k_path = out_dir / BLIND_KEY_FILE
    q_path.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions), encoding="utf-8")
    k_path.write_text(json.dumps(key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return q_path, k_path


@dataclass
class SelectResult:
    questions_path: Path
    key_path: Path
    disagreement_pairs: int
    anchor_pairs: int
    total_pairs_considered: int


async def run_select(
    pool: list[PoolItem],
    out_dir: Path,
    *,
    judges: list[EvaluatorSpec] | None = None,
    caller: Any = None,
    max_pairs: int = 20,
    anchor_ratio: float = 0.2,
    seed: int = 42,
) -> SelectResult:
    scores = await score_candidates(pool, judges, caller)
    stats = pair_stats(scores)
    chosen, anchors = select_pairs(stats, max_pairs=max_pairs, anchor_ratio=anchor_ratio, seed=seed)
    q_path, k_path = write_mining_dir(pool, chosen, anchors, out_dir, seed=seed, signal_scores=scores)
    return SelectResult(q_path, k_path, len(chosen), len(anchors), len(stats))


# --------------------------------------------------------------------------- #
# Ingest
# --------------------------------------------------------------------------- #

def _normalize_answer(raw: Any) -> str | None:
    val = str(raw or "").strip()
    if val.upper() in ("A", "B"):
        return val.upper()
    if val.lower() in ("tie", "equal", "same", "="):
        return "tie"
    return None


@dataclass
class IngestResult:
    pairs: list[dict[str, Any]]
    dropped_ties: list[str]
    unanswered: list[str]
    invalid: int
    anchor_accuracy: dict[str, float] = field(default_factory=dict)


def adjudicate(key: dict[str, Any], answers: list[dict[str, Any]]) -> IngestResult:
    """Unblind answers and produce PreferencePair dicts (majority vote, ties dropped)."""
    questions: dict[str, Any] = key.get("questions") or {}
    inputs: dict[str, Any] = key.get("inputs") or {}
    votes: dict[str, dict[str, str]] = {}
    invalid = 0
    for idx, ans in enumerate(answers):
        qid = str(ans.get("question_id") or "")
        choice = _normalize_answer(ans.get("answer"))
        if qid not in questions or choice is None:
            invalid += 1
            continue
        rater = str(ans.get("rater") or f"anon-{idx}")
        votes.setdefault(qid, {})[rater] = choice  # last answer per rater wins

    pairs: list[dict[str, Any]] = []
    ties: list[str] = []
    rater_hits: Counter[str] = Counter()
    rater_total: Counter[str] = Counter()
    for qid in sorted(questions):
        entry = questions[qid]
        qvotes = votes.get(qid)
        if not qvotes:
            continue
        if entry.get("anchor") and entry.get("expected"):
            for rater, choice in qvotes.items():
                rater_total[rater] += 1
                rater_hits[rater] += int(choice == entry["expected"])
        counts = Counter(qvotes.values())
        if counts["A"] == counts["B"]:
            ties.append(qid)
            continue
        win_side = "A" if counts["A"] > counts["B"] else "B"
        lose_side = "B" if win_side == "A" else "A"
        info = inputs[entry["input_id"]]
        cands = info["candidates"]
        total = sum(counts.values())
        pairs.append(
            {
                "pair_id": qid,
                "input_id": entry["input_id"],
                "task": info["task"],
                "winner": cands[entry[win_side]],
                "loser": cands[entry[lose_side]],
                "human_share": round(counts[win_side] / total, 4),
                "tags": list(info.get("tags") or []),
                "winner_id": entry[win_side],
                "loser_id": entry[lose_side],
                "votes": {"A": counts["A"], "B": counts["B"], "tie": counts["tie"]},
                "anchor": bool(entry.get("anchor")),
            }
        )
    unanswered = sorted(q for q in questions if q not in votes)
    accuracy = {r: round(rater_hits[r] / rater_total[r], 4) for r in sorted(rater_total)}
    return IngestResult(pairs, ties, unanswered, invalid, accuracy)


def run_ingest(mining_dir: Path, answers_path: Path, out: Path) -> IngestResult:
    key = json.loads((mining_dir / BLIND_KEY_FILE).read_text(encoding="utf-8"))
    answers = [a for a in _load_json_records(answers_path) if isinstance(a, dict)]
    res = adjudicate(key, answers)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in res.pairs), encoding="utf-8")
    return res
