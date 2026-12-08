"""Offline memory-scoring recipe; run with uv run python scripts/memory_scoring_evaluation.py.

This intentionally evaluates reranking of frozen, scoped candidates, not a live
storage backend or RecallFlow's LLM-driven exploration. No provider credentials
or production Memory instances are needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from time import perf_counter
from unittest.mock import patch

from crewai.memory.types import MemoryConfig, MemoryRecord, compute_composite_score


# CrewAI's scorer currently uses naive UTC timestamps.
NOW = datetime(2026, 1, 1)


@dataclass(frozen=True)
class Case:
    """A labeled query with fixed semantic scores and an allowed scope."""

    name: str
    scope: str
    candidates: tuple[tuple[MemoryRecord, float], ...]
    relevant_ids: frozenset[str]


@dataclass(frozen=True)
class Metrics:
    """Macro recall, scope violations and local scoring latency."""

    recall_at_k: float
    scope_violations: int
    mean_latency_ms: float


def in_scope(scope: str, prefix: str) -> bool:
    """Match a scope or its descendants, not similarly named siblings."""
    prefix = prefix.rstrip("/")
    return not prefix or scope == prefix or scope.startswith(prefix + "/")


def rank(case: Case, config: MemoryConfig, k: int) -> list[MemoryRecord]:
    """Rank frozen candidates using the actual CrewAI composite scorer."""
    if k < 1:
        raise ValueError("k must be positive")
    scored = [
        (record, compute_composite_score(record, score, config)[0])
        for record, score in case.candidates
        if in_scope(record.scope, case.scope)
    ]
    scored.sort(key=lambda item: (-item[1], item[0].id))
    return [record for record, _ in scored[:k]]


def evaluate(cases: tuple[Case, ...], config: MemoryConfig, k: int = 1) -> Metrics:
    """Evaluate a configuration without mutating records or accessing storage."""
    if not cases or k < 1:
        raise ValueError("nonempty cases and positive k required")
    recalls: list[float] = []
    violations = 0
    elapsed = 0.0
    # Patch only the scoring module's clock, in this single-threaded recipe.
    with patch("crewai.memory.types.datetime", wraps=datetime) as clock:
        clock.utcnow.return_value = NOW
        for case in cases:
            if not case.relevant_ids:
                raise ValueError(f"{case.name}: relevance labels are empty")
            ids = [record.id for record, _ in case.candidates]
            if len(ids) != len(set(ids)):
                raise ValueError(f"{case.name}: duplicate candidate IDs")
            allowed = {
                record.id
                for record, _ in case.candidates
                if in_scope(record.scope, case.scope)
            }
            if not case.relevant_ids <= allowed:
                raise ValueError(f"{case.name}: relevance labels outside candidate scope")
            start = perf_counter()
            records = rank(case, config, k)
            elapsed += perf_counter() - start
            recalls.append(
                len({record.id for record in records} & case.relevant_ids)
                / len(case.relevant_ids)
            )
            violations += sum(
                not in_scope(record.scope, case.scope) for record in records
            )
    return Metrics(sum(recalls) / len(recalls), violations, elapsed * 1000 / len(cases))


def make_case(name: str, scope: str, *, recent_relevant: bool) -> Case:
    """Create a synthetic query with distinct IDs and an out-of-scope decoy."""
    old = MemoryRecord(
        id=f"{name}-old",
        content="Older exact match",
        scope=scope,
        created_at=NOW - timedelta(days=120),
        last_accessed=NOW,
        importance=0.2,
    )
    recent = MemoryRecord(
        id=f"{name}-recent",
        content="Recent important update",
        scope=scope + "/updates",
        created_at=NOW,
        last_accessed=NOW,
        importance=0.9,
    )
    decoy = MemoryRecord(
        id=f"{name}-decoy",
        content="Unrelated tenant",
        scope=scope + "-other",
        created_at=NOW,
        last_accessed=NOW,
        importance=1.0,
    )
    return Case(
        name,
        scope,
        ((old, 0.98), (recent, 0.65), (decoy, 1.0)),
        frozenset({recent.id if recent_relevant else old.id}),
    )


def main() -> None:
    """Select on tuning queries, then report the untouched held-out comparison."""
    tuning = (
        make_case("tune-a", "/sales", recent_relevant=True),
        make_case("tune-b", "/support", recent_relevant=True),
        make_case("tune-c", "/research", recent_relevant=False),
    )
    held_out = (
        make_case("test-a", "/engineering", recent_relevant=True),
        make_case("test-b", "/finance", recent_relevant=False),
    )
    configs = {
        "default": MemoryConfig(),
        "semantic-heavy": MemoryConfig(
            semantic_weight=0.9, recency_weight=0.05, importance_weight=0.05
        ),
        "recency-heavy": MemoryConfig(
            semantic_weight=0.3, recency_weight=0.5, importance_weight=0.2
        ),
    }
    tuning_metrics = {name: evaluate(tuning, config) for name, config in configs.items()}
    # Latency is reported, but not used for selection (it is noisy).
    eligible = [name for name, m in tuning_metrics.items() if not m.scope_violations]
    if not eligible:
        raise RuntimeError("no configuration passed the scope check")
    selected = max(eligible, key=lambda name: tuning_metrics[name].recall_at_k)
    report = {
        "selected_on_tuning_only": selected,
        "candidate_memory_kwargs": {
            field: getattr(configs[selected], field)
            for field in ("semantic_weight", "recency_weight", "importance_weight")
        },
        "tuning": {
            name: vars(metrics) for name, metrics in tuning_metrics.items()
        },
        "held_out": {
            name: vars(evaluate(held_out, configs[name]))
            for name in dict.fromkeys(("default", selected))
        },
        "limitations": (
            "Synthetic frozen candidate reranking only; scope filtering is local, "
            "latency excludes storage and LLM calls, no exploration policy evaluation. "
            "Do not apply candidate settings automatically."
        ),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
