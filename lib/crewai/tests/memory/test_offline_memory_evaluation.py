"""Behavioral checks for the offline memory-scoring recipe."""

from dataclasses import replace

import pytest

from crewai.memory.types import MemoryConfig
from scripts.memory_scoring_evaluation import evaluate, in_scope, make_case


def test_scope_boundary() -> None:
    assert in_scope("/team", "/team")
    assert in_scope("/team/child", "/team")
    assert in_scope("/team", "/")
    assert not in_scope("/team-other", "/team")


def test_candidate_weights_change_recall() -> None:
    case = make_case("recent", "/team", recent_relevant=True)
    default = evaluate((case,), MemoryConfig())
    semantic = evaluate(
        (case,),
        MemoryConfig(
            semantic_weight=0.9, recency_weight=0.05, importance_weight=0.05
        ),
    )
    assert default.recall_at_k == 1.0
    assert semantic.recall_at_k == 0.0
    assert default.scope_violations == semantic.scope_violations == 0


def test_scope_and_recall_at_k() -> None:
    case = make_case("older", "/team", recent_relevant=False)
    assert evaluate((case,), MemoryConfig(), k=1).recall_at_k == 0.0
    result = evaluate((case,), MemoryConfig(), k=2)
    assert result.recall_at_k == 1.0
    assert result.scope_violations == 0
    assert result.mean_latency_ms >= 0.0


def test_evaluation_does_not_mutate_records() -> None:
    case = make_case("immutable", "/team", recent_relevant=True)
    before = [record.model_dump() for record, _ in case.candidates]
    first = evaluate((case,), MemoryConfig())
    second = evaluate((case,), MemoryConfig())
    assert first.recall_at_k == second.recall_at_k
    assert first.scope_violations == second.scope_violations
    assert before == [record.model_dump() for record, _ in case.candidates]


def test_reject_invalid_evaluation_input() -> None:
    case = make_case("invalid", "/team", recent_relevant=True)
    with pytest.raises(ValueError, match="positive"):
        evaluate((case,), MemoryConfig(), k=0)
    with pytest.raises(ValueError, match="nonempty"):
        evaluate((), MemoryConfig())
    with pytest.raises(ValueError, match="empty"):
        evaluate((replace(case, relevant_ids=frozenset()),), MemoryConfig())
    with pytest.raises(ValueError, match="outside"):
        evaluate(
            (replace(case, relevant_ids=frozenset({"invalid-decoy"})),),
            MemoryConfig(),
        )
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(
            (replace(case, candidates=case.candidates + case.candidates),),
            MemoryConfig(),
        )
