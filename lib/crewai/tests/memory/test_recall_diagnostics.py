"""Regression coverage for opt-in aggregate recall diagnostics."""

from unittest.mock import MagicMock, patch

import pytest

from crewai.events.types.memory_events import MemoryQueryCompletedEvent
from crewai.events.types.memory_recall_diagnostics import MemoryRecallDiagnostics
from crewai.memory.recall_flow import RecallFlow
from crewai.memory.unified_memory import Memory


def test_rounds_accumulate_without_payloads() -> None:
    stats = MemoryRecallDiagnostics(depth="deep")
    stats.begin_search_round(6)
    stats.record_search_failure()
    stats.begin_exploration()
    stats.begin_search_round(2)
    stats.record_search_failure()
    stats.complete(3)
    assert stats.model_dump() == {
        "depth": "deep",
        "search_rounds": 2,
        "search_attempts": 8,
        "search_failures": 2,
        "exploration_rounds": 1,
        "result_count": 3,
    }


def test_empty_logical_round() -> None:
    stats = MemoryRecallDiagnostics(depth="deep")
    stats.begin_search_round(0)
    assert stats.search_rounds == 1
    assert stats.search_attempts == 0


def test_shallow_count_and_independent_instances() -> None:
    first = MemoryRecallDiagnostics(depth="shallow")
    second = MemoryRecallDiagnostics(depth="shallow")
    first.begin_search_round(1)
    first.complete(1)
    assert first.search_attempts == 1
    assert first.result_count == 1
    assert second.search_attempts == second.result_count == 0
    assert second.exploration_rounds == 0


@pytest.mark.parametrize("enabled", [False, True])
def test_shallow_completed_event(enabled: bool) -> None:
    storage = MagicMock()
    storage.search.return_value = []
    memory = Memory(
        storage=storage,
        embedder=lambda texts: [[0.1, 0.2] for _ in texts],
        read_only=True,
        recall_diagnostics=enabled,
    )
    try:
        with patch("crewai.memory.unified_memory.crewai_event_bus.emit") as emit:
            assert memory.recall("example", depth="shallow") == []
        completed = [
            call.args[1]
            for call in emit.call_args_list
            if isinstance(call.args[1], MemoryQueryCompletedEvent)
        ]
        assert len(completed) == 1
        stats = completed[0].recall_diagnostics
        if enabled:
            assert stats is not None
            assert stats.search_rounds == stats.search_attempts == 1
            assert stats.search_failures == stats.result_count == 0
        else:
            assert stats is None
        storage.search.assert_called_once()
    finally:
        memory.close()


@pytest.mark.parametrize("scopes", [["/a"], ["/a", "/b"]])
def test_deep_counts_failed_tasks(scopes: list[str]) -> None:
    storage = MagicMock()
    storage.search.side_effect = RuntimeError("synthetic storage failure")
    stats = MemoryRecallDiagnostics(depth="deep")
    flow = RecallFlow(
        storage=storage, llm=MagicMock(), embedder=MagicMock(), diagnostics=stats
    )
    flow.state.query_embeddings = [("query", [0.1, 0.2])]
    flow.state.candidate_scopes = scopes
    assert flow._do_search() == []
    assert stats.search_attempts == stats.search_failures == len(scopes)
    assert stats.search_rounds == 1
    assert storage.search.call_count == len(scopes)
