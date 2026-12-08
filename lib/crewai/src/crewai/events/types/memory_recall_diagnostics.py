"""Aggregate counters for one opt-in memory recall."""

from typing import Literal

from pydantic import BaseModel


class MemoryRecallDiagnostics(BaseModel):
    """Counts only; does not include queries, record content or identifiers."""

    depth: Literal["shallow", "deep"]
    search_rounds: int = 0
    search_attempts: int = 0
    search_failures: int = 0
    exploration_rounds: int = 0
    result_count: int = 0

    def begin_search_round(self, attempts: int) -> None:
        """Count a logical search round and its planned search tasks."""
        self.search_rounds += 1
        self.search_attempts += attempts

    def record_search_failure(self) -> None:
        """Count a search task that raised, including its result filters."""
        self.search_failures += 1

    def begin_exploration(self) -> None:
        """Count entry into a deeper exploration round."""
        self.exploration_rounds += 1

    def complete(self, result_count: int) -> None:
        """Record the number of final results returned to the caller."""
        self.result_count = result_count
