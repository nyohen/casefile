"""The Writer's structured output. A narrative is a list of Claims; each claim is ONE sentence plus
the transaction IDs and indicator IDs it relies on. That structure is what makes every sentence
checkable and what lets the UI highlight evidence on hover."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Claim:
    sentence: str
    transaction_ids: list[int]
    indicator_ids: list[str] = field(default_factory=list)
    verified: bool | None = None          # None = not yet checked
    errors: list[dict[str, str]] = field(default_factory=list)
    key: str = ""                          # stable slot name (e.g. "inflow"), lets writers repair one claim
    meta: dict[str, Any] = field(default_factory=dict)  # eval-only bookkeeping, e.g. injected_fault

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Claim":
        return Claim(**d)


def money(x: float) -> str:
    """The one canonical money format the verifier parses: $12,345.67"""
    return f"${x:,.2f}"
