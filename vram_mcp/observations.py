"""A reading carries its provenance; an unavailable source never means empty."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, TypeVar

from ._util import utc_now

T = TypeVar("T")


def gpu_scope(index: int) -> str:
    """The scope every reading of GPU ``index`` carries. Scopes are compared for
    equality across sources, so they are built in this one place."""
    return f"gpu:index={index}"


def both_process_lists(coverage: dict[str, bool] | None) -> bool:
    """Whether NVML gave both of its process lists. Without one, a process that
    is missing may only be unlisted, so absence proves nothing."""
    coverage = coverage or {}
    return bool(coverage.get("compute_processes") and coverage.get("graphics_processes"))


@dataclass(frozen=True)
class Observation(Generic[T]):
    data: T | None
    source: str
    observed_at: str = field(default_factory=lambda: utc_now().isoformat())
    error: str | None = None
    scope: str | None = None
    # The physical device a scope resolved to (a PCI bus ID), where known.
    device: str | None = None
    coverage: dict[str, bool] | None = None
    # Why each uncovered input is missing, keyed like ``coverage``.
    gaps: dict[str, str] | None = None
    # Device-wide measurements that rows only attribute, such as non_local_mb.
    totals: dict[str, int] | None = None

    @classmethod
    def unavailable(cls, source: str, error: str, **fields) -> "Observation":
        """A failed reading: no data, and why."""
        return cls(None, source, error=error, **fields)

    @property
    def known(self) -> bool:
        return self.data is not None and self.error is None

    def metadata(self) -> dict:
        result = {"status": "available" if self.known else "unavailable",
                  "source": self.source, "observed_at": self.observed_at,
                  "scope": self.scope}
        if self.device is not None:
            result["device"] = self.device
        if self.error is not None:
            result["error"] = self.error
        if self.coverage is not None:
            result["coverage"] = self.coverage
        if self.gaps:
            result["gaps"] = self.gaps
        if self.totals:
            result["totals"] = self.totals
        return result
