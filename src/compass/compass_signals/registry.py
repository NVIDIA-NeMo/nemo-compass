# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit, in-process registration for Compass Signals."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from pydantic import BaseModel

from compass.compass_signals.compass_signals import CompassSignal, CompassSignalResult
from compass.traces import TraceSnapshot


def _filter_unknown_supporting_traces(
    result: CompassSignalResult, snapshot: TraceSnapshot
) -> CompassSignalResult:
    if not result.problems:
        return result

    known_ids = set(snapshot.traces_by_id)
    unknown_ids: set[str] = set()
    problems = []
    for problem in result.problems:
        missing = set(problem.supporting_trace_ids) - known_ids
        if not missing:
            problems.append(problem)
            continue
        unknown_ids.update(missing)
        supporting_ids = tuple(
            trace_id for trace_id in problem.supporting_trace_ids if trace_id not in missing
        )
        if supporting_ids:
            problems.append(problem.model_copy(update={"supporting_trace_ids": supporting_ids}))

    if not unknown_ids:
        return result

    limitations = [
        *result.limitations,
        f"Ignored supporting trace IDs absent from the snapshot ({', '.join(sorted(unknown_ids))}).",
    ]
    skipped = len(result.problems) - len(problems)
    if skipped:
        noun = "candidate" if skipped == 1 else "candidates"
        limitations.append(f"Skipped {skipped} {noun} with no resolvable supporting traces.")
    return result.model_copy(
        update={"problems": tuple(problems), "limitations": tuple(limitations)}
    )


class CompassSignalRegistry:
    """Compass Signals keyed by their public names.

    Registration is explicit and preserves insertion order. A signal owns its
    configuration validation; the registry only enforces the shared contract.
    """

    def __init__(self) -> None:
        self._signals: dict[str, CompassSignal] = {}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._signals)

    def configuration(self, name: str) -> BaseModel:
        """Return the configuration owned by the registered signal."""
        return self._signals[name].config

    def register(self, signal: CompassSignal) -> None:
        name = signal.name.strip()
        if not name:
            raise ValueError("Compass Signal name must not be empty")
        if name in self._signals:
            raise ValueError(f"Compass Signal {name!r} is already registered")
        self._signals[name] = signal

    async def analyze(
        self,
        name: str,
        snapshot: TraceSnapshot,
        *,
        on_start: Callable[[], None] | None = None,
    ) -> CompassSignalResult:
        try:
            signal = self._signals[name]
        except KeyError as exc:
            available = ", ".join(self.names) or "none"
            raise KeyError(
                f"Compass Signal {name!r} is not registered; available: {available}"
            ) from exc
        skip_reason = await asyncio.to_thread(signal.check_prerequisites, snapshot)
        if not len(snapshot):
            skip_reason = "No traces loaded"
        if skip_reason is not None:
            return CompassSignalResult(signal_name=name, problems=(), skip_reason=skip_reason)
        if on_start is not None:
            on_start()
        result = await signal.analyze(snapshot)
        if result.signal_name != name:
            raise ValueError(f"Compass Signal {name!r} returned result for {result.signal_name!r}")
        return _filter_unknown_supporting_traces(result, snapshot)

    async def analyze_all(self, snapshot: TraceSnapshot) -> tuple[CompassSignalResult, ...]:
        return tuple(
            await asyncio.gather(*(self.analyze(name, snapshot) for name in self._signals))
        )


__all__ = ["CompassSignalRegistry"]
