# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Checkpoints and candidate counts for discrete optimisation."""

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np


@dataclass(frozen=True, slots=True)
class OptTermValue:
    """One scalar term after evaluation, normalisation, and weighting."""

    raw: float
    normalised: float
    weighted: float


class EOptMoveKind(Enum):
    """Change to a sensor in the accepted layout."""

    START = auto()
    PLACED = auto()
    REMOVED = auto()
    ROTATED = auto()


@dataclass(frozen=True, slots=True)
class OptHistoryMove:
    """One sensor event, identified by its array and physical site index."""

    iteration: int
    kind: EOptMoveKind
    sensor_key: str
    site_index: int
    position: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class OptHistoryStep:
    """One step with cumulative counts for its schedule search."""

    iteration: int
    current_objective: float | None
    best_objective: float | None
    sensor_count: int | None
    num_considered: int
    num_scored: int
    num_input_rejected: int
    num_output_rejected: int
    term_values: tuple[OptTermValue, ...] = ()


@dataclass(frozen=True, slots=True)
class OptHistoryRun:
    """Checkpoints for one search run within a compatible sampling schedule."""

    steps: tuple[OptHistoryStep, ...]
    selected_step: OptHistoryStep | None
    sample_times: dict[str, np.ndarray]
    num_start_layouts: int
    moves: tuple[OptHistoryMove, ...] = ()


@dataclass(frozen=True, slots=True)
class OptHistory:
    """Searches in evaluation order and the index of the returned layout's run."""

    runs: tuple[OptHistoryRun, ...]
    selected_run_index: int | None
    term_labels: tuple[str, ...] = ()


@dataclass(slots=True)
class _HistoryRecorder:
    stride: int
    steps: list[OptHistoryStep]
    last: OptHistoryStep | None = None
    best: float | None = None
    num_considered: int = 0
    num_scored: int = 0
    num_input_rejected: int = 0
    num_output_rejected: int = 0

    def record_score(self, score: float) -> None:
        self.num_scored += 1
        if self.best is None or score < self.best:
            self.best = score

    def record_step(
        self,
        iteration: int,
        objective: float | None,
        count: int | None,
        term_values: tuple[OptTermValue, ...],
    ) -> OptHistoryStep:
        step = OptHistoryStep(
            iteration,
            objective,
            self.best,
            count,
            self.num_considered,
            self.num_scored,
            self.num_input_rejected,
            self.num_output_rejected,
            term_values,
        )
        if self.last is None or iteration % self.stride == 0:
            self.steps.append(step)
        self.last = step
        return step

    def finish(
        self,
        selected: OptHistoryStep | None,
        sample_times: dict[str, np.ndarray],
        num_start_layouts: int,
        moves: tuple[OptHistoryMove, ...],
    ) -> OptHistoryRun:
        checkpoints = {step.iteration: step for step in self.steps}
        for step in (self.last, selected):
            if step is not None:
                checkpoints[step.iteration] = step
        return OptHistoryRun(
            tuple(checkpoints[index] for index in sorted(checkpoints)),
            selected,
            sample_times,
            num_start_layouts,
            moves,
        )
