# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 The Computer Aided Validation Team
# ==============================================================================

"""Parent-process console reporting for a discrete optimisation."""

from dataclasses import dataclass, field
from time import perf_counter

from pyvale.sensoropt.optimiser import (
    EOptStopCond,
    IDiscreteOptimiser,
    OptExchange,
    OptExhaustive,
    OptFixedLayout,
    OptGreedyBackward,
    OptGreedyForward,
    OptMultiStart,
)

_MIN_UPDATE_SECONDS = 1.0


@dataclass(slots=True)
class _OptProgress:
    """Track scored candidates independently of stored search history."""

    optimiser: IDiscreteOptimiser
    workers: int | None
    started: float = field(default_factory=perf_counter, init=False)
    best_cost: float | None = field(default=None, init=False)
    num_scored: int = field(default=0, init=False)
    schedule: int = field(default=1, init=False)
    num_schedules: int = field(default=1, init=False)
    start_index: int = field(default=1, init=False)
    step_total: int | None = field(default=None, init=False)
    last_update: float | None = field(default=None, init=False)
    pending: tuple[int, int | None] | None = field(default=None, init=False)
    strategy: IDiscreteOptimiser = field(init=False)
    candidate_steps: bool = field(init=False)

    def __post_init__(self) -> None:
        optimiser = self.optimiser
        self.strategy = (
            optimiser.optimiser if isinstance(optimiser, OptMultiStart) else optimiser
        )
        self.candidate_steps = isinstance(
            self.strategy, (OptExhaustive, OptFixedLayout)
        )
        match self.strategy:
            case OptGreedyForward(
                num_sensors=count, target_objective=target, candidates=sampling
            ):
                name = (
                    "Forward greedy"
                    if sampling is None
                    else "Stochastic forward greedy"
                )
                goal = (
                    f"{_sensor_count(count)} requested"
                    if count is not None
                    else f"target cost {_format_cost(target)}"
                )
            case OptGreedyBackward(num_sensors=count):
                name, goal = "Backward greedy", f"{_sensor_count(count)} requested"
            case OptExchange():
                name, goal = "Exchange", None
            case OptExhaustive():
                name, goal = "Exhaustive search", None
            case OptFixedLayout():
                name, goal = "Fixed layout", None
            case _:
                name, goal = type(self.strategy).__name__, None
        if isinstance(optimiser, OptMultiStart):
            name = f"Multistart {name.lower()}"
        count_workers = self.workers or 1
        worker_label = "worker" if count_workers == 1 else "workers"
        parts = [name]
        if goal is not None:
            parts.append(goal)
        parts.append(f"{count_workers} {worker_label}")
        print("[SensorOpt] " + " | ".join(parts), flush=True)

    def begin_schedule(self, schedule: int) -> None:
        self.schedule = schedule
        self.start_index = 1

    def record_score(self, cost: float) -> None:
        self.num_scored += 1
        if self.best_cost is None or cost < self.best_cost:
            self.best_cost = cost

    def record_step(self, iteration: int, sensor_count: int | None) -> None:
        if iteration == 0:
            match self.strategy:
                case OptGreedyForward(num_sensors=count) if count is not None:
                    self.step_total = count - (sensor_count or 0)
                case OptGreedyBackward(num_sensors=count) if sensor_count is not None:
                    self.step_total = sensor_count - count
            return

        now = perf_counter()
        self.pending = (iteration, sensor_count)
        if (
            not self.candidate_steps
            or self.last_update is None
            or now - self.last_update >= _MIN_UPDATE_SECONDS
        ):
            self._print_pending(now)

    def finish_run(self) -> None:
        self._print_pending(perf_counter())
        self.last_update = None
        self.step_total = None
        self.start_index += 1

    def finish(self, stop: EOptStopCond, sensor_count: int, cost: float | None) -> None:
        elapsed = perf_counter() - self.started
        reason = stop.name.lower().replace("_", " ")
        layout = "no layout" if cost is None else _sensor_count(sensor_count)
        print(
            f"[SensorOpt] Finished | {reason} | {layout} | "
            f"final cost {_format_cost(cost)} | {elapsed:.1f} s",
            flush=True,
        )

    def _print_pending(self, now: float) -> None:
        if self.pending is None:
            return
        iteration, sensor_count = self.pending
        parts = []
        if self.num_schedules > 1:
            parts.append(f"Schedule {self.schedule}/{self.num_schedules}")
        if isinstance(self.optimiser, OptMultiStart):
            parts.append(f"Start {self.start_index}")
        step = f"Candidate {iteration}" if self.candidate_steps else f"Step {iteration}"
        if self.step_total is not None and self.step_total > 0:
            step += f"/{self.step_total}"
        parts.append(step)
        if sensor_count is not None:
            parts.append(_sensor_count(sensor_count))
        parts.extend((
            f"{self.num_scored:,} scored",
            f"best cost {_format_cost(self.best_cost)}",
            f"{now - self.started:.1f} s",
        ))
        print("[SensorOpt] " + " | ".join(parts), flush=True)
        self.last_update = now
        self.pending = None


def _sensor_count(count: int) -> str:
    return f"{count} sensor" if count == 1 else f"{count} sensors"


def _format_cost(cost: float | None) -> str:
    return "unavailable" if cost is None else f"{cost:.6g}"
