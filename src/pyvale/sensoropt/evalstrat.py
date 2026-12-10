# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from numbers import Integral

import numpy as np
import numpy.typing as npt

from pyvale.dataio.simdata import SimData


class ISimSampler(ABC):
    num_sim_scenarios: int

    @abstractmethod
    def sample(self, *, rng: np.random.Generator) -> tuple[SimData, ...]: ...


@dataclass(slots=True, kw_only=True)
class SimSamplerLibrary(ISimSampler):
    library: Mapping[str, SimData]
    num_sim_scenarios: int
    weights: Mapping[str, float] | None = None
    replace: bool = True

    def sample(self, *, rng: np.random.Generator) -> tuple[SimData, ...]:
        count = self.num_sim_scenarios
        if not isinstance(count, Integral) or isinstance(count, bool) or count < 1:
            raise ValueError("num_sim_scenarios must be a positive integer.")
        if not self.library:
            raise ValueError("The simulation library must contain at least one case.")

        keys = tuple(self.library)
        weights = _get_scenario_weights(self.weights, keys)
        eligible = len(keys) if weights is None else np.count_nonzero(weights)
        if not self.replace and count > eligible:
            raise ValueError(
                "Too few eligible library cases to sample without replacement."
            )
        probabilities = None if weights is None else weights / weights.sum()
        indices = rng.choice(
            len(keys), size=int(count), replace=self.replace, p=probabilities
        )
        return tuple(self.library[keys[index]] for index in indices)


class EEvalAxis(Enum):
    SIM_SCENARIO = 0
    VIRTUAL_EXP = 1


class IEvalReduction(ABC):
    axis: EEvalAxis

    @abstractmethod
    def reduce(
        self,
        losses: npt.NDArray[np.float64],
        *,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]: ...


@dataclass(slots=True, kw_only=True)
class EvalStrat:
    reductions: tuple[IEvalReduction, ...]

    def reduce(
        self,
        losses: npt.NDArray[np.float64],
        *,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        if losses.ndim == 0:
            return losses
        if losses.ndim != 2 or losses.shape[0] != len(scenario_keys) or not losses.size:
            raise ValueError("Losses must have shape (sim_scenario, virtual_exp).")

        reduced_axes: set[EEvalAxis] = set()
        for step in self.reductions:
            if not isinstance(step.axis, EEvalAxis):
                raise TypeError("The reduction axis must be an EEvalAxis.")
            if step.axis in reduced_axes:
                raise ValueError("Each evaluation axis can be reduced only once.")
            reduced_axes.add(step.axis)

            expected_shape = list(losses.shape)
            expected_shape[step.axis.value] = 1
            losses = step.reduce(losses, scenario_keys=scenario_keys)
            if losses.shape != tuple(expected_shape):
                raise ValueError("A reduction must retain its axis with length one.")

        return losses


@dataclass(slots=True, kw_only=True)
class EvalMean(IEvalReduction):
    axis: EEvalAxis
    weights: Mapping[str, float] | None = None

    def reduce(
        self,
        losses: npt.NDArray[np.float64],
        *,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        if self.weights is not None and self.axis is not EEvalAxis.SIM_SCENARIO:
            raise ValueError("Weights require a mean over SIM_SCENARIO.")
        weights = _get_scenario_weights(self.weights, scenario_keys)
        return np.average(losses, axis=self.axis.value, weights=weights, keepdims=True)


@dataclass(slots=True, kw_only=True)
class EvalMedian(IEvalReduction):
    axis: EEvalAxis

    def reduce(
        self,
        losses: npt.NDArray[np.float64],
        *,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        return np.median(losses, axis=self.axis.value, keepdims=True)


@dataclass(slots=True, kw_only=True)
class EvalMax(IEvalReduction):
    axis: EEvalAxis

    def reduce(
        self,
        losses: npt.NDArray[np.float64],
        *,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        return np.max(losses, axis=self.axis.value, keepdims=True)


def _validate_penalty(penalty: float) -> None:
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("The dispersion penalty must be finite and nonnegative.")


@dataclass(slots=True, kw_only=True)
class EvalMeanVar(IEvalReduction):
    axis: EEvalAxis
    penalty: float

    def __post_init__(self) -> None:
        _validate_penalty(self.penalty)

    def reduce(
        self,
        losses: npt.NDArray[np.float64],
        *,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        mean = np.mean(losses, axis=self.axis.value, keepdims=True)
        if self.penalty == 0:
            return mean
        variance = np.var(losses, axis=self.axis.value, keepdims=True, mean=mean)
        return mean + self.penalty * variance


@dataclass(slots=True, kw_only=True)
class EvalMeanStd(IEvalReduction):
    axis: EEvalAxis
    penalty: float

    def __post_init__(self) -> None:
        _validate_penalty(self.penalty)

    def reduce(
        self,
        losses: npt.NDArray[np.float64],
        *,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        mean = np.mean(losses, axis=self.axis.value, keepdims=True)
        if self.penalty == 0:
            return mean
        deviation = np.std(losses, axis=self.axis.value, keepdims=True, mean=mean)
        return mean + self.penalty * deviation


@dataclass(slots=True, kw_only=True)
class EvalMedianMAD(IEvalReduction):
    axis: EEvalAxis
    penalty: float

    def __post_init__(self) -> None:
        _validate_penalty(self.penalty)

    def reduce(
        self,
        losses: npt.NDArray[np.float64],
        *,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        median = np.median(losses, axis=self.axis.value, keepdims=True)
        if self.penalty == 0:
            return median
        deviation = np.median(
            np.abs(losses - median), axis=self.axis.value, keepdims=True
        )
        return median + self.penalty * deviation


@dataclass(slots=True, kw_only=True)
class EvalQuantile(IEvalReduction):
    axis: EEvalAxis
    probability: float

    def __post_init__(self) -> None:
        if not 0 <= self.probability <= 1:
            raise ValueError("Quantile probability must be between zero and one.")

    def reduce(
        self,
        losses: npt.NDArray[np.float64],
        *,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        return np.quantile(
            losses, self.probability, axis=self.axis.value, keepdims=True
        )


@dataclass(slots=True, kw_only=True)
class EvalCVaR(IEvalReduction):
    axis: EEvalAxis
    probability: float

    def __post_init__(self) -> None:
        if not 0 <= self.probability < 1:
            raise ValueError(
                "CVaR probability must be at least zero and less than one."
            )

    def reduce(
        self,
        losses: npt.NDArray[np.float64],
        *,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        axis = self.axis.value
        num_samples = losses.shape[axis]
        if self.probability == 0:
            return np.mean(losses, axis=axis, keepdims=True)
        tail_size = num_samples * (1.0 - self.probability)
        full_samples = int(tail_size)
        if full_samples == 0:
            return np.max(losses, axis=axis, keepdims=True)
        fraction = tail_size - full_samples

        # Only the cutoff sample and the sum above it matter.
        tail_start = num_samples - full_samples
        cutoff = tail_start - int(fraction > 0)
        partitioned = np.partition(np.moveaxis(losses, axis, -1), cutoff, axis=-1)
        tail_sum = np.sum(partitioned[..., tail_start:], axis=-1)
        if fraction:
            tail_sum += fraction * partitioned[..., cutoff]
        return np.expand_dims(tail_sum / tail_size, axis=axis)


def _get_scenario_weights(
    weights: Mapping[str, float] | None, scenario_keys: tuple[str, ...]
) -> npt.NDArray[np.float64] | None:
    if weights is None:
        return None

    if set(weights) != set(scenario_keys):
        raise ValueError("Scenario weights must match the simulation scenario keys.")

    values = np.array([weights[key] for key in scenario_keys], dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values < 0) or not np.any(values > 0):
        raise ValueError(
            "Scenario weights must be finite, nonnegative and not all zero."
        )
    return values / np.max(values)
