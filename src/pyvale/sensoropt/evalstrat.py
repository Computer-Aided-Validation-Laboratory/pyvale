# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Physics sampling and ordered reductions of virtual experiment losses."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, auto
from numbers import Integral

import numpy as np
import numpy.typing as npt

from pyvale.dataio.simdata import SimData


class ISimSampler(ABC):
    """Configure and draw one batch of physics scenarios per optimisation."""

    num_sim_scenarios: int

    @abstractmethod
    def sample(self, *, rng: np.random.Generator) -> tuple[SimData, ...]:
        """Return num_sim_scenarios cases in draw order."""


@dataclass(slots=True, kw_only=True)
class SimSamplerLibrary(ISimSampler):
    """Sample a named library uniformly or using relative case weights.

    With replacement, a case may appear several times in a batch. Each draw
    counts equally in subsequent evaluation reductions by default.
    """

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


class ESampling(Enum):
    """How virtual experiments are allocated to physics scenarios."""

    NESTED = auto()
    PAIRED = auto()


class EEvalAxis(Enum):
    """Named axes of an objective's loss array."""

    SIM_SCENARIO = 0
    VIRTUAL_EXP = 1


class IEvalReduction(ABC):
    """Reduce one axis, retaining it as a singleton in the returned array."""

    axis: EEvalAxis

    @abstractmethod
    def reduce(
        self,
        losses: npt.NDArray[np.float64],
        *,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        """Return the reduced losses."""


@dataclass(slots=True, kw_only=True)
class EvalStrat:
    """Ordered reductions over a loss array shaped (sim_scenario, virtual_exp)."""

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
    """Mean loss with optional relative weights for named scenarios."""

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
    """Median loss."""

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
    """Worst loss."""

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
    """Mean loss plus a penalty times the population variance."""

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
        variance = np.var(losses, axis=self.axis.value, keepdims=True)
        return mean + self.penalty * variance


@dataclass(slots=True, kw_only=True)
class EvalMeanStd(IEvalReduction):
    """Mean loss plus a penalty times the population standard deviation."""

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
        deviation = np.std(losses, axis=self.axis.value, keepdims=True)
        return mean + self.penalty * deviation


@dataclass(slots=True, kw_only=True)
class EvalMedianMAD(IEvalReduction):
    """Median loss plus a penalty times the unscaled median absolute deviation."""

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
        deviation = np.median(
            np.abs(losses - median), axis=self.axis.value, keepdims=True
        )
        return median + self.penalty * deviation


@dataclass(slots=True, kw_only=True)
class EvalQuantile(IEvalReduction):
    """Loss quantile with linear interpolation between sorted samples."""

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
    """Average the worst (1 - probability) mass of the empirical distribution.

    Each loss has equal mass. Include only the needed fraction of the loss at
    the tail boundary when the tail size is not a whole number of samples.
    """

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
        ordered = np.sort(np.moveaxis(losses, axis, -1), axis=-1)
        tail_size = ordered.shape[-1] * (1.0 - self.probability)
        full_samples = int(tail_size)
        fraction = tail_size - full_samples

        tail_sum = np.sum(ordered[..., ordered.shape[-1] - full_samples :], axis=-1)
        if fraction:
            tail_sum += fraction * ordered[..., -full_samples - 1]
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
