# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, auto
from math import log, log1p

import numpy as np
import numpy.typing as npt

from pyvale.sensoropt.designspace import _calculate_sensor_cost
from pyvale.sensoropt.evalstrat import EvalStrat
from pyvale.sensoropt.fieldrecon import FieldReconNearest, IFieldRecon
from pyvale.sensoropt.sampletimes import _validate_sample_times
from pyvale.sensorsim.enums import EExpSimKeys
from pyvale.sensorsim.sensordata import SensorData

ExperimentData = Mapping[tuple[str, str, EExpSimKeys], npt.NDArray[np.float64]]


class IObjFunc(ABC):
    @abstractmethod
    def get_required_outputs(self) -> frozenset[EExpSimKeys]: ...

    @abstractmethod
    def eval(
        self,
        *,
        sensor_data: Mapping[str, SensorData],
        experiment_data: ExperimentData,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]: ...


class IObjNormalisation(ABC):
    @abstractmethod
    def eval(self, score: float) -> float: ...


@dataclass(slots=True, kw_only=True)
class ObjNormAffine(IObjNormalisation):
    gain: float
    offset: float = 0.0

    def eval(self, score: float) -> float:
        if not np.isfinite(self.gain) or self.gain <= 0 or not np.isfinite(self.offset):
            raise ValueError(
                "Affine normalisation requires positive gain and finite parameters."
            )
        return self.gain * score + self.offset


@dataclass(slots=True, kw_only=True)
class ObjNormLog(IObjNormalisation):
    reference: float

    def eval(self, score: float) -> float:
        if not np.isfinite(self.reference) or self.reference <= 0 or score <= 0:
            raise ValueError(
                "Log normalisation requires a positive score and reference."
            )
        return log(score) - log(self.reference)


@dataclass(slots=True, kw_only=True)
class ObjNormLog1p(IObjNormalisation):
    reference: float

    def eval(self, score: float) -> float:
        if not np.isfinite(self.reference) or self.reference <= 0 or score < 0:
            raise ValueError(
                "Log1p normalisation requires a nonnegative score and a "
                "positive reference."
            )
        return log1p(score / self.reference)


@dataclass(slots=True, kw_only=True)
class ObjTerm:
    objective: IObjFunc
    eval_strat: EvalStrat | None = None
    weight: float = 1.0
    normalisation: IObjNormalisation | None = None
    empty_score: float | None = None
    sensor_keys: tuple[str, ...] | None = None
    label: str | None = None


@dataclass(slots=True, kw_only=True)
class ObjSensorCost(IObjFunc):
    unit_costs: Mapping[str, float]

    def get_required_outputs(self) -> frozenset[EExpSimKeys]:
        return frozenset()

    def eval(
        self,
        *,
        sensor_data: Mapping[str, SensorData],
        experiment_data: ExperimentData,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        cost = _calculate_sensor_cost(sensor_data, self.unit_costs)
        return np.array(cost, dtype=np.float64)


class ESignalAxis(Enum):
    POSITION = auto()
    COMPONENT = auto()
    TIME = auto()


class ESignalReduce(Enum):
    L2 = auto()
    RMS = auto()
    MEAN = auto()
    MAX = auto()
    MIN = auto()
    MAX_ABS = auto()


@dataclass(slots=True, kw_only=True)
class SignalReduction:
    axis: ESignalAxis | tuple[ESignalAxis, ...]
    method: ESignalReduce


_SIGNAL_AXES = (ESignalAxis.POSITION, ESignalAxis.COMPONENT, ESignalAxis.TIME)


@dataclass(slots=True, kw_only=True)
class ObjSignal(IObjFunc):
    sensor_keys: tuple[str, ...]
    reductions: ESignalReduce | tuple[SignalReduction, ...]
    time_index: int | None = None

    def get_required_outputs(self) -> frozenset[EExpSimKeys]:
        return frozenset({EExpSimKeys.TRUTH})

    def eval(
        self,
        *,
        sensor_data: Mapping[str, SensorData],
        experiment_data: ExperimentData,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        if not self.sensor_keys:
            raise ValueError("ObjSignal requires at least one sensor array key.")

        axes = list(_SIGNAL_AXES)
        if self.time_index is not None:
            axes.remove(ESignalAxis.TIME)

        steps: list[tuple[tuple[int, ...], bool, ESignalReduce]] = []

        reductions = self.reductions
        if isinstance(reductions, ESignalReduce):
            reductions = (SignalReduction(axis=tuple(axes), method=reductions),)

        for reduction in reductions:
            named_axes = reduction.axis

            if isinstance(named_axes, ESignalAxis):
                named_axes = (named_axes,)
            if not named_axes or len(set(named_axes)) != len(named_axes):
                raise ValueError("A signal reduction needs distinct axes.")
            if any(axis not in axes for axis in named_axes):
                raise ValueError("Each available signal axis can be reduced only once.")
            indices = tuple(axes.index(axis) + 1 for axis in named_axes)
            steps.append(
                (indices, ESignalAxis.POSITION in named_axes, reduction.method)
            )
            for axis in named_axes:
                axes.remove(axis)

        if axes:
            raise ValueError("Reduce all signal axes or select a single time sample.")

        losses: list[npt.NDArray[np.float64]] = []

        for scenario_key in scenario_keys:
            histories: list[npt.NDArray[np.float64]] = []

            for sensor_key in self.sensor_keys:
                output_key = (scenario_key, sensor_key, EExpSimKeys.TRUTH)
                if output_key not in experiment_data:
                    continue
                truth = experiment_data[output_key]
                if truth.ndim != 4 or truth.size == 0:
                    raise ValueError("Signal histories must be nonempty 4D arrays.")
                if self.time_index is not None:
                    truth = truth[..., self.time_index]
                histories.append(truth)

            if not histories:
                raise ValueError(
                    "Signal scoring requires at least one selected sensor."
                )

            for indices, pool_positions, method in steps:
                if pool_positions and len(histories) > 1:
                    pooled: list[npt.NDArray[np.float64]] = []
                    for history in histories:
                        remaining = tuple(
                            index
                            for index in range(history.ndim)
                            if index not in indices
                        )
                        ordered = history.transpose(remaining + indices)
                        kept_shape = ordered.shape[: len(remaining)]
                        pooled.append(ordered.reshape(*kept_shape, -1))
                    histories = [np.concatenate(pooled, axis=-1)]
                    indices = (-1,)
                histories = [
                    _reduce_signal(history, axes=indices, method=method)
                    for history in histories
                ]

            losses.append(-histories[0])

        return np.stack(losses, axis=0)


def _reduce_signal(
    values: npt.NDArray[np.float64],
    *,
    axes: tuple[int, ...],
    method: ESignalReduce,
) -> npt.NDArray[np.float64]:
    match method:
        case ESignalReduce.L2:
            return np.sqrt(np.sum(np.square(values), axis=axes))
        case ESignalReduce.RMS:
            return np.sqrt(np.mean(np.square(values), axis=axes))
        case ESignalReduce.MEAN:
            return np.mean(values, axis=axes)
        case ESignalReduce.MAX:
            return np.max(values, axis=axes)
        case ESignalReduce.MIN:
            return np.min(values, axis=axes)
        case ESignalReduce.MAX_ABS:
            return np.max(np.abs(values), axis=axes)
    raise ValueError(f"Unsupported signal reduction {method!r}.")


@dataclass(slots=True, kw_only=True)
class ObjSignalToNoise(IObjFunc):
    sensor_keys: tuple[str, ...]
    noise_rms: float
    min_snr_db: float = -120.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.noise_rms) or self.noise_rms <= 0:
            raise ValueError("noise_rms must be positive and finite.")
        if not np.isfinite(self.min_snr_db):
            raise ValueError("min_snr_db must be finite.")

    def get_required_outputs(self) -> frozenset[EExpSimKeys]:
        return frozenset({EExpSimKeys.TRUTH})

    def eval(
        self,
        *,
        sensor_data: Mapping[str, SensorData],
        experiment_data: ExperimentData,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        signal_rms = -ObjSignal(
            sensor_keys=self.sensor_keys,
            reductions=ESignalReduce.RMS,
        ).eval(
            sensor_data=sensor_data,
            experiment_data=experiment_data,
            scenario_keys=scenario_keys,
        )
        with np.errstate(divide="ignore"):
            snr_db = 20.0 * (np.log10(signal_rms) - np.log10(self.noise_rms))
        return -np.maximum(snr_db, self.min_snr_db)


class EErrMetric(Enum):
    RMSE = auto()
    MAE = auto()
    MAX_ERR = auto()  # Maximum absolute error.


class EReconRef(Enum):
    SIM_SCENARIO = auto()
    MEAN_SCENARIO = auto()
    MEDIAN_SCENARIO = auto()


def _reduce_error(
    error: npt.NDArray[np.float64], *, metric: EErrMetric, axes: tuple[int, ...]
) -> npt.NDArray[np.float64]:
    match metric:
        case EErrMetric.RMSE:
            return np.sqrt(np.mean(np.square(error), axis=axes))
        case EErrMetric.MAE:
            return np.mean(np.abs(error), axis=axes)
        case EErrMetric.MAX_ERR:
            return np.max(np.abs(error), axis=axes)
        case _:
            raise ValueError(f"Unsupported error metric {metric!r}.")


@dataclass(slots=True, kw_only=True)
class ObjMeasErr(IObjFunc):
    sensor_keys: tuple[str, ...]
    metric: EErrMetric = EErrMetric.RMSE

    def get_required_outputs(self) -> frozenset[EExpSimKeys]:
        return frozenset({EExpSimKeys.MEASUREMENT, EExpSimKeys.TRUTH})

    def eval(
        self,
        *,
        sensor_data: Mapping[str, SensorData],
        experiment_data: ExperimentData,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        selected_keys = tuple(key for key in self.sensor_keys if key in sensor_data)
        if not selected_keys:
            raise ValueError("Measurement error scoring requires a selected sensor.")

        scenario_losses: list[npt.NDArray[np.float64]] = []
        for scenario in scenario_keys:
            errors: list[npt.NDArray[np.float64]] = []
            for key in selected_keys:
                measured = experiment_data[scenario, key, EExpSimKeys.MEASUREMENT]
                truth = experiment_data[scenario, key, EExpSimKeys.TRUTH]
                if (
                    measured.ndim != 4
                    or not measured.size
                    or measured.shape != truth.shape
                ):
                    raise ValueError(
                        "Measurement and truth need matching 4D histories."
                    )
                errors.append((measured - truth).reshape(measured.shape[0], -1))

            pooled = errors[0] if len(errors) == 1 else np.concatenate(errors, axis=1)
            scenario_losses.append(_reduce_error(pooled, metric=self.metric, axes=(1,)))

        return np.stack(scenario_losses)


@dataclass(slots=True, kw_only=True)
class ObjFieldRecon(IObjFunc):
    target_positions: npt.NDArray[np.float64]
    target_values: Mapping[str, npt.NDArray[np.float64]] | None = None
    sensor_keys: tuple[str, ...]
    component_index: int
    metric: EErrMetric = EErrMetric.RMSE
    reconstructor: IFieldRecon | None = None
    reference_field: str | None = None
    reference_mode: EReconRef = EReconRef.SIM_SCENARIO
    reference_weights: Mapping[str, float] | None = None
    target_times: npt.NDArray[np.float64] | None = None

    def get_required_outputs(self) -> frozenset[EExpSimKeys]:
        return frozenset({EExpSimKeys.MEASUREMENT, EExpSimKeys.SENSOR_TIMES})

    def eval(
        self,
        *,
        sensor_data: Mapping[str, SensorData],
        experiment_data: ExperimentData,
        scenario_keys: tuple[str, ...],
    ) -> npt.NDArray[np.float64]:
        if self.target_values is None:
            raise ValueError(
                "Reference field values must be resolved before evaluation."
            )
        active_keys: tuple[str, ...] = tuple(
            key for key in self.sensor_keys if key in sensor_data
        )
        if not active_keys:
            raise ValueError("Field reconstruction requires an active sensor array.")
        first_key = active_keys[0]

        positions: list[npt.NDArray[np.float64]] = []

        for key in active_keys:
            sensor_positions = sensor_data[key].positions
            if sensor_positions is None:
                raise ValueError(f"Sensor array {key!r} requires positions.")
            positions.append(sensor_positions)

        sensor_positions = np.concatenate(positions, axis=0)
        reconstructor = self.reconstructor
        if reconstructor is None:
            reconstructor = FieldReconNearest()

        losses: list[npt.NDArray[np.float64]] = []

        for scenario_key in scenario_keys:
            if len(active_keys) > 1:
                times = experiment_data[
                    scenario_key, first_key, EExpSimKeys.SENSOR_TIMES
                ]
                for key in active_keys[1:]:
                    if not np.array_equal(
                        times,
                        experiment_data[scenario_key, key, EExpSimKeys.SENSOR_TIMES],
                    ):
                        raise ValueError(
                            "Pooled reconstruction requires matching sample times."
                        )
            measurements: npt.NDArray[np.float64] = np.concatenate(
                [
                    experiment_data[scenario_key, key, EExpSimKeys.MEASUREMENT]
                    for key in active_keys
                ],
                axis=1,
            )
            # The selected component uses a common time grid and equal nodal weights.
            sensor_values = np.moveaxis(
                measurements[:, :, self.component_index, :], 1, 0
            )
            nodal_values = reconstructor.reconstruct(
                sensor_positions=sensor_positions,
                sensor_values=sensor_values,
                target_positions=self.target_positions,
            )
            predicted = np.moveaxis(nodal_values, 0, 1)

            if self.target_times is not None:
                target_times = _validate_sample_times(self.target_times)
                acquired = _validate_sample_times(
                    experiment_data[scenario_key, first_key, EExpSimKeys.SENSOR_TIMES]
                )
                if len(acquired) != predicted.shape[-1]:
                    raise ValueError(
                        "Acquired times must match the measurement time axis."
                    )
                if target_times[0] < acquired[0] or target_times[-1] > acquired[-1]:
                    raise ValueError(
                        "Acquired times must cover the target time window."
                    )
                if len(acquired) > 1 and not np.array_equal(acquired, target_times):
                    right = np.searchsorted(acquired, target_times).clip(
                        1, len(acquired) - 1
                    )
                    left = right - 1
                    weight = (target_times - acquired[left]) / (
                        acquired[right] - acquired[left]
                    )
                    predicted = (1.0 - weight) * predicted[
                        ..., left
                    ] + weight * predicted[..., right]
            reference = self.target_values[scenario_key]
            if reference.shape != predicted.shape[1:]:
                raise ValueError(
                    "Reference values must match the target and time axes."
                )
            losses.append(
                _reduce_error(predicted - reference, metric=self.metric, axes=(1, 2))
            )

        return np.stack(losses, axis=0)
