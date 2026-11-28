# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Reported channels derived from sampled vector and symmetric tensor fields."""

from dataclasses import dataclass
from enum import Enum

import numpy as np
import numpy.typing as npt

from pyvale.sensorsim.field import IField
from pyvale.sensorsim.fieldtensor import FieldTensor
from pyvale.sensorsim.fieldvector import FieldVector


class EVecReduce(Enum):
    """Vector reductions expressed in the sensor coordinate frame."""

    MAGNITUDE = "magnitude"


class ETensReduce(Enum):
    """Reductions of the represented 2D or 3D symmetric tensor."""

    PRINCIPAL_MAX = "principal_max"
    PRINCIPAL_MIN = "principal_min"
    PRINCIPAL_VALUES = "principal_values"
    TRACE = "trace"
    MEAN_NORMAL = "mean_normal"
    DEVIATORIC_MAGNITUDE = "deviatoric_magnitude"


@dataclass(slots=True, kw_only=True, frozen=True)
class VecProjection:
    """Signed projection onto a direction in the sensor coordinate frame."""

    direction: tuple[float, ...]
    name: str = "projection"


SensorChannel = str | EVecReduce | ETensReduce | VecProjection
ChannelSelector = str | EVecReduce | ETensReduce


class _SensorChannels:
    def __init__(self, field: IField, channels: tuple[SensorChannel, ...]) -> None:
        if not channels:
            raise ValueError("Specify at least one reported channel.")

        source_keys = field.get_all_components()
        self._dimensions = field.get_spatial_dims().value
        self.keys: tuple[str, ...] = ()
        self._operations: list[int | EVecReduce | ETensReduce | np.ndarray] = []
        self.groups: dict[ChannelSelector, tuple[str, ...]] = {}

        for channel in channels:
            match channel:
                case str():
                    if channel not in source_keys:
                        raise ValueError(f"Unknown field component {channel!r}.")
                    keys = (channel,)
                    operation = source_keys.index(channel)
                case EVecReduce() | VecProjection():
                    if not isinstance(field, FieldVector):
                        raise TypeError("Vector reductions require a FieldVector.")
                    if len(source_keys) != self._dimensions:
                        raise ValueError(
                            "Vector components must match the field dimensions."
                        )
                    if isinstance(channel, VecProjection):
                        direction = np.asarray(channel.direction, dtype=np.float64)
                        if direction.shape != (self._dimensions,):
                            raise ValueError(
                                "Projection direction must match the field dimensions."
                            )
                        norm = np.linalg.norm(direction)
                        if not np.isfinite(norm) or norm == 0:
                            raise ValueError(
                                "Projection direction must be finite and nonzero."
                            )
                        keys = (channel.name,)
                        operation = direction / norm
                    else:
                        keys = (channel.value,)
                        operation = channel
                case ETensReduce():
                    if not isinstance(field, FieldTensor):
                        raise TypeError("Tensor reductions require a FieldTensor.")
                    expected = 3 if self._dimensions == 2 else 6
                    if len(source_keys) != expected:
                        raise ValueError(
                            "Tensor reductions require all symmetric components."
                        )
                    keys = (
                        tuple(
                            f"principal_{index + 1}"
                            for index in range(self._dimensions)
                        )
                        if channel is ETensReduce.PRINCIPAL_VALUES
                        else (channel.value,)
                    )
                    operation = channel
                case _:
                    raise TypeError(f"Unsupported sensor channel {channel!r}.")

            if any(not key or key in self.keys for key in keys):
                raise ValueError("Reported channel names must be nonempty and unique.")
            self.keys += keys
            self._operations.append(operation)
            if isinstance(channel, (EVecReduce, ETensReduce)):
                self.groups[channel] = keys

    def apply(self, values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Map (sensor, source component, time) to (sensor, channel, time)."""
        outputs: list[npt.NDArray[np.float64]] = []
        principal: npt.NDArray[np.float64] | None = None
        for operation in self._operations:
            if isinstance(operation, int):
                outputs.append(values[:, operation : operation + 1, :])
                continue

            if isinstance(operation, np.ndarray):
                projection = np.einsum("c,sct->st", operation, values)
                outputs.append(projection[:, None, :])
                continue

            if operation is EVecReduce.MAGNITUDE:
                outputs.append(np.linalg.norm(values, axis=1, keepdims=True))
                continue

            if operation in (
                ETensReduce.PRINCIPAL_MAX,
                ETensReduce.PRINCIPAL_MIN,
                ETensReduce.PRINCIPAL_VALUES,
            ):
                if principal is None:
                    principal = _principal_values(values, self._dimensions)
                if operation is ETensReduce.PRINCIPAL_MAX:
                    outputs.append(principal[:, :1, :])
                elif operation is ETensReduce.PRINCIPAL_MIN:
                    outputs.append(principal[:, -1:, :])
                else:
                    outputs.append(principal)
                continue

            normal = values[:, : self._dimensions, :]
            trace = np.sum(normal, axis=1, keepdims=True)
            if operation is ETensReduce.TRACE:
                outputs.append(trace)
            elif operation is ETensReduce.MEAN_NORMAL:
                outputs.append(trace / self._dimensions)
            else:
                deviatoric_normal = normal - trace / self._dimensions
                shear = values[:, self._dimensions :, :]
                norm_sq = np.sum(deviatoric_normal**2, axis=1, keepdims=True)
                norm_sq += 2.0 * np.sum(shear**2, axis=1, keepdims=True)
                outputs.append(np.sqrt(norm_sq))

        return np.concatenate(outputs, axis=1)


def _principal_values(
    values: npt.NDArray[np.float64], dimensions: int
) -> npt.NDArray[np.float64]:
    # Assemble symmetric matrices with shape (sensor, time, row, column).
    tensors = np.zeros((values.shape[0], values.shape[2], dimensions, dimensions))
    diagonal = np.arange(dimensions)
    tensors[..., diagonal, diagonal] = np.moveaxis(values[:, :dimensions, :], 1, -1)

    row, col = np.triu_indices(dimensions, k=1)
    shears = np.moveaxis(values[:, dimensions:, :], 1, -1)
    tensors[..., row, col] = shears
    tensors[..., col, row] = shears

    valid = np.all(np.isfinite(tensors), axis=(-2, -1))
    principal = np.full(tensors.shape[:-1], np.nan)
    principal[valid] = np.linalg.eigvalsh(tensors[valid])[..., ::-1]

    return np.moveaxis(principal, -1, 1)
