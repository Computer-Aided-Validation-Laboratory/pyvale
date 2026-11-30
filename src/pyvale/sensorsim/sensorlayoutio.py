# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 The Computer Aided Validation Team
# ==============================================================================

"""Versioned JSON I/O for named sensor layouts."""

import json
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

from pyvale.sensorsim.integratortype import EIntSpatialType
from pyvale.sensorsim.sensordata import SensorData

__all__ = ["load_sensor_layout", "save_sensor_layout"]

_LAYOUT_VERSION = 1


class _LayoutArray(TypedDict):
    name: str
    positions: list[list[float]]
    sample_times: list[float] | None
    quaternions_xyzw: list[list[float]] | None
    spatial_averager: str | None
    spatial_dims: list[float] | None


def save_sensor_layout(path: Path | str, layout: Mapping[str, SensorData]) -> None:
    """Save ordered nominal SensorData with scalar-last rotation quaternions."""
    path = Path(path)
    arrays = [_encode_array(name, data) for name, data in layout.items()]
    contents = json.dumps(
        {"version": _LAYOUT_VERSION, "arrays": arrays}, indent=2, allow_nan=False
    )
    # Write alongside the destination so it can be replaced atomically.
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(contents + "\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_sensor_layout(path: Path | str) -> dict[str, SensorData]:
    """Load a named layout suitable for ExperimentSimulator.run_layouts()."""
    contents = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(contents, dict):
        raise ValueError("A sensor layout must be a JSON object.")
    version = contents.get("version")
    if type(version) is not int or version != _LAYOUT_VERSION:
        raise ValueError(f"Unsupported sensor layout version {version!r}.")
    arrays = contents.get("arrays")
    if not isinstance(arrays, list):
        raise ValueError("A sensor layout must contain an ordered list of arrays.")

    layout: dict[str, SensorData] = {}
    for entry in arrays:
        if not isinstance(entry, dict) or (
            entry.keys() != _LayoutArray.__annotations__.keys()
        ):
            raise ValueError("A sensor layout array has missing or unexpected fields.")
        name = entry["name"]
        if not isinstance(name, str) or not name:
            raise ValueError("Sensor array names must be nonempty strings.")
        if name in layout:
            raise ValueError(f"Duplicate sensor array name {name!r}.")
        try:
            positions = _as_positions(entry["positions"])
            times = entry["sample_times"]
            dimensions = entry["spatial_dims"]
            spatial_averager = entry["spatial_averager"]
            if spatial_averager is not None and (
                not isinstance(spatial_averager, str)
                or spatial_averager not in EIntSpatialType.__members__
            ):
                raise ValueError(f"Unknown spatial averager {spatial_averager!r}.")
            quaternions = _as_quaternions(entry["quaternions_xyzw"], len(positions))
            layout[name] = SensorData(
                positions=positions,
                sample_times=(
                    None if times is None else _as_array(times, "Sample times", (None,))
                ),
                angles=(
                    # Keep the stored rotations exact for seeded layout replay.
                    None if quaternions is None else tuple(
                        Rotation(quaternion, normalize=False)
                        for quaternion in quaternions
                    )
                ),
                spatial_averager=(
                    None if spatial_averager is None
                    else EIntSpatialType[spatial_averager]
                ),
                spatial_dims=(
                    None if dimensions is None
                    else _as_array(dimensions, "Spatial dimensions", (3,))
                ),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"Sensor array {name!r}: {error}") from error
    return layout


def _encode_array(name: str, data: SensorData) -> _LayoutArray:
    if not isinstance(name, str) or not name:
        raise ValueError("Sensor array names must be nonempty strings.")
    if not isinstance(data, SensorData):
        raise TypeError(f"Sensor array {name!r} must specify SensorData.")
    positions = _as_positions(data.positions)
    quaternions = None
    if data.angles is not None:
        if any(
            not isinstance(angle, Rotation) or not angle.single
            for angle in data.angles
        ):
            raise ValueError("Sensor angles must each be a single SciPy Rotation.")
        rotation_values = [angle.as_quat() for angle in data.angles]
        quaternions = _as_quaternions(rotation_values, len(positions))

    averager = data.spatial_averager
    if averager is not None and not isinstance(averager, EIntSpatialType):
        raise ValueError("Spatial averager must be an EIntSpatialType member.")
    times = data.sample_times
    dimensions = data.spatial_dims
    return {
        "name": name,
        "positions": positions.tolist(),
        "sample_times": (
            None if times is None
            else _as_array(times, "Sample times", (None,)).tolist()
        ),
        "quaternions_xyzw": None if quaternions is None else quaternions.tolist(),
        "spatial_averager": None if averager is None else averager.name,
        "spatial_dims": (
            None if dimensions is None
            else _as_array(dimensions, "Spatial dimensions", (3,)).tolist()
        ),
    }


def _as_positions(value: object) -> npt.NDArray[np.float64]:
    if isinstance(value, list) and not value:
        # JSON encodes an empty (0, 3) array as an empty list.
        return np.empty((0, 3), dtype=np.float64)
    return _as_array(value, "Sensor positions", (None, 3))


def _as_quaternions(
    value: object, count: int
) -> npt.NDArray[np.float64] | None:
    if value is None:
        return None
    if count == 0 and isinstance(value, list) and not value:
        return np.empty((0, 4), dtype=np.float64)
    quaternions = _as_array(value, "Sensor quaternions", (None, 4))
    if len(quaternions) not in (1, count):
        raise ValueError("Specify one rotation or one per sensor.")
    if not np.allclose(np.linalg.norm(quaternions, axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("Sensor quaternions must have unit norm.")
    return quaternions


def _as_array(
    value: object, name: str, shape: tuple[int | None, ...]
) -> npt.NDArray[np.float64]:
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a numeric array of shape {shape}.") from error
    if (
        array.ndim != len(shape)
        or any(
            size is not None and size != actual
            for size, actual in zip(shape, array.shape, strict=True)
        )
        or array.dtype.kind not in "iuf"
    ):
        raise ValueError(f"{name} must be a numeric array of shape {shape}.")
    with np.errstate(over="ignore"):
        converted = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(converted)):
        raise ValueError(f"{name} must be representable as finite float64 values.")
    return converted
