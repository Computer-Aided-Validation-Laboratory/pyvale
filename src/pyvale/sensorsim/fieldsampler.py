# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import numpy as np
from scipy.spatial.transform import Rotation

from pyvale.sensorsim.field import IField
from pyvale.sensorsim.integratortype import EIntSpatialType
from pyvale.sensorsim.sensordata import SensorData

_CORNERS = ((-1, -1, 0), (-1, 1, 0), (1, -1, 0), (1, 1, 0))
_EDGES_AND_CENTRE = ((-1, 0, 0), (0, -1, 0), (0, 1, 0), (1, 0, 0), (0, 0, 0))


def sample_field_with_sensor_data(field: IField, sensor_data: SensorData) -> np.ndarray:
    positions = sensor_data.positions
    times = sensor_data.sample_times
    angles = sensor_data.angles
    method = sensor_data.spatial_averager
    if positions is None:
        raise ValueError("Sensor positions are required.")
    if method is None:
        return field.sample_field(positions, times, angles)

    dimensions = sensor_data.spatial_dims
    if dimensions is None or dimensions.shape != (3,):
        raise ValueError("Spatial averaging requires three footprint dimensions.")

    # Reference nodes lie in the local XY plane. Weights sum to one so the
    # footprint Jacobian cancels when converting the integral to an average.
    weights = None
    match method:
        case EIntSpatialType.RECT1PT:
            return field.sample_field(positions, times, angles)
        case EIntSpatialType.RECT4PT:
            offsets = np.asarray(_CORNERS) * (0.5 * dimensions)
        case EIntSpatialType.RECT9PT:
            offsets = np.asarray(_CORNERS + _EDGES_AND_CENTRE) * (dimensions / 3.0)
        case EIntSpatialType.QUAD4PT:
            offsets = np.asarray(_CORNERS) * (dimensions / (2.0 * np.sqrt(3.0)))
        case EIntSpatialType.QUAD9PT:
            offsets = np.asarray(_CORNERS + _EDGES_AND_CENTRE) * (
                0.5 * np.sqrt(0.6) * dimensions
            )
            weights = np.array((25, 25, 25, 25, 40, 40, 40, 40, 64)) / 324.0
        case _:
            raise ValueError(f"Unsupported spatial averaging method {method!r}.")

    point_angles = angles
    if angles is None:
        points = positions[:, None, :] + offsets[None, :, :]
    elif len(angles) == 1:
        points = positions[:, None, :] + angles[0].apply(offsets)[None, :, :]
    else:
        if len(angles) != len(positions):
            raise ValueError("Supply one rotation or one per sensor.")
        rotation_matrices = Rotation.concatenate(angles).as_matrix()
        points = np.einsum("sij,qj->sqi", rotation_matrices, offsets)
        points += positions[:, None, :]
        point_angles = tuple(angle for angle in angles for _ in offsets)

    samples = field.sample_field(points.reshape(-1, 3), times, point_angles)
    # Axes are (sensor, integration point, component, time).
    samples = samples.reshape(len(positions), len(offsets), *samples.shape[1:])
    if weights is None:
        return np.mean(samples, axis=1)
    return np.average(samples, axis=1, weights=weights)
