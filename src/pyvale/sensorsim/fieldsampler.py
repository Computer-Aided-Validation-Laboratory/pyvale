# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import numpy as np
import pyvista as pv
from pyvale.sensorsim.enums import ETimeInterp
from pyvale.sensorsim.field import IField
from pyvale.sensorsim.fieldinterpmesh import sample_pyvista_grid as _sample_pyvista_grid
from pyvale.sensorsim.sensordata import SensorData
from pyvale.sensorsim.integratorfactory import build_spatial_averager


def sample_field_with_sensor_data(field: IField, sensor_data: SensorData
                                  ) -> np.ndarray:
    """Samples (interpolates) an `IField` object using the parameters specified
    in the `SensorData` object.

    Parameters
    ----------
    field : IField
        The simulated physical field that the sensors will samples from. This is
        normally a `FieldScalar`, `FieldVector` or `FieldTensor`.
    sensor_data : SensorData
        Contains sensor array parameters including: number of sensors, positions
        and sample times. See the `SensorData` class for more information.

    Returns
    -------
    np.ndarray
        Array of sampled sensor measurements with shape=(num_sensors,
        num_field_components,num_time_steps).
    """
    if sensor_data.spatial_averager is None:
        return field.sample_field(sensor_data.positions,
                                  sensor_data.sample_times,
                                  sensor_data.angles)

    spatial_integrator = build_spatial_averager(field,sensor_data)
    return spatial_integrator.calc_averages()


def sample_pyvista_grid(
    components: tuple[str, ...],
    pyvista_grid: pv.UnstructuredGrid,
    sim_time_steps: np.ndarray,
    points: np.ndarray,
    sample_times: np.ndarray | None = None,
    *,
    time_interp: ETimeInterp = ETimeInterp.LINEAR,
) -> np.ndarray:
    """Sample the mesh at points and optionally interpolate the time axis."""
    return _sample_pyvista_grid(
        components,
        pyvista_grid,
        sim_time_steps,
        points,
        sample_times,
        time_interp=time_interp,
    )
