# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from abc import ABC, abstractmethod
from itertools import chain, repeat

import numpy as np
from scipy.spatial.transform import Rotation

from pyvale.sensorsim.sensordata import SensorData


def create_int_pt_array(sens_data: SensorData,
                        int_pt_offsets: np.ndarray,
                        ) -> np.ndarray:
    """Creates the integration point locations in local coordinates based on the
    specified offsets from the local origin.

    Parameters
    ----------
    sens_data : SensorData
        Contains the parameters of the sensor array including: positions, sample
        times and orientations. If specified the sensor orientations are used
        to rotate the positions of the integration points.
    int_pt_offsets : np.ndarray
        Offsets of the intergation points in non-rotated local coordinates.

    Returns
    -------
    np.ndarray
        The integration point locations in world (simulation) coordinates. The
        rows of the array are all the integration points for all sensors and the
        columns are the X,Y,Z coordinates. shape=(num_sensors*num_int_points,3).
    """
    n_sens = sens_data.positions.shape[0]
    n_int_pts = int_pt_offsets.shape[0]

    angles = sens_data.angles
    if angles is not None and len(angles) == 1:
        int_pt_offsets = angles[0].apply(int_pt_offsets)
        angles = None

    # shape=(n_sens*n_int_pts,n_dims)
    offset_array = np.tile(int_pt_offsets, (n_sens, 1))
    if angles is not None:
        for sensor_index, rotation in enumerate(angles):
            start = sensor_index * n_int_pts
            offset_array[start:start + n_int_pts] = rotation.apply(int_pt_offsets)

    # shape=(n_sens*n_int_pts,n_dims)
    int_pt_array = np.repeat(sens_data.positions,int_pt_offsets.shape[0],axis=0)

    return int_pt_array + offset_array


def _expand_int_pt_angles(
    angles: tuple[Rotation, ...] | None,
    num_points_per_sensor: int,
) -> tuple[Rotation, ...] | None:
    """Match the sensor-major point order from create_int_pt_array."""
    if angles is None or len(angles) <= 1 or num_points_per_sensor == 1:
        return angles
    return tuple(
        chain.from_iterable(repeat(angle, num_points_per_sensor) for angle in angles)
    )


class IIntegratorSpatial(ABC):
    """Interface (abstract base class) for spatial integrators. Used for
    averaging sensor values over a given space.
    """

    @abstractmethod
    def calc_averages(self, sens_data: SensorData) -> np.ndarray:
        """Abstract method. Calculates the spatial average for each sensor using
        the specified sensor dimensions and integration method. This is done by
        interpolating the sensor values at each sensors integration points.

        Parameters
        ----------
        sens_data : SensorData
            Contains the parameters of the sensor array including: positions,
            sample times, spatial averaging and orientations.

        Returns
        -------
        np.ndarray
            Array of simulated sensor measurements. shape=(num_sensors,
            num_field_components,num_time_steps).
        """


    @abstractmethod
    def get_averages(self) -> np.ndarray:
        """Abstract method. Returns the previously calculated spatial averages
        for each sensor. If these have not been calculated then `calc_averages`
        is called and the result is returned.

        Returns
        -------
        np.ndarray
            Array of simulated sensor measurements. shape=(num_sensors,
            num_field_components,num_time_steps).
        """


