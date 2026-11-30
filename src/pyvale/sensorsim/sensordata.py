# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from pyvale.sensorsim.integratortype import EIntSpatialType


@dataclass(slots=True)
class SensorData:
    # Positions are (sensor, xyz). Missing times use the field's time steps.
    positions: np.ndarray | None = None
    sample_times: np.ndarray | None = None
    # One shared rotation or one per sensor, in position order.
    angles: tuple[Rotation, ...] | None = None
    spatial_averager: EIntSpatialType | None = None
    # Footprint dimensions along the sensor's local x, y and z axes.
    spatial_dims: np.ndarray | None = None
