# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Discretise a range of mounting angles about one axis."""

import numpy as np
from scipy.spatial.transform import Rotation


def gen_sensor_angles(
    *,
    axis: str,
    angle_range: tuple[float, float],
    step: float,
    degrees: bool = False,
    include_endpoint: bool = True,
) -> tuple[Rotation, ...]:
    """Generate evenly spaced rotations from the lower angle.

    The upper bound is included if it lies on the grid and include_endpoint is
    true. Set include_endpoint to false to omit a duplicate end of a full turn.
    """
    if axis not in ("x", "y", "z"):
        raise ValueError("The rotation axis must be x, y or z.")
    lower, upper = angle_range
    if not np.all(np.isfinite([lower, upper, step])) or step <= 0 or upper < lower:
        raise ValueError("Specify a finite ascending angle range and positive step.")
    num_steps = (upper - lower) / step
    if not np.isfinite(num_steps):
        raise ValueError("The angle range and step must give a finite grid size.")
    nearest_step = round(num_steps)
    on_grid = np.isclose(num_steps, nearest_step, rtol=0.0, atol=1e-12)
    last_step = nearest_step if on_grid else int(np.floor(num_steps))
    if on_grid and not include_endpoint:
        last_step -= 1
    if last_step < 0:
        raise ValueError("The angle range contains no candidates.")
    angles = lower + step * np.arange(last_step + 1)
    if on_grid and include_endpoint:
        angles[-1] = upper
    return tuple(Rotation.from_euler(axis, angles[:, None], degrees=degrees))
