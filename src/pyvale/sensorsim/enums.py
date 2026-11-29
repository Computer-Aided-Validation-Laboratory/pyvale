# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================
from enum import Enum


class EExpSimKeys(Enum):
    """Kinds of experiment outputs and their stable storage labels."""

    MEASUREMENT = "meas"
    TRUTH = "truth"
    SYSTEMATIC_ERROR = "sys_errs"
    RANDOM_ERROR = "rand_errs"
    SENSOR_TIMES = "sens_times"
    SENSOR_POSITIONS = "sens_pos"
    PERTURBED_SENSOR_TIMES = "pert_sens_times"
    PERTURBED_SENSOR_POSITIONS = "pert_sens_pos"


class ETimeInterp(Enum):
    """Temporal interpolation for simulation-backed fields."""

    LINEAR = "linear"
    PCHIP = "pchip"
    CUBIC_BSPLINE = "cubic_bspline"

