# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================
import numpy as np

import pyvale.mooseherder as mh
from pyvale.sensorsim.sensorarray import ISensorArray


def print_measurements(sens_array: ISensorArray,
                       sensors: int | slice,
                       components: int | slice,
                       time_steps: int | slice)  -> None:
    measurement =  sens_array.get_measurements()
    truth = sens_array.get_truth()
    rand_errs = sens_array.get_errors_random()
    sys_errs = sens_array.get_errors_systematic()
    tot_errs = sens_array.get_errors_total()

    print(f"measurement.shape = \n    {measurement.shape}")
    print(f"measurement = \n    {measurement[sensors,components,time_steps]}")
    print(f"truth = \n    {truth[sensors,components,time_steps]}")

    if rand_errs is not None:
        print(f"random errors = \n    {rand_errs[sensors,components,time_steps]}")

    if sys_errs is not None:
        print(f"systematic errors = \n    {sys_errs[sensors,components,time_steps]}")

    if tot_errs is not None:
        print(f"total errors = \n    {tot_errs[sensors,components,time_steps]}")
