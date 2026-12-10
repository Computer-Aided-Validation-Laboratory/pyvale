# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Temporal interpolation of a thermal transient
=============================================

Compare three temporal interpolators on a coarse set of simulation frames.
Use the omitted frames to check the interpolated trace at one thermocouple.
"""

from dataclasses import replace
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

import pyvale.data as dataset
import pyvale.dataio as io
import pyvale.geomops as geom
import pyvale.mooseherder as mh
import pyvale.sensorsim as sens

# %%
# 1. Sample a thermocouple at the native simulation times
# ------------------------------------------------------

sim_data: io.SimData = mh.ExodusLoader(dataset.thermal_2d_path()).load_all_sim_data()
sim_data = geom.scale_length_units(1000.0, sim_data)
native_times = cast(npt.NDArray[np.float64], sim_data.time)
nodal_fields = cast(dict[str, npt.NDArray[np.float64]], sim_data.node_vars)

limits = geom.get_sim_dims(sim_data)
positions = geom.gen_pos_grid_inside(
    num_sensors=(3, 2, 1),
    x_lims=limits["x"],
    y_lims=limits["y"],
    z_lims=(0.0, 0.0),
)[:1]
descriptor = sens.DescriptorFactory.temperature()
native_field = sens.FieldScalar(sim_data, "temperature", geom.EDim.TWOD)
native_array = sens.SensorsPoint(sens.SensorData(positions=positions), native_field)
native_trace: npt.NDArray[np.float64] = native_array.get_truth()[0, 0, :]

# %%
# 2. Keep every fifth frame and reconstruct the trace between frames
# -----------------------------------------------------------------

retained_indices = np.unique(
    np.r_[np.arange(0, len(native_times), 5), len(native_times) - 1]
)
held_out = np.ones(len(native_times), dtype=bool)
held_out[retained_indices] = False
coarse_data = replace(
    sim_data,
    time=native_times[retained_indices],
    node_vars={"temperature": nodal_fields["temperature"][:, retained_indices]},
)

dense_times = np.linspace(native_times[0], native_times[-1], 401)
# Include the original times so the held-out check uses exactly those times.
sample_times = np.union1d(dense_times, native_times)
native_sample_indices = np.searchsorted(sample_times, native_times)
sensor_data = sens.SensorData(positions=positions, sample_times=sample_times)

traces: dict[sens.ETimeInterp, npt.NDArray[np.float64]] = {}
errors: dict[sens.ETimeInterp, npt.NDArray[np.float64]] = {}
for method in sens.ETimeInterp:
    field = sens.FieldScalar(
        coarse_data, "temperature", geom.EDim.TWOD, time_interp=method
    )
    thermocouple = sens.SensorsPoint(sensor_data, field, descriptor)
    trace = thermocouple.get_truth()[0, 0, :]

    traces[method] = trace
    errors[method] = trace[native_sample_indices[held_out]] - native_trace[held_out]
    rmse = np.sqrt(np.mean(errors[method] ** 2))
    print(f"{method.name} held-out RMSE = {rmse:.3f} °C")

# %%
# 3. Plot the interpolated traces and the errors at omitted frames
# ---------------------------------------------------------------

figure, axes = plt.subplots(nrows=2, sharex=True, figsize=(9, 6), layout="constrained")
trace_axes, error_axes = axes
labels: dict[sens.ETimeInterp, str] = {
    sens.ETimeInterp.LINEAR: "Linear",
    sens.ETimeInterp.PCHIP: "PCHIP",
    sens.ETimeInterp.CUBIC_BSPLINE: "Cubic B-spline",
}
for method, trace in traces.items():
    (line,) = trace_axes.plot(sample_times, trace, label=labels[method])
    error_axes.plot(
        native_times[held_out],
        errors[method],
        color=line.get_color(),
        marker=".",
    )

trace_axes.scatter(
    native_times[retained_indices],
    native_trace[retained_indices],
    color="black",
    label="Retained simulation frames",
    zorder=3,
)
trace_axes.set_ylabel("Temperature [°C]")
trace_axes.legend()
error_axes.axhline(0.0, color="0.6", linewidth=1)
error_axes.set(xlabel="Time [s]", ylabel="Error at omitted frames [°C]")

output_path: Path = Path.cwd() / "pyvale-output" / "ext_ex7_temporal_interpolation"
output_path.mkdir(parents=True, exist_ok=True)
figure.savefig(output_path / "temporal_interpolation.png", dpi=160)
plt.close(figure)
