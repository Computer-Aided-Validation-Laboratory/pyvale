# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Design when to sample a transient
=================================
"""

from dataclasses import replace
from itertools import count
from pathlib import Path

import numpy as np

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.verif.analyticsimdatafactory import scalar_linear_2d

# %%
# 1. Load and prepare physics data
# --------------------------------

plate, _ = scalar_linear_2d()
coords = np.asarray(plate.coords)
x, y = coords[:, 0], coords[:, 1]
times = np.linspace(0.0, 1.0, 41)
peak_time = 0.45
envelope = np.exp(-0.5 * ((times - peak_time) / 0.18) ** 2)
ramp = times < peak_time
envelope[ramp] = np.clip((times[ramp] - 0.35) / (peak_time - 0.35), 0.0, 1.0)
blob = np.exp(-0.5 * (((x - 3.75) / 1.2) ** 2 + ((y - 4.5) / 1.0) ** 2))
temperature = 20.0 + 18.0 * blob[:, None] * envelope[None, :]
plate = replace(plate, time=times, node_vars={"temperature": temperature})
sites = geom.gen_pos_grid_inside(
    num_sensors=(4, 3, 1),
    x_lims=(0.0, 10.0),
    y_lims=(0.0, 7.5),
    z_lims=(0.0, 0.0),
)
field = sens.FieldScalar(plate, "temperature", geom.EDim.TWOD)

# %%
# 2. Build virtual sensors
# ------------------------

baseline_times = opt.gen_sample_times_from_periods(
    periods=np.array([0.25]), time_window=(0.0, 1.0)
)[0]
array = sens.SensorsPoint(
    sens.SensorData(positions=sites[[1, 4, 5]], sample_times=baseline_times), field
)

# %%
# 3. Define the design space and objectives
# -----------------------------------------

peak_times = opt.gen_sample_time_combinations(
    candidate_times=times[16:22], num_samples=1
)
schedules = tuple(np.r_[0.0, 0.35, time, 0.7, 1.0] for time in peak_times)
design = opt.DesignSpace(
    sample_times={"temperature": (baseline_times, *schedules)},
)
reconstruction = opt.ObjFieldRecon(
    target_positions=coords,
    target_times=times,
    reference_field="temperature",
    sensor_keys=("temperature",),
    component_index=0,
)
engine = opt.SensorOptEngine(
    sensor_arrays={"temperature": array},
    design_space=design,
    objectives=(reconstruction,),
    optimiser=opt.OptFixedLayout(),
    seed=123,
    progress=False,
)

# %%
# 4. Run the optimisation
# -----------------------

baseline = replace(engine, design_space=opt.DesignSpace()).optimise()
scheduled = engine.optimise()

# %%
# 5. Inspect and visualise the results
# ------------------------------------

output_dir = Path("pyvale-output") / "sensopt_ex04"
output_dir.mkdir(parents=True, exist_ok=True)
fig_nums = count(1)
print(f"Regular schedule RMSE {baseline.objective_values.item():.3f}")
print(f"Optimised schedule RMSE {scheduled.objective_values.item():.3f}")
figure, _ = opt.plot_opt_sample_schedules(
    times,
    temperature.max(axis=0),
    {
        "Regular": baseline_times,
        "Optimised": scheduled.sensor_data["temperature"].sample_times,
    },
    trace_label="Peak temperature (°C)",
)
figure.savefig(output_dir / f"sensopt_ex04_fig{next(fig_nums):02d}_schedules.png")

plotter = opt.plot_opt_layout(
    scheduled.sensor_data,
    sim_data=plate,
    spatial_dims=geom.EDim.TWOD,
    vis_opts=sens.VisOptsSimSensors(
        interactive=False, show_edges=False, sens_label_font_size=12
    ),
)
plotter.screenshot(output_dir / f"sensopt_ex04_fig{next(fig_nums):02d}_layout.png")
plotter.close()
