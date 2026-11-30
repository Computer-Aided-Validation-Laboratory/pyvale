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
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.examples.sensopt.thermal_pulse import build_thermal_pulse

# %%
# 1. Load and prepare physics data
# --------------------------------

plate = build_thermal_pulse()
assert plate.coords is not None and plate.time is not None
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
    candidate_times=plate.time[16:22], num_samples=1
)
schedules = tuple(np.r_[0.0, 0.35, time, 0.7, 1.0] for time in peak_times)
design = opt.DesignSpace(
    positions={"temperature": sites},
    sample_times={"temperature": (baseline_times, *schedules)},
)
reconstruction = opt.ObjFieldRecon(
    target_positions=plate.coords,
    target_times=plate.time,
    reference_field="temperature",
    sensor_keys=("temperature",),
    component_index=0,
)
peak = opt.ObjSignal(sensor_keys=("temperature",), reductions=opt.ESignalReduce.MAX)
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
peak_schedule = replace(engine, objectives=(peak,)).optimise()
joint = replace(engine, optimiser=opt.OptGreedyForward(num_sensors=3)).optimise()
assert all(result.success for result in (baseline, scheduled, peak_schedule, joint))
assert scheduled.objective_values[0] <= baseline.objective_values[0] + 1e-12

# %%
# 5. Inspect and visualise the results
# ------------------------------------

output_dir = Path("pyvale-output") / "sensopt_ex03"
output_dir.mkdir(parents=True, exist_ok=True)
assert plate.node_vars is not None
peak_history = plate.node_vars["temperature"].max(axis=0)
figure, (axis, layout_axis) = plt.subplots(1, 2, figsize=(10, 4))
axis.plot(plate.time, peak_history, color="black", label="Field peak")
for name, result, marker in (
    ("Baseline", baseline, "o"),
    ("Peak", peak_schedule, "s"),
    ("Reconstruction schedule", scheduled, "x"),
    ("Joint layout and schedule", joint, "+"),
):
    times = result.sensor_data["temperature"].sample_times
    assert times is not None and times.size == baseline_times.size
    axis.plot(times, np.interp(times, plate.time, peak_history), marker, label=name)
    print(f"{name}: {times}, objective {result.objective_values[0]:.3f}")
axis.set(xlabel="Time (s)", ylabel="Peak temperature")
axis.legend()
joint_sites = joint.sensor_data["temperature"].positions
assert joint_sites is not None
layout_axis.scatter(*sites[:, :2].T, label="Candidates")
layout_axis.scatter(*sites[[1, 4, 5], :2].T, marker="s", label="Fixed")
layout_axis.scatter(*joint_sites[:, :2].T, marker="x", label="Joint")
layout_axis.set(xlabel="x", ylabel="y", aspect="equal")
layout_axis.legend()
figure.tight_layout()
figure.savefig(output_dir / "schedules.png")
