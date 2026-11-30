# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Design a temperature sensor layout
==================================
"""

from pathlib import Path

import matplotlib.pyplot as plt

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

array = sens.SensorsPoint(
    sens.SensorData(positions=sites[[0, 1, 2]]),
    field,
    sens.DescriptorFactory.temperature(),
)
array.set_error_chain([sens.ErrRandGen(sens.GenNormal(std=0.2))])

# %%
# 3. Define the design space and objectives
# -----------------------------------------

design = opt.DesignSpace(
    positions={"temperature": sites},
    input_constraints=(opt.ConstrainSensSep(min_distance=1.0),),
)
objective = opt.ObjFieldRecon(
    target_positions=plate.coords,
    reference_field="temperature",
    sensor_keys=("temperature",),
    component_index=0,
)
engine = opt.SensorOptEngine(
    sensor_arrays={"temperature": array},
    design_space=design,
    objectives=(objective,),
    optimiser=opt.OptFixedLayout(),
    seed=123,
    history_stride=1,
    progress=False,
)

# %%
# 4. Run the optimisation
# -----------------------

baseline = engine.optimise()
engine.optimiser = opt.OptGreedyForward(num_sensors=3)
result = engine.optimise()

# %%
# 5. Inspect and visualise the results
# ------------------------------------

selected = result.sensor_data["temperature"].positions
assert baseline.success and result.success and selected is not None
assert result.history is not None
print(f"Baseline RMSE {baseline.objective_values[0]:.3f}")
print(f"Selected RMSE {result.objective_values[0]:.3f} ({result.stop_condition.name})")

output_dir = Path("pyvale-output") / "sensopt_ex00"
output_dir.mkdir(parents=True, exist_ok=True)
figure, axis = plt.subplots()
axis.scatter(*sites[:, :2].T, label="Candidates")
axis.scatter(*sites[[0, 1, 2], :2].T, marker="s", label="Installed")
axis.scatter(*selected[:, :2].T, marker="x", label="Selected")
axis.set(xlabel="x", ylabel="y", aspect="equal")
axis.legend()
figure.savefig(output_dir / "layout.png")
history_figure, _ = opt.plot_opt_history(result)
history_figure.savefig(output_dir / "search.png")
