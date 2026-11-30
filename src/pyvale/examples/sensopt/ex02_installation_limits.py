# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Design under installation and channel limits
============================================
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

unit_costs = {"precision": 3.0, "economy": 1.0}
channel_counts = {"precision": 2, "economy": 1}
arrays: dict[str, sens.SensorsPoint] = {}
for key, bias in (("precision", 0.0), ("economy", 4.0)):
    array = sens.SensorsPoint(sens.SensorData(positions=sites[[0, 3]]), field)
    array.set_error_chain([sens.ErrSysOffset(offset=bias)])
    arrays[key] = array

# %%
# 3. Define the design space and objectives
# -----------------------------------------

allowed = opt.SensSiteAll(
    selectors=(
        opt.SensSiteBounds(x=(1.0, 9.0)),
        opt.SensSiteNot(selector=opt.SensSiteBounds(x=(3.5, 6.5), y=(2.5, 5.0))),
    ),
)
channel_limit = opt.ConstrainChannCount(
    channels_per_sensor=channel_counts, max_channels=4
)
design = opt.DesignSpace(
    positions=dict.fromkeys(arrays, sites),
    input_constraints=(
        opt.ConstrainSensSites(default=allowed),
        opt.ConstrainSensSep(min_distance=1.5),
        opt.ConstrainSensCost(unit_costs=unit_costs, budget=9.0),
        channel_limit,
    ),
)
reconstruction = opt.ObjFieldRecon(
    target_positions=plate.coords,
    reference_field="temperature",
    sensor_keys=tuple(arrays),
    component_index=0,
)
engine = opt.SensorOptEngine(
    sensor_arrays=arrays,
    design_space=design,
    objectives=(
        opt.ObjTerm(
            objective=reconstruction,
            label="Temperature RMSE",
            normalisation=opt.ObjNormAffine(gain=1.0 / 3.0),
        ),
        opt.ObjTerm(
            objective=opt.ObjSensorCost(unit_costs=unit_costs),
            label="Hardware cost",
            normalisation=opt.ObjNormAffine(gain=1.0 / 9.0),
            weight=0.1,
        ),
    ),
    optimiser=opt.OptExhaustive(num_sensors=3),
    history_stride=1,
    seed=123,
    progress=False,
)

# %%
# 4. Run the optimisation
# -----------------------

rejected = {
    "precision": sens.SensorData(positions=sites[[0, 3, 8]]),
}
print(
    f"Three precision sensors exceed the channel budget by {channel_limit.eval(rejected).item():g}"
)
result = engine.optimise()
assert result.success and channel_limit.eval(result.sensor_data).item() <= 0

# %%
# 5. Inspect and visualise the results
# ------------------------------------

output_dir = Path("pyvale-output") / "sensopt_ex02"
output_dir.mkdir(parents=True, exist_ok=True)
figure, axis = plt.subplots()
axis.scatter(*sites[:, :2].T, label="Candidate sites")
for key, layout in result.sensor_data.items():
    assert layout.positions is not None
    axis.scatter(*layout.positions[:, :2].T, marker="x", label=key)
    print(f"{key}: {len(layout.positions)} installed")
axis.set(xlabel="x", ylabel="y", aspect="equal")
axis.legend()
figure.savefig(output_dir / "layout.png")
for scale in (opt.EOptTermScale.RAW, opt.EOptTermScale.WEIGHTED):
    terms_figure, _ = opt.plot_opt_objective_terms(result, scale=scale)
    terms_figure.savefig(output_dir / f"terms_{scale.name.lower()}.png")
