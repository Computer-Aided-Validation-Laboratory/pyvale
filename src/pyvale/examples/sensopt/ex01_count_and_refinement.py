# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Choose the sensor count and refine the layout
=============================================
"""

from dataclasses import replace
from pathlib import Path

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

installed_sites = sites[[0, 3, 8, 11]]
array = sens.SensorsPoint(sens.SensorData(positions=installed_sites), field)

# %%
# 3. Define the design space and objectives
# -----------------------------------------

objective = opt.ObjFieldRecon(
    target_positions=plate.coords,
    reference_field="temperature",
    sensor_keys=("temperature",),
    component_index=0,
)
start_search = opt.OptStartRandom(counts={"temperature": 1}, num_layouts=3)
searches: dict[str, opt.IDiscreteOptimiser] = {
    "Reach target": opt.OptGreedyForward(target_objective=1.5, max_sensors=4),
    "Remove sensors": opt.OptGreedyBackward(num_sensors=3),
    "Exhaustive": opt.OptExhaustive(num_sensors=3),
    "Multistart": opt.OptMultiStart(
        optimiser=opt.OptGreedyForward(num_sensors=3, num_candidate_sites=6),
        starts=start_search,
    ),
}
engine = opt.SensorOptEngine(
    sensor_arrays={"temperature": array},
    design_space=opt.DesignSpace(positions={"temperature": sites}),
    objectives=(objective,),
    optimiser=opt.OptFixedLayout(),
    seed=123,
    history_stride=1,
    progress=False,
)

# %%
# 4. Run the optimisation
# -----------------------

results = {
    name: replace(engine, optimiser=search).optimise()
    for name, search in searches.items()
}
exchange_array = sens.copy_sensor_array(
    array, sensor_data=results["Remove sensors"].sensor_data["temperature"]
)
results["Exchange"] = replace(
    engine,
    sensor_arrays={"temperature": exchange_array},
    optimiser=opt.OptExchange(max_iterations=10),
).optimise()
interior = plate.coords[
    (plate.coords[:, 0] >= sites[:, 0].min())
    & (plate.coords[:, 0] <= sites[:, 0].max())
    & (plate.coords[:, 1] >= sites[:, 1].min())
    & (plate.coords[:, 1] <= sites[:, 1].max())
]
for reconstructor in (opt.FieldReconNearest(), opt.FieldReconLinear()):
    comparison = replace(
        engine,
        objectives=(
            replace(objective, target_positions=interior, reconstructor=reconstructor),
        ),
    ).optimise()
    print(
        f"{type(reconstructor).__name__} interior RMSE {comparison.objective_values[0]:.3f}"
    )
outside = opt.FieldReconLinear().reconstruct(
    sensor_positions=installed_sites,
    sensor_values=array.get_truth()[:, 0, -1],
    target_positions=plate.coords,
)
print(f"Targets outside the linear hull {np.count_nonzero(np.isnan(outside))}")

# %%
# 5. Inspect and visualise the results
# ------------------------------------

output_dir = Path("pyvale-output") / "sensopt_ex01"
output_dir.mkdir(parents=True, exist_ok=True)
for name, result in results.items():
    positions = result.sensor_data["temperature"].positions
    assert positions is not None
    print(
        f"{name}: {len(positions)} sensors, RMSE {result.objective_values[0]:.3f}, "
        f"{result.stop_condition.name}"
    )
exhaustive, multistart = results["Exhaustive"], results["Multistart"]
assert exhaustive.success and multistart.success and multistart.history is not None
assert exhaustive.objective_values[0] <= multistart.objective_values[0] + 1e-12
figure, _ = opt.plot_opt_history(multistart)
figure.savefig(output_dir / "multistart.png")
