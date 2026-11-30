# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Place temperature sensors on a plate
====================================
"""

from itertools import count
from pathlib import Path

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.verif.analyticsimdatafactory import scalar_linear_2d

# %%
# 1. Load and prepare physics data
# --------------------------------

plate, _ = scalar_linear_2d()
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

sensor_count = 3
array = sens.SensorsPoint(
    sens.SensorData(positions=sites[:sensor_count]),
    field,
    sens.DescriptorFactory.temperature(),
)

# %%
# 3. Define the design space and objective
# ----------------------------------------

objective = opt.ObjFieldRecon(
    target_positions=plate.coords,
    reference_field="temperature",
    sensor_keys=("temperature",),
    component_index=0,
)
design = opt.DesignSpace(positions={"temperature": sites})
engine = opt.SensorOptEngine(
    sensor_arrays={"temperature": array},
    design_space=design,
    objectives=(objective,),
    optimiser=opt.OptGreedyForward(num_sensors=sensor_count),
    history_stride=1,
    progress=False,
)

# %%
# 4. Optimise the layout
# ----------------------

result = engine.optimise()

# %%
# 5. Inspect and visualise the result
# -----------------------------------

output_dir = Path("pyvale-output") / "sensopt_ex01"
output_dir.mkdir(parents=True, exist_ok=True)
fig_nums = count(1)
print(
    f"Selected {sensor_count} sensors, temperature RMSE {result.objective_values.item():.3f}"
)

plotter = opt.plot_opt_layout(
    result.sensor_data,
    sim_data=plate,
    spatial_dims=geom.EDim.TWOD,
    design_space=design,
    vis_opts=sens.VisOptsSimSensors(
        interactive=False, show_edges=False, sens_label_font_size=12
    ),
)
plotter.screenshot(output_dir / f"sensopt_ex01_fig{next(fig_nums):02d}_layout.png")
plotter.close()

figure, _ = opt.plot_opt_history(result)
figure.savefig(output_dir / f"sensopt_ex01_fig{next(fig_nums):02d}_search.png")
