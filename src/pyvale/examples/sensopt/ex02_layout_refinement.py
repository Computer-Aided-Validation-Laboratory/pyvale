# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Refine an installed temperature sensor layout
=============================================
"""

from dataclasses import replace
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
# 2. Build the installed sensor array
# ----------------------------------

installed = sites[[0, 3, 8]]
array = sens.SensorsPoint(
    sens.SensorData(positions=installed),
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
    optimiser=opt.OptFixedLayout(),
    progress=False,
)

# %%
# 4. Score, refine and benchmark the layout
# -----------------------------------------

baseline = engine.optimise()
refined = replace(engine, optimiser=opt.OptExchange(max_iterations=10)).optimise()
benchmark = replace(
    engine, optimiser=opt.OptExhaustive(num_sensors=len(installed))
).optimise()

# %%
# 5. Compare the layouts
# ----------------------

output_dir = Path("pyvale-output") / "sensopt_ex02"
output_dir.mkdir(parents=True, exist_ok=True)
fig_nums = count(1)
vis_opts = sens.VisOptsSimSensors(
    interactive=False, show_edges=False, sens_label_font_size=12
)
for label, result in (
    ("Installed", baseline),
    ("Refined", refined),
    ("Exhaustive", benchmark),
):
    print(f"{label} temperature RMSE {result.objective_values.item():.3f}")
    plotter = opt.plot_opt_layout(
        result.sensor_data,
        sim_data=plate,
        spatial_dims=geom.EDim.TWOD,
        design_space=design,
        vis_opts=vis_opts,
    )
    plotter.screenshot(
        output_dir / f"sensopt_ex02_fig{next(fig_nums):02d}_{label.lower()}.png"
    )
    plotter.close()
