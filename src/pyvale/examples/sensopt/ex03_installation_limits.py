# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Design under installation and channel limits
============================================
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
# 2. Build virtual sensors
# ------------------------

channel_counts = {"precision": 2, "economy": 1}
arrays: dict[str, sens.SensorsPoint] = {}
for key, bias in (("precision", 0.0), ("economy", -4.0)):
    array = sens.SensorsPoint(
        sens.SensorData(positions=sites[[0, 3]]),
        field,
        sens.DescriptorFactory.temperature(),
    )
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
    objectives=(reconstruction,),
    optimiser=opt.OptExhaustive(num_sensors=3),
    seed=123,
    progress=False,
)

# %%
# 4. Run the optimisation
# -----------------------

spatial_layout = engine.optimise()
channel_design = replace(
    design, input_constraints=(*design.input_constraints, channel_limit)
)
channel_layout = replace(engine, design_space=channel_design).optimise()

# %%
# 5. Compare layouts and channel usage
# ------------------------------------

output_dir = Path("pyvale-output") / "sensopt_ex03"
output_dir.mkdir(parents=True, exist_ok=True)
fig_nums = count(1)
vis_opts = sens.VisOptsSimSensors(
    interactive=False, show_edges=False, sens_label_font_size=12
)
for label, result, layout_design in (
    ("Spatial limits", spatial_layout, design),
    ("Channel budget", channel_layout, channel_design),
):
    sensor_counts = {
        key: len(sensor_data.positions)
        for key, sensor_data in result.sensor_data.items()
    }
    used_channels = sum(
        channel_counts[key] * count for key, count in sensor_counts.items()
    )
    print(
        f"{label}: {used_channels} channels, temperature RMSE "
        f"{result.objective_values.item():.3f}"
    )
    for key, sensor_count in sensor_counts.items():
        print(f"  {key}: {sensor_count}")
    plotter = opt.plot_opt_layout(
        result.sensor_data,
        sim_data=plate,
        spatial_dims=geom.EDim.TWOD,
        design_space=layout_design,
        vis_opts=vis_opts,
    )
    plotter.screenshot(
        output_dir
        / f"sensopt_ex03_fig{next(fig_nums):02d}_{label.lower().replace(' ', '_')}.png"
    )
    plotter.close()
