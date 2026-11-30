# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Place and orient strain gauges
==============================
"""

from dataclasses import replace
from itertools import count
from pathlib import Path

import numpy as np

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.dataio import EMeshType, SimData

# %%
# 1. Load and prepare physics data
# --------------------------------

corners = np.vstack((np.zeros(3), np.eye(3)))
edges = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])
midpoints = corners[edges].mean(axis=1)
midpoints[1, 2] = 0.12
skin = geom.extract_surf_mesh(
    SimData(
        coords=np.vstack((corners, midpoints)),
        connect={"tet": np.arange(10)[None]},
        mesh_type=EMeshType.VOL,
    )
)
mounts = geom.MeshSelect(
    source=skin,
    operations=(geom.SelectElemNormal(direction=(0.0, 0.0, 1.0), angle_tol=75.0),),
)
sites, frames = mounts.gen_coord_frames(elem_centres=True, subdivisions=3)

# %%
# 2. Build virtual sensors
# ------------------------


def evaluate_strain(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    components = 1e-3 * np.array([1.0, -1.0, 3.0, 0.5, 0.25, 0.2])
    return (1.0 + points[:, :1, None] + times) * components[None, :, None]


sampler = sens.FieldSampleAnalytic(
    evaluate=evaluate_strain, default_times=np.array([0.0, 1.0]), num_components=6
)
field = sens.FieldTensor(
    sampler, ("xx", "yy", "zz"), ("xy", "xz", "yz"), geom.EDim.THREED
)
array = sens.SensorsPoint(sens.SensorData(positions=sites[:2]), field, channels=("xx",))

# %%
# 3. Define the design space and objectives
# -----------------------------------------

angles = opt.gen_sensor_angles(
    axis="z",
    angle_range=(0.0, 180.0),
    step=30.0,
    degrees=True,
    include_endpoint=False,
)
fixed_design = opt.DesignSpace(
    site_frames={"strain": frames[:2]}, angles={"strain": angles}
)
joint_design = opt.DesignSpace(
    positions={"strain": sites},
    site_frames={"strain": frames},
    angles={"strain": angles},
)
engine = opt.SensorOptEngine(
    sensor_arrays={"strain": array},
    design_space=fixed_design,
    objectives=(
        opt.ObjSignal(sensor_keys=("strain",), reductions=opt.ESignalReduce.RMS),
    ),
    optimiser=opt.OptFixedLayout(),
    seed=123,
    progress=False,
)

# %%
# 4. Run the optimisation
# -----------------------

fixed = engine.optimise()
joint = replace(
    engine, design_space=joint_design, optimiser=opt.OptExhaustive(num_sensors=2)
).optimise()

# %%
# 5. Inspect and visualise the results
# ------------------------------------

output_dir = Path("pyvale-output") / "sensopt_ex05"
output_dir.mkdir(parents=True, exist_ok=True)
fig_nums = count(1)
for label, result, image in (
    ("Fixed sites", fixed, "fixed_gauge_axes"),
    ("Joint placement", joint, "gauge_axes"),
):
    plotter = opt.plot_opt_layout(
        result.sensor_data,
        sim_data=skin,
        spatial_dims=geom.EDim.THREED,
        mesh_selection=mounts,
        design_space=joint_design,
        gauge_axis_length=0.13,
        vis_opts=sens.VisOptsSimSensors(
            interactive=False, camera_position="iso", sens_label_font_size=12
        ),
    )
    plotter.screenshot(output_dir / f"sensopt_ex05_fig{next(fig_nums):02d}_{image}.png")
    plotter.close()
    print(f"{label} strain RMS {-result.objective_values[0]:.5g}")
