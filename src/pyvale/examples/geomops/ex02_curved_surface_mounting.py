# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Optimise the local mounting angles of strain gauges on a curved skin."""

from pathlib import Path

import numpy as np

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.dataio import EMeshType, SimData

# %%
# Create a quadratic tetrahedron. Move an edge midpoint to curve its skin.

corners = np.vstack((np.zeros(3), np.eye(3)))
edges = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])
midpoints = np.mean(corners[edges], axis=1)
midpoints[1, 2] = 0.12
volume = SimData(
    coords=np.vstack((corners, midpoints)),
    connect={"tet": np.arange(10)[None]},
    mesh_type=EMeshType.VOL,
)
volume_selection = geom.MeshSelect(
    source=volume, operations=(geom.SelectElemIndices(),)
)
volume_points = volume_selection.gen_coord_array(elem_centres=True, subdivisions=3)
surface = geom.extract_surf_mesh(volume)
skin_selection = geom.MeshSelect(
    source=surface,
    operations=(geom.SelectElemNormal(direction=(0.0, 0.0, 1.0), angle_tol=75.0),),
)
generation = geom.CoordGenOpts(elem_centres=True, subdivisions=3)

# %%
# Inspect both selections and save the curved mounting recipe.

output_dir = Path.cwd() / "pyvale-output" / "geomops_ex02"
geom.save_selection_recipe(
    output_dir / "skin.json",
    skin_selection,
    length_unit="mm",
    generation=generation,
    include_rotations=True,
)
recipe = geom.load_selection_recipe(output_dir / "skin.json")
sites = recipe.coords
frames = recipe.rotations or ()
for name, (selection, points) in {
    "volume": (volume_selection, volume_points),
    "surface": (skin_selection, sites),
}.items():
    plotter = geom.plot_mesh_selection(selection, coords=points, off_screen=True)
    plotter.screenshot(output_dir / f"{name}.png")
    plotter.close()

# %%
# Score the normal strain reported along each gauge's local x-axis.


def evaluate_strain(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    components = np.array([1.0, -1.0, 3.0, 0.5, 0.25, 0.2]) * 1e-3
    scale = 1.0 + points[:, 0, None, None] + times[None, None, :]
    return scale * components[None, :, None]


sampler = sens.FieldSampleAnalytic(
    evaluate=evaluate_strain,
    default_times=np.array([0.0, 1.0]),
    num_components=6,
)
strain = sens.FieldTensor(
    sampler, ("xx", "yy", "zz"), ("xy", "xz", "yz"), geom.EDim.THREED
)
array = sens.SensorsPoint(
    sens.SensorData(positions=sites[:2]), strain, channels=("xx",)
)
design = opt.DesignSpace(
    positions={"strain": sites},
    site_frames={"strain": frames},
    angles={
        "strain": opt.gen_sensor_angles(
            axis="z",
            angle_range=(0.0, 180.0),
            step=30.0,
            degrees=True,
            include_endpoint=False,
        )
    },
)
result = opt.SensorOptEngine(
    sensor_arrays={"strain": array},
    design_space=design,
    objectives=(
        opt.ObjSignal(
            sensor_keys=("strain",),
            reductions=opt.ESignalReduce.RMS,
        ),
    ),
    optimiser=opt.OptGreedyForward(num_sensors=2),
).optimise()
print(result.sensor_data["strain"].positions)
