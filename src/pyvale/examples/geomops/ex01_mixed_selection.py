# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Generate and replay candidates from a 2D mesh, a point cloud and a grid."""

from pathlib import Path

import numpy as np

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.dataio import SimData

# %%
# Select one element and a separate node on the two-element plate.

points = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [2.0, 1.0, 0.0],
    ]
)
mesh = SimData(coords=points, connect={"plate": np.array([[0, 1, 4, 3], [1, 2, 5, 4]])})
selection = geom.MeshSelect(
    source=mesh,
    operations=(
        geom.SelectNodeIndices(indices=(0,)),
        geom.SelectElemBounds(x=(0.0, 1.0)),
    ),
)
recipe = geom.CoordSelect(
    sources={
        "plate": geom.MeshSource(selection, geom.CoordGenOpts(elem_centres=True)),
        "survey": np.array([[1.0, 0.75, 0.0], [1.8, 0.4, 0.0]]),
        "grid": geom.CoordGrid(counts=(2, 1, 1), x=(0, 2), y=(0, 1), z=(0, 0)),
    },
    operations=(
        geom.SelectCoords(source="plate"),
        geom.SelectCoords(source="survey"),
        geom.SelectCoords(source="grid"),
        geom.SelectCoordBounds(x=(1.75, 2.0), operation=geom.ESelectOp.EXCLUDE),
    ),
)

# %%
# Save and replay the recipe, then inspect the candidates on the mesh.

output_dir = Path.cwd() / "pyvale-output" / "geomops_ex01"
path = output_dir / "selection.json"
geom.save_selection_recipe(path, recipe, length_unit="mm")
reloaded = geom.load_selection_recipe(path)
sites, _ = reloaded.replay()
plotter = geom.plot_mesh_selection(selection, coords=sites, off_screen=True)
plotter.view_xy()
plotter.screenshot(output_dir / "selection.png")
plotter.close()

# %%
# Use the replayed candidates in a discrete placement problem.


def evaluate_temperature(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    return points[:, 0, None, None] + times[None, None, :]


sampler = sens.FieldSampleAnalytic(
    evaluate=evaluate_temperature,
    default_times=np.array([0.0, 1.0]),
    num_components=1,
)
field = sens.FieldScalar(sampler, "temperature", geom.EDim.TWOD)
array = sens.SensorsPoint(sens.SensorData(positions=sites[:2]), field)
engine = opt.SensorOptEngine(
    sensor_arrays={"temperature": array},
    design_space=opt.DesignSpace(
        positions={"temperature": sites},
    ),
    objectives=(
        opt.ObjSignal(
            sensor_keys=("temperature",),
            reductions=opt.ESignalReduce.RMS,
        ),
    ),
    optimiser=opt.OptExhaustive(num_sensors=2),
)
result = engine.optimise()
print(result.sensor_data["temperature"].positions)
