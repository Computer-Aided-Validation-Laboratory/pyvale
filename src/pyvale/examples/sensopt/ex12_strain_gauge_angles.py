# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Compare shared and independent strain gauge angles on a plate with a hole."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyvista as pv
from scipy.spatial.transform import Rotation

import pyvale.data as dataset
import pyvale.dataio as io
import pyvale.geomops as geom
import pyvale.mooseherder as mh
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens

# %%
# Average the local x-axis normal strain over each rectangular gauge footprint.

output_path: Path = Path.cwd() / "pyvale-output" / "sensopt_ex12_strain_gauge_angles"
output_path.mkdir(parents=True, exist_ok=True)

data_path: Path = dataset.mechanical_2d_path()
sim_data: io.SimData = mh.ExodusLoader(data_path).load_all_sim_data()
strain_field: sens.FieldTensor = sens.FieldTensor(
    sim_data,
    norm_comp_keys=("strain_xx", "strain_yy"),
    dev_comp_keys=("strain_xy",),
    spatial_dims=geom.EDim.TWOD,
)
gauge_positions: npt.NDArray[np.float64] = np.array(
    [[40.0, 65.0, 0.0], [60.0, 65.0, 0.0]]
)
strain_channel: str = "strain_xx"
gauge_dims: npt.NDArray[np.float64] = np.array([4.0, 2.0, 0.0])  # mm
strain: sens.SensorsPoint = sens.SensorsPoint(
    sens.SensorData(
        positions=gauge_positions,
        spatial_averager=sens.EIntSpatialType.QUAD4PT,
        spatial_dims=gauge_dims,
    ),
    strain_field,
    channels=(strain_channel,),
)

# %%
# Compare a shared mounting angle, independent angles at the same positions,
# and independent angles with a choice of sites around the hole.

candidate_angles: tuple[Rotation, ...] = opt.gen_sensor_angles(
    axis="z",
    angle_range=(-90.0, 90.0),
    step=30.0,
    degrees=True,
    include_endpoint=False,
)
fixed_design: opt.DesignSpace = opt.DesignSpace(
    angles={"strain": Rotation.from_euler("z", 0.0, degrees=True)}
)
angle_design: opt.DesignSpace = replace(
    fixed_design, angles={"strain": candidate_angles}
)
candidate_sites: npt.NDArray[np.float64] = geom.filter_points_in_mesh(
    np.vstack((gauge_positions, [[35, 75, 0], [50, 60, 0], [50, 90, 0]])),
    sim_data,
)
joint_design: opt.DesignSpace = replace(
    angle_design,
    positions={"strain": candidate_sites},
    position_axes={"strain": opt.EDesignAxis.DISC},
)
objective: opt.ObjSignalRMS = opt.ObjSignalRMS(sensor_keys=("strain",))
engine: opt.SensorOptEngine = opt.SensorOptEngine(
    progress=globals().get("SENSOROPT_PROGRESS", True),
    sensor_arrays={"strain": strain},
    design_space=fixed_design,
    objectives=(objective,),
    optimiser=opt.OptFixedLayout(),
)
results: dict[str, opt.OptResult] = {"shared": engine.optimise()}
engine.design_space = angle_design
results["independent"] = engine.optimise()
engine.design_space = joint_design
engine.optimiser = opt.OptExhaustive(num_sensors=2)
results["joint"] = engine.optimise()

# %%
# Report the selected angles and draw the footprint and sensing axis.

local_corners: npt.NDArray[np.float64] = 0.5 * gauge_dims * np.array(
    [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]
)

for name, result in results.items():
    selected_data: sens.SensorData = result.sensor_data["strain"]
    selected: sens.SensorsPoint = sens.SensorsPoint(
        selected_data, strain_field, channels=(strain_channel,)
    )
    positions: npt.NDArray[np.float64] = np.asarray(selected_data.positions)
    # The shared-angle result stores one rotation for both gauges.
    rotations: tuple[Rotation, ...] = selected_data.angles or (Rotation.identity(),)
    if len(rotations) == 1:
        rotations *= len(positions)
    peak_strains: npt.NDArray[np.float64] = np.max(
        np.abs(selected.get_truth()[:, 0, :]), axis=1
    )
    print(f"{name}: RMS = {-result.objective_values[0] * 1e6:.1f} microstrain")
    plotter: pv.Plotter = sens.plot_point_sensors_on_sim(
        selected,
        strain_channel,
        vis_opts=sens.VisOptsSimSensors(interactive=False, show_edges=False),
    )
    for position, rotation, peak in zip(
        positions, rotations, peak_strains, strict=True
    ):
        print(
            f"  {position}: {rotation.as_euler('xyz', degrees=True)[2]:.0f} deg, "
            f"peak |strain| = {peak * 1e6:.1f} microstrain"
        )
        centre = position + np.array([0.0, 0.0, 0.2])
        corners = centre + rotation.apply(local_corners)
        plotter.add_mesh(
            pv.lines_from_points(corners, close=True), color="black", line_width=2
        )
        half_axis = rotation.apply([gauge_dims[0] / 2.0, 0.0, 0.0])
        plotter.add_mesh(
            pv.Line(centre - half_axis, centre + half_axis),
            color="black",
            line_width=5,
        )
    plotter.screenshot(output_path / f"{name}.png")
    plotter.close()
