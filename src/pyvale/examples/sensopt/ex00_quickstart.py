# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Optimise a thermo-mechanical sensor layout
=========================================

Compare installed and optimised thermocouple and axial strain gauge layouts on
a 3D monoblock. Use virtual measurements to reconstruct temperature and strain
throughout the mesh.
"""

from dataclasses import replace
from itertools import count
from pathlib import Path

import numpy as np

import pyvale.data as dataset
import pyvale.geomops as geom
import pyvale.mooseherder as mh
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens

# %%
# 1. Load physics data and identify mounting faces
# ------------------------------------------------

data_path = dataset.thermomechanical_3d_experiment_paths()[0]
case = geom.scale_length_units(
    scale=1000.0,
    sim_data=mh.ExodusLoader(data_path).load_all_sim_data(),
    disp_keys=("disp_x", "disp_y", "disp_z"),
)
coords = np.asarray(case.coords)
mesh = geom.simdata_to_pyvista_vis(case, geom.EDim.THREED)

# The mesh uses Z as the vertical axis. Select complete elements on the X/Y
# exterior planes, excluding the curved pipe wall and the two horizontal faces.
surface = geom.extract_surf_mesh(case)
bounds = np.stack((coords.min(axis=0), coords.max(axis=0)), axis=1)
tolerance = 1e-8 * np.ptp(bounds, axis=1).max()
face_operations: list[geom.SelectElemBounds] = []
temperature_sites: list[np.ndarray] = []
strain_sites: list[np.ndarray] = []
for axis in (0, 1):
    for coordinate in bounds[axis]:
        interval = (coordinate - tolerance, coordinate + tolerance)
        face_rule = geom.SelectElemBounds(
            x=interval if axis == 0 else None,
            y=interval if axis == 1 else None,
            mode=geom.EElemBounds.ALL_NODES,
        )
        face_operations.append(face_rule)
        face = geom.MeshSelect(source=surface, operations=(face_rule,))
        centres = face.gen_coord_array(elem_centres=True)
        reference = bounds.mean(axis=1)
        reference[axis] = coordinate
        # Choose a thermocouple candidate near the centre of each face.
        temperature_sites.append(
            centres[np.argmin(np.linalg.norm(centres - reference, axis=1))]
        )
        if axis == 0:
            # A gauge measuring Y strain must lie along Y on the mounting face.
            for fraction in (0.25, 0.75):
                reference[1] = bounds[1, 0] + fraction * np.ptp(bounds[1])
                strain_sites.append(
                    centres[np.argmin(np.linalg.norm(centres - reference, axis=1))]
                )
mounting = geom.MeshSelect(source=surface, operations=tuple(face_operations))
sites = {
    "temperature": np.asarray(temperature_sites),
    "strain": np.asarray(strain_sites),
}
sample_indices = np.arange(2, 19, 3)
sample_times = np.asarray(case.time)[sample_indices]

# %%
# 2. Build virtual sensors with measurement noise
# -----------------------------------------------

installed = {
    "temperature": sites["temperature"][:2],
    "strain": sites["strain"][[0, 2]],
}
temperature_field = sens.FieldScalar(case, "temperature", geom.EDim.THREED)
strain_field = sens.FieldTensor(
    case,
    ("strain_xx", "strain_yy", "strain_zz"),
    ("strain_xy", "strain_xz", "strain_yz"),
    geom.EDim.THREED,
)
arrays = {
    "temperature": sens.SensorsPoint(
        sens.SensorData(positions=installed["temperature"], sample_times=sample_times),
        temperature_field,
        sens.DescriptorFactory.temperature(),
    ),
    "strain": sens.SensorsPoint(
        sens.SensorData(positions=installed["strain"], sample_times=sample_times),
        strain_field,
        sens.DescriptorFactory.strain(geom.EDim.THREED),
        channels=("strain_yy",),
    ),
}
noise_levels = {"temperature": 0.75, "strain": 10e-6}
for key, array in arrays.items():
    array.set_error_chain([sens.ErrRandGen(sens.GenNormal(std=noise_levels[key]))])

# %%
# 3. Define installation limits and reconstruction objectives
# -----------------------------------------------------------

design = opt.DesignSpace(
    positions=sites,
    input_constraints=(opt.ConstrainSensSep(min_distance=2.5),),
)
reconstructor = opt.FieldReconNearest()
# Scale RMSE by engineering tolerances to combine temperature and strain.
objectives = tuple(
    opt.ObjTerm(
        label=component,
        objective=opt.ObjFieldRecon(
            target_positions=coords,
            target_times=sample_times,
            reference_field=component,
            sensor_keys=(key,),
            component_index=0,
            reconstructor=reconstructor,
        ),
        normalisation=opt.ObjNormAffine(gain=1.0 / error_scale),
        eval_strat=opt.EvalStrat(
            reductions=(opt.EvalMean(axis=opt.EEvalAxis.VIRTUAL_EXP),)
        ),
    )
    for key, component, error_scale in (
        ("temperature", "temperature", 40.0),
        ("strain", "strain_yy", 250e-6),
    )
)
engine = opt.SensorOptEngine(
    sensor_arrays=arrays,
    design_space=design,
    objectives=objectives,
    optimiser=opt.OptFixedLayout(),
    seed=123,
    num_virtual_exps=3,
    history_stride=1,
    progress=False,
)

# %%
# 4. Optimise locations while keeping the installed sensor counts
# --------------------------------------------------------------

baseline = engine.optimise()
result = replace(engine, optimiser=opt.OptExchange(max_iterations=10)).optimise()
print(f"Installed normalised loss {baseline.objective_values.item():.3f}")
print(f"Optimised normalised loss {result.objective_values.item():.3f}")

# %%
# 5. Show the mounting region and sensor layouts on the mesh
# ---------------------------------------------------------

output_dir = Path("pyvale-output") / "sensopt_ex00"
output_dir.mkdir(parents=True, exist_ok=True)
fig_nums = count(1)
vis_opts = sens.VisOptsSimSensors(
    interactive=False, camera_position="iso", show_edges=False, sens_label_font_size=12
)
for name, layout in (
    ("mounting", {}),
    ("installed", baseline.sensor_data),
    ("layout", result.sensor_data),
):
    plotter = opt.plot_opt_layout(
        layout,
        sim_data=case,
        spatial_dims=geom.EDim.THREED,
        design_space=design,
        mesh_selection=mounting,
        vis_opts=vis_opts,
    )
    plotter.screenshot(output_dir / f"sensopt_ex00_fig{next(fig_nums):02d}_{name}.png")
    plotter.view_vector((-1, -1, 0.7), viewup=(0, 0, 1))
    plotter.screenshot(
        output_dir / f"sensopt_ex00_fig{next(fig_nums):02d}_{name}_reverse.png"
    )
    plotter.close()
sens.save_sensor_layout(output_dir / "layout.json", result.sensor_data)
history_figure, _ = opt.plot_opt_history(result)
history_figure.savefig(output_dir / f"sensopt_ex00_fig{next(fig_nums):02d}_search.png")

# %%
# 6. Reconstruct and visualise the fields from a new virtual measurement
# ---------------------------------------------------------------------

snapshot_index = len(sample_times) // 2
snapshots: list[opt.OptReconSnapshot] = []
for row, (key, component, label, scale) in enumerate(
    (
        ("temperature", "temperature", "Temperature (°C)", 1.0),
        ("strain", "strain_yy", "Axial strain (microstrain)", 1e6),
    )
):
    truth = case.node_vars[component][:, sample_indices] * scale
    predictions: dict[str, np.ndarray] = {}
    for name, layout in (("Installed", baseline), ("Optimised", result)):
        sensor_data = layout.sensor_data[key]
        array = sens.copy_sensor_array(arrays[key], sensor_data=sensor_data)
        # Reuse the noise seed so layouts see the same measurement noise draw.
        array.set_error_chain(
            [sens.ErrRandGen(sens.GenNormal(std=noise_levels[key], seed=500 + row))]
        )
        measurements = array.get_measurements()[:, 0, :]
        prediction = (
            reconstructor.reconstruct(
                sensor_positions=sensor_data.positions,
                sensor_values=measurements,
                target_positions=coords,
            )
            * scale
        )
        predictions[name] = prediction
        rmse = np.sqrt(np.mean((prediction - truth) ** 2))
        print(f"{name} {label} RMSE {rmse:.3f}")

    snapshots.append(
        opt.OptReconSnapshot(
            label=label,
            truth=truth[:, snapshot_index],
            reconstructed=predictions["Optimised"][:, snapshot_index],
        )
    )

plotter = opt.plot_opt_reconstruction(
    mesh,
    tuple(snapshots),
    sample_time=sample_times[snapshot_index],
    vis_opts=replace(vis_opts, window_size_px=(1400, 850)),
)
plotter.screenshot(
    output_dir / f"sensopt_ex00_fig{next(fig_nums):02d}_reconstruction.png"
)
plotter.close()
