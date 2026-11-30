# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Design a 3D monoblock layout for uncertain conditions
=====================================================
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
# 1. Load and prepare physics data
# --------------------------------

paths = dataset.thermomechanical_3d_experiment_paths()
cases = {
    name: geom.scale_length_units(
        scale=1000.0,
        sim_data=mh.ExodusLoader(path).load_all_sim_data(),
        disp_keys=("disp_x", "disp_y", "disp_z"),
    )
    for name, path in zip(("nominal", "perturbed"), paths, strict=True)
}
case = cases["nominal"]
coords = np.asarray(case.coords)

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
sample_times = np.linspace(2.0, 18.0, 7)

# %%
# 2. Build virtual sensors
# ------------------------

installed = {key: positions[:2] for key, positions in sites.items()}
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
arrays["temperature"].set_error_chain(
    [
        sens.ErrSysField(
            arrays["temperature"].get_field(),
            sens.ErrFieldData(time_offset=np.full_like(sample_times, 0.4)),
        ),
        sens.ErrRandGen(sens.GenNormal(std=0.75)),
    ]
)
arrays["strain"].set_error_chain([sens.ErrRandGen(sens.GenNormal(std=10e-6))])

# %%
# 3. Define the design space and objectives
# -----------------------------------------

scenarios = opt.EEvalAxis.SIM_SCENARIO
experiments = opt.EEvalAxis.VIRTUAL_EXP
mean = opt.EvalStrat(
    reductions=(
        opt.EvalMean(axis=experiments),
        opt.EvalMean(axis=scenarios),
    )
)
tail = opt.EvalStrat(
    reductions=(
        opt.EvalCVaR(axis=experiments, probability=0.6),
        opt.EvalMax(axis=scenarios),
    )
)
# Scale RMSE by engineering tolerances to combine temperature and strain.
mean_objectives = tuple(
    opt.ObjTerm(
        label=component,
        objective=opt.ObjFieldRecon(
            target_positions=coords,
            target_times=sample_times,
            reference_field=component,
            sensor_keys=(key,),
            component_index=0,
        ),
        normalisation=opt.ObjNormAffine(gain=1.0 / error_scale),
        eval_strat=mean,
    )
    for key, component, error_scale in (
        ("temperature", "temperature", 40.0),
        ("strain", "strain_yy", 250e-6),
    )
)
tail_objectives = tuple(replace(term, eval_strat=tail) for term in mean_objectives)
quality = opt.ObjMeasErr(sensor_keys=("temperature",))
measurement_limit = opt.ConstrainMeasErr(sensor_keys=("temperature",), max_error=1.92)
strain_snr = opt.ObjSignalToNoise(sensor_keys=("strain",), noise_rms=10e-6)
minimum_snr_db = 20.0
snr_limit = opt.ConstrainObjVal(objective=strain_snr, max_value=-minimum_snr_db)
design = opt.DesignSpace(
    positions=sites, input_constraints=(opt.ConstrainSensSep(min_distance=2.5),)
)
engine = opt.SensorOptEngine(
    sensor_arrays=arrays,
    design_space=design,
    objectives=mean_objectives,
    optimiser=opt.OptExhaustive(num_sensors=4),
    seed=123,
    num_virtual_exps=3,
    progress=False,
)

# %%
# 4. Run the optimisation
# -----------------------

nominal = engine.optimise()
robust_engine = replace(engine, sim_scenarios=cases, objectives=tail_objectives)
unconstrained = robust_engine.optimise()
robust = replace(
    robust_engine,
    design_space=replace(design, output_constraints=(measurement_limit, snr_limit)),
).optimise()

output_dir = Path("pyvale-output") / "sensopt_ex07"
output_dir.mkdir(parents=True, exist_ok=True)
fig_nums = count(1)
layout_path = output_dir / "layout.json"
sens.save_sensor_layout(layout_path, robust.sensor_data)
layouts = {
    "Nominal": ("nominal", nominal.sensor_data),
    "Robust": ("robust", unconstrained.sensor_data),
    "Robust + limit": ("constrained", sens.load_sensor_layout(layout_path)),
}
metrics: dict[str, tuple[float, float, float, float]] = {}
for label, (_, layout) in layouts.items():
    selected = {
        key: sens.copy_sensor_array(arrays[key], sensor_data=data)
        for key, data in layout.items()
    }
    score_engine = replace(
        robust_engine,
        sensor_arrays=selected,
        design_space=opt.DesignSpace(),
        optimiser=opt.OptFixedLayout(),
    )
    mean_score = replace(score_engine, objectives=mean_objectives).optimise()
    tail_score = score_engine.optimise()
    error_score = replace(
        score_engine,
        objectives=(
            opt.ObjTerm(
                objective=quality,
                eval_strat=opt.EvalStrat(
                    reductions=(
                        opt.EvalMax(axis=experiments),
                        opt.EvalMax(axis=scenarios),
                    )
                ),
            ),
        ),
    ).optimise()
    snr_score = replace(
        score_engine,
        objectives=(
            opt.ObjTerm(
                objective=strain_snr,
                eval_strat=opt.EvalStrat(
                    reductions=(
                        opt.EvalMax(axis=experiments),
                        opt.EvalMax(axis=scenarios),
                    )
                ),
            ),
        ),
    ).optimise()
    metrics[label] = (
        mean_score.objective_values.item(),
        tail_score.objective_values.item(),
        error_score.objective_values.item(),
        -snr_score.objective_values.item(),
    )

# %%
# 5. Inspect and visualise the results
# ------------------------------------

vis_opts = sens.VisOptsSimSensors(
    interactive=False, camera_position="iso", show_edges=False, sens_label_font_size=12
)
for image, layout in (("mounting", {}), *layouts.values()):
    plotter = opt.plot_opt_layout(
        layout,
        sim_data=case,
        spatial_dims=geom.EDim.THREED,
        design_space=design,
        mesh_selection=mounting,
        vis_opts=vis_opts,
    )
    plotter.screenshot(output_dir / f"sensopt_ex07_fig{next(fig_nums):02d}_{image}.png")
    plotter.view_vector((-1, -1, 0.7), viewup=(0, 0, 1))
    plotter.screenshot(
        output_dir / f"sensopt_ex07_fig{next(fig_nums):02d}_{image}_reverse.png"
    )
    plotter.close()

metric_labels = (
    "Mean normalised reconstruction loss",
    "Tail normalised reconstruction loss",
    "Worst temperature measurement RMSE",
    "Worst strain SNR (dB)",
)
figure, _ = opt.plot_opt_metric_comparison(
    {
        metric: {label: scores[index] for label, scores in metrics.items()}
        for index, metric in enumerate(metric_labels)
    },
    limits={
        metric_labels[2]: measurement_limit.max_error,
        metric_labels[3]: minimum_snr_db,
    },
)
figure.savefig(output_dir / f"sensopt_ex07_fig{next(fig_nums):02d}_robustness.png")
for label, (mean_score, tail_score, error, snr_db) in metrics.items():
    print(
        f"{label}: mean {mean_score:.3f}, tail {tail_score:.3f}, "
        f"measurement RMSE {error:.2f}, strain SNR {snr_db:.1f} dB"
    )
