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
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.examples.sensopt._monoblock import (
    build_monoblock_arrays,
    build_monoblock_objectives,
    build_mounting_lines,
    load_monoblock_cases,
)

# %%
# 1. Load and prepare physics data
# --------------------------------

cases = load_monoblock_cases(include_perturbed=True)
sites = build_mounting_lines(5)
targets = build_mounting_lines(13)
sample_times = np.linspace(2.0, 18.0, 7)

# %%
# 2. Build virtual sensors
# ------------------------

installed = {key: positions[:2] for key, positions in sites.items()}
arrays = build_monoblock_arrays(cases["nominal"], installed, sample_times)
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
mean_objectives = build_monoblock_objectives(targets, sample_times, reduction=mean)
tail_objectives = build_monoblock_objectives(targets, sample_times, reduction=tail)
quality = opt.ObjMeasErr(sensor_keys=("temperature",))
measurement_limit = opt.ConstrainMeasErr(sensor_keys=("temperature",), max_error=10.0)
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
assert nominal.success and unconstrained.success and robust.success

output_dir = Path("pyvale-output") / "sensopt_ex07"
output_dir.mkdir(parents=True, exist_ok=True)
layout_path = output_dir / "layout.json"
sens.save_sensor_layout(layout_path, robust.sensor_data)
layouts = {
    "Nominal": nominal.sensor_data,
    "Robust": unconstrained.sensor_data,
    "Robust + limit": sens.load_sensor_layout(layout_path),
}
metrics: dict[str, tuple[float, float, float, float]] = {}
for label, layout in layouts.items():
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
    assert all(
        score.success for score in (mean_score, tail_score, error_score, snr_score)
    )
    metrics[label] = (
        mean_score.objective_values.item(),
        tail_score.objective_values.item(),
        error_score.objective_values.item(),
        -snr_score.objective_values.item(),
    )

# %%
# 5. Inspect and visualise the results
# ------------------------------------

figure, axes = plt.subplots(1, 3, figsize=(12, 4))
labels = tuple(metrics)
mean_scores, tail_scores, errors, snr_values = np.array(list(metrics.values())).T
index = np.arange(len(labels))
axes[0].bar(index - 0.18, mean_scores, width=0.36, label="Mean")
axes[0].bar(index + 0.18, tail_scores, width=0.36, label="Tail")
axes[0].set(ylabel="Normalised reconstruction loss", xticks=index, xticklabels=labels)
axes[0].legend()
axes[1].bar(labels, errors)
axes[1].axhline(
    measurement_limit.max_error, linestyle="--", color="black", label="Limit"
)
axes[1].set_ylabel("Worst temperature measurement RMSE")
axes[1].legend()
axes[2].bar(labels, snr_values)
axes[2].axhline(minimum_snr_db, linestyle="--", color="black", label="Limit")
axes[2].set_ylabel("Worst strain SNR (dB)")
axes[2].legend()
figure.tight_layout()
figure.savefig(output_dir / "robustness.png")
for label, (mean_score, tail_score, error, snr_db) in metrics.items():
    print(
        f"{label}: mean {mean_score:.3f}, tail {tail_score:.3f}, "
        f"measurement RMSE {error:.2f}, strain SNR {snr_db:.1f} dB"
    )
assert (
    metrics["Robust + limit"][2] <= measurement_limit.max_error < metrics["Robust"][2]
)
assert metrics["Robust + limit"][3] >= minimum_snr_db
