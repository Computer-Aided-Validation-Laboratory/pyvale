# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Design a 3D thermo-mechanical monoblock layout
==============================================
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.examples.sensopt._monoblock import (
    build_monoblock_arrays,
    build_monoblock_objectives,
    build_mounting_lines,
    load_monoblock_cases,
    save_monoblock_layout_image,
)

# %%
# 1. Load and prepare physics data
# --------------------------------

case = load_monoblock_cases()["nominal"]
sites = build_mounting_lines(5)
targets = build_mounting_lines(13)
sample_times = np.linspace(2.0, 18.0, 7)

# %%
# 2. Build virtual sensors
# ------------------------

installed = {key: positions[:2] for key, positions in sites.items()}
arrays = build_monoblock_arrays(case, installed, sample_times)

# %%
# 3. Define the design space and objectives
# -----------------------------------------

design = opt.DesignSpace(
    positions=sites,
    input_constraints=(opt.ConstrainSensSep(min_distance=2.5),),
)
objectives = build_monoblock_objectives(targets, sample_times)
engine = opt.SensorOptEngine(
    sensor_arrays=arrays,
    design_space=design,
    objectives=objectives,
    optimiser=opt.OptFixedLayout(),
    seed=123,
    history_stride=1,
    progress=False,
)

# %%
# 4. Run the optimisation
# -----------------------

baseline = engine.optimise()
result = replace(engine, optimiser=opt.OptExhaustive(num_sensors=4)).optimise()
assert baseline.success and result.success
assert result.objective_values[0] <= baseline.objective_values[0] + 1e-12

# %%
# 5. Inspect and visualise the results
# ------------------------------------

output_dir = Path("pyvale-output") / "sensopt_ex06"
output_dir.mkdir(parents=True, exist_ok=True)
sens.save_sensor_layout(output_dir / "layout.json", result.sensor_data)
figure, axes = plt.subplots(1, 2, figsize=(10, 4))
for axis, label, layout in (
    (axes[0], "Installed", baseline),
    (axes[1], "Selected", result),
):
    image = output_dir / f"{label.lower()}.png"
    save_monoblock_layout_image(arrays["temperature"], layout.sensor_data, image)
    axis.imshow(plt.imread(image))
    axis.set_title(f"{label} · score {layout.objective_values[0]:.2f}")
    axis.set_axis_off()
figure.legend(
    handles=[
        Patch(color="orange", label="Temperature"),
        Patch(color="royalblue", label="Strain"),
    ],
    loc="lower center",
    ncols=2,
)
figure.savefig(output_dir / "comparison.png")
