# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Design for sampled physics
==========================
"""

from dataclasses import dataclass, replace
from itertools import count
from pathlib import Path

import numpy as np

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.dataio import SimData
from pyvale.verif.analyticsimdatafactory import scalar_linear_2d

# %%
# 1. Load and prepare physics data
# --------------------------------


@dataclass(slots=True, kw_only=True)
class DualBlobSampler(opt.ISimSampler):
    mesh: SimData
    num_sim_scenarios: int

    def sample(self, *, rng: np.random.Generator) -> tuple[SimData, ...]:
        coords = np.asarray(self.mesh.coords)
        x, y = coords[:, 0], coords[:, 1]
        times = np.asarray(self.mesh.time)
        cases: list[SimData] = []
        for peak_shift, trough_shift in rng.uniform(
            -1.5, 1.5, size=(self.num_sim_scenarios, 2)
        ):
            warm = np.exp(
                -0.5 * (((x - 3.5 - peak_shift) / 0.9) ** 2 + ((y - 5.0) / 0.8) ** 2)
            )
            cool = np.exp(
                -0.5 * (((x - 7.5) / 1.2) ** 2 + ((y - 2.0 - trough_shift) / 0.9) ** 2)
            )
            temperature = 20.0 + (14.0 * warm - 9.0 * cool)[:, None] * (
                0.5 + 0.5 * times
            )
            cases.append(replace(self.mesh, node_vars={"temperature": temperature}))
        return tuple(cases)


mesh, _ = scalar_linear_2d()
coords = np.asarray(mesh.coords)
x, y = coords[:, 0], coords[:, 1]
times = np.asarray(mesh.time)
warm = np.exp(-0.5 * (((x - 3.5) / 0.9) ** 2 + ((y - 5.0) / 0.8) ** 2))
cool = np.exp(-0.5 * (((x - 7.5) / 1.2) ** 2 + ((y - 2.0) / 0.9) ** 2))
temperature = 20.0 + (14.0 * warm - 9.0 * cool)[:, None] * (0.5 + 0.5 * times)
nominal = replace(mesh, node_vars={"temperature": temperature})
sites = geom.gen_pos_grid_inside(
    num_sensors=(4, 3, 1), x_lims=(0.0, 10.0), y_lims=(0.0, 7.5), z_lims=(0.0, 0.0)
)

# %%
# 2. Build virtual sensors
# ------------------------

field = sens.FieldScalar(nominal, "temperature", geom.EDim.TWOD)
array = sens.SensorsPoint(sens.SensorData(positions=sites[:3]), field)
array.set_error_chain([sens.ErrRandGen(sens.GenNormal(std=0.5))])

# %%
# 3. Define the design space and objectives
# -----------------------------------------

objective = opt.ObjTerm(
    objective=opt.ObjFieldRecon(
        target_positions=coords,
        reference_field="temperature",
        sensor_keys=("temperature",),
        component_index=0,
    ),
    eval_strat=opt.EvalStrat(
        reductions=(
            opt.EvalMean(axis=opt.EEvalAxis.VIRTUAL_EXP),
            opt.EvalMean(axis=opt.EEvalAxis.SIM_SCENARIO),
        )
    ),
)
engine = opt.SensorOptEngine(
    sensor_arrays={"temperature": array},
    design_space=opt.DesignSpace(positions={"temperature": sites}),
    objectives=(objective,),
    optimiser=opt.OptGreedyForward(num_sensors=3),
    num_virtual_exps=2,
    seed=123,
    progress=False,
)

# %%
# 4. Run the optimisation
# -----------------------

designs = {
    "Nominal": engine.optimise(),
    "Sampled": replace(
        engine, sim_scenarios=DualBlobSampler(mesh=mesh, num_sim_scenarios=6)
    ).optimise(),
}
held_out = DualBlobSampler(mesh=mesh, num_sim_scenarios=12)
evaluations: dict[str, opt.OptResult] = {}
for name, design in designs.items():
    selected = sens.copy_sensor_array(
        array, sensor_data=design.sensor_data["temperature"]
    )
    evaluations[name] = replace(
        engine,
        sensor_arrays={"temperature": selected},
        sim_scenarios=held_out,
        design_space=opt.DesignSpace(),
        optimiser=opt.OptFixedLayout(),
        seed=321,
    ).optimise()

# %%
# 5. Inspect and visualise the results
# ------------------------------------

output_dir = Path("pyvale-output") / "sensopt_ex06"
output_dir.mkdir(parents=True, exist_ok=True)
fig_nums = count(1)
for label, result in evaluations.items():
    plotter = opt.plot_opt_layout(
        result.sensor_data,
        sim_data=nominal,
        spatial_dims=geom.EDim.TWOD,
        design_space=engine.design_space,
        vis_opts=sens.VisOptsSimSensors(
            interactive=False, show_edges=False, sens_label_font_size=12
        ),
    )
    plotter.screenshot(
        output_dir / f"sensopt_ex06_fig{next(fig_nums):02d}_{label.lower()}_layout.png"
    )
    plotter.close()
    print(f"{label} held-out RMSE {result.objective_values[0]:.3f}")
