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
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.dataio import SimData
from pyvale.examples.sensopt.dual_blob import build_dual_blob_case
from pyvale.verif.analyticsimdatafactory import scalar_linear_2d

# %%
# 1. Load and prepare physics data
# --------------------------------


@dataclass(slots=True, kw_only=True)
class DualBlobSampler(opt.ISimSampler):
    mesh: SimData
    num_sim_scenarios: int

    def sample(self, *, rng: np.random.Generator) -> tuple[SimData, ...]:
        cases: list[SimData] = []
        for shift in rng.uniform(-1.5, 1.5, size=(self.num_sim_scenarios, 2)):
            cases.append(
                build_dual_blob_case(
                    self.mesh,
                    peak=(3.5 + float(shift[0]), 5.0),
                    trough=(7.5, 2.0 + float(shift[1])),
                )
            )
        return tuple(cases)


mesh, _ = scalar_linear_2d()
assert mesh.coords is not None
nominal = build_dual_blob_case(mesh, peak=(3.5, 5.0), trough=(7.5, 2.0))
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
        target_positions=mesh.coords,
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
    assert design.success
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

output_dir = Path("pyvale-output") / "sensopt_ex05"
output_dir.mkdir(parents=True, exist_ok=True)
figure, axis = plt.subplots()
axis.scatter(*sites[:, :2].T, label="Candidates")
for label, result in evaluations.items():
    positions = result.sensor_data["temperature"].positions
    assert result.success and positions is not None
    axis.scatter(*positions[:, :2].T, marker="x", label=label)
    print(f"{label} held-out RMSE {result.objective_values[0]:.3f}")
axis.set(xlabel="x", ylabel="y", aspect="equal")
axis.legend()
figure.savefig(output_dir / "held_out_layouts.png")
