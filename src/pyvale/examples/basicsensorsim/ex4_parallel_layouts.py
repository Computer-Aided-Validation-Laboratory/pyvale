# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 The Computer Aided Validation Team
# ==============================================================================

"""Compare serial and four-worker all-trial batches for two sensor layouts."""

from dataclasses import replace
from time import perf_counter

import numpy as np

import pyvale.geomops as geom
import pyvale.sensorsim as sens
from pyvale.dataio import EMeshType, SimData


def main() -> None:
    """Time a seeded virtual experiment study with and without workers."""
    coords = np.array([[0., 0., 0.], [10., 0., 0.], [10., 10., 0.], [0., 10., 0.]])
    times = np.linspace(0.0, 1.0, 24)
    nominal = SimData(
        num_spat_dims=2,
        mesh_type=EMeshType.SURF,
        coords=coords,
        connect={"plate": np.array([[0, 1, 2, 3]])},
        time=times,
        node_vars={"temperature": coords[:, :1] * (1.0 + times)},
    )
    scenarios = {
        f"load_{index}": replace(
            nominal,
            node_vars={"temperature": coords[:, :1] * (1.0 + scale * times)},
        )
        for index, scale in enumerate(np.linspace(0.8, 1.2, 4))
    }
    sensor_data = sens.SensorData(
        positions=geom.gen_cartesian_pos_grid_inside(
            (16, 12, 1), (1.0, 9.0), (1.0, 9.0), (0.0, 0.0)
        ),
        spatial_averager=sens.EIntSpatialType.QUAD4PT,
        spatial_dims=np.array([0.2, 0.2, 0.0]),
    )
    assert sensor_data.positions is not None
    field = sens.FieldScalar(nominal, "temperature", geom.EDim.TWOD)
    array = sens.SensorsPoint(sensor_data, field)
    array.set_error_chain(
        [
            sens.ErrSysField(
                field,
                sens.ErrFieldData(pos_rand_xyz=(sens.GenNormal(std=0.02), None, None)),
            ),
            sens.ErrRandGen(sens.GenNormal(std=0.05)),
        ]
    )
    layouts = {
        "baseline": {"temperature": sensor_data},
        "shifted": {
            "temperature": replace(
                sensor_data, positions=sensor_data.positions + [0.2, 0.0, 0.0]
            )
        },
    }
    save_keys = sens.ExpSimSaveKeys(
        sys=None, rand=None, pert_sens_pos=None, pert_sens_times=None
    )
    num_trials = 36
    print(
        f"Running {len(layouts)} layouts × {len(scenarios)} scenarios "
        f"× {num_trials} trials with {len(sensor_data.positions)} sensors each.",
        flush=True,
    )
    serial = sens.ExperimentSimulator(
        scenarios, {"temperature": array}, seed=42,
        exp_save_keys=save_keys, progress=False
    )
    parallel = sens.ExperimentSimulator(
        scenarios, {"temperature": array}, workers=4, seed=42,
        exp_save_keys=save_keys, progress=False
    )
    print("Running serial layout batches…", flush=True)
    started = perf_counter()
    serial_results = serial.run_layouts(layouts, num_exp_per_sim=num_trials)
    serial_time = perf_counter() - started

    print("Running layout batches with four workers…", flush=True)
    started = perf_counter()
    parallel_results = parallel.run_layouts(layouts, num_exp_per_sim=num_trials)
    parallel_time = perf_counter() - started

    for name, histories in serial_results.items():
        for key, values in histories.items():
            np.testing.assert_array_equal(values, parallel_results[name][key])
    print(f"Serial {serial_time:.3f} s")
    print(f"Four workers (all trials per pair) {parallel_time:.3f} s")
    print(f"Speedup {serial_time / parallel_time:.2f}×. Seeded outputs match.")


if __name__ == "__main__":
    main()
