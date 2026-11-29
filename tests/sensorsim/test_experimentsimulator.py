"""Verify the SensorSim experiment export contains nominal metadata."""

from collections.abc import Callable, Iterator
from dataclasses import replace
from multiprocessing.pool import Pool
from pathlib import Path

import numpy as np
import pytest

import pyvale.geomops as geom
import pyvale.sensorsim as sens
import pyvale.sensorsim.experimentsimulator as exp_sim
from pyvale.dataio import SimData
from pyvale.verif import pointsensscalar


@pytest.mark.parametrize(
    ("workers", "parallel_mode"),
    [
        (None, sens.EExpSimPara.ALL),
        (2, sens.EExpSimPara.ALL),
        (2, sens.EExpSimPara.SPLIT),
    ],
)
def test_experiment_archive_saves_nominal_positions_and_requested_truth(
    tmp_path: Path, workers: int | None, parallel_mode: sens.EExpSimPara
) -> None:
    simulation = pointsensscalar.simdata_2d_analytic()
    nominal_positions = np.array([[0.25, 0.25, 0.0], [0.5, 0.5, 0.0]])
    sensor_data = sens.SensorData(positions=nominal_positions)
    sensor = pointsensscalar.sens_array_noerrs(simulation, sensor_data, geom.EDim.TWOD)
    position_offset = np.array([[0.01, 0.0, 0.0], [0.01, 0.0, 0.0]])
    sensor.set_error_chain(
        [
            sens.ErrSysField(
                sensor.get_field(), sens.ErrFieldData(pos_offset_xyz=position_offset)
            )
        ]
    )
    simulator = sens.ExperimentSimulator(
        {"sim": simulation},
        {"temp": sensor},
        sens.ExpSimOpts(workers=workers, para=parallel_mode),
        sens.ExpSimSaveKeys(truth="truth", pert_sens_times=None),
    )
    exp_data = simulator.run_experiments(num_exp_per_sim=2)
    archive_path = tmp_path / "sensor_export.npz"
    sens.save_exp_sim_data(archive_path, exp_data)
    loaded = sens.load_exp_sim_data(archive_path)

    np.testing.assert_array_equal(
        loaded[("sim", "temp", "sens_pos")], nominal_positions
    )
    np.testing.assert_allclose(
        loaded[("sim", "temp", "pert_sens_pos")],
        np.broadcast_to(nominal_positions + position_offset, (2, 2, 3)),
    )
    truth = np.broadcast_to(sensor.get_truth(), loaded[("sim", "temp", "meas")].shape)
    np.testing.assert_array_equal(loaded[("sim", "temp", "truth")], truth)


@pytest.mark.parametrize("parallel_mode", list(sens.EExpSimPara))
def test_experiment_values_and_axes_for_multiple_scenarios_and_arrays(
    parallel_mode: sens.EExpSimPara,
) -> None:
    reference = pointsensscalar.simdata_2d_analytic()
    assert reference.coords is not None
    scenario_times = {"cold": np.array([0.0, 2.0]), "hot": np.array([0.0, 1.0, 3.0])}
    scenario_offsets = {"cold": 10.0, "hot": 40.0}
    simulations: dict[str, SimData] = {}
    for scenario, times in scenario_times.items():
        temperature = scenario_offsets[scenario] + reference.coords[:, :1] + 2.0 * times
        simulations[scenario] = replace(
            reference, time=times, node_vars={"temperature": temperature}
        )

    positions_by_array = {
        "native": np.array([[1.0, 1.0, 0.0]]),
        "fixed": np.array([[1.0, 1.0, 0.0], [2.0, 1.0, 0.0]]),
    }
    fixed_times = np.array([0.5, 1.0, 1.5])
    num_experiments = 3

    def run_experiments(workers: int | None) -> dict[tuple[str, ...], np.ndarray]:
        field = sens.FieldScalar(simulations["cold"], "temperature", geom.EDim.TWOD)
        arrays: dict[str, sens.ISensorArray] = {}
        for name, positions in positions_by_array.items():
            array = sens.SensorsPoint(
                sens.SensorData(
                    positions=positions,
                    sample_times=fixed_times if name == "fixed" else None,
                ),
                field,
            )
            array.set_error_chain([sens.ErrSysOffset(2.0)])
            arrays[name] = array

        simulator = sens.ExperimentSimulator(
            simulations,
            arrays,
            sens.ExpSimOpts(workers=workers, para=parallel_mode),
            sens.ExpSimSaveKeys(
                truth="truth", pert_sens_times=None, pert_sens_pos=None
            ),
        )
        return simulator.run_experiments(num_exp_per_sim=num_experiments)

    serial = run_experiments(workers=None)
    parallel = run_experiments(workers=2)
    assert serial.keys() == parallel.keys()
    for key in serial:
        np.testing.assert_array_equal(serial[key], parallel[key])

    assert {
        (scenario, name) for scenario, name, quantity in serial if quantity == "meas"
    } == {("cold", "native"), ("cold", "fixed"), ("hot", "native"), ("hot", "fixed")}
    for scenario, native_times in scenario_times.items():
        for name, positions in positions_by_array.items():
            times = fixed_times if name == "fixed" else native_times
            expected_truth = (
                scenario_offsets[scenario] + positions[:, 0, None, None] + 2.0 * times
            )
            expected_shape = (num_experiments, len(positions), 1, len(times))
            expected_truth = np.broadcast_to(expected_truth, expected_shape)
            key = (scenario, name)
            assert serial[(*key, "meas")].shape == expected_shape
            np.testing.assert_array_equal(serial[(*key, "sens_times")], times)
            np.testing.assert_array_equal(serial[(*key, "sens_pos")], positions)
            np.testing.assert_allclose(serial[(*key, "truth")], expected_truth)
            np.testing.assert_allclose(serial[(*key, "meas")], expected_truth + 2.0)


class StatefulOffset(sens.IErrSimulator):
    """A non-RNG error whose call counter must be isolated between experiments."""

    def __init__(self) -> None:
        self.count = 0
        self.dependence = sens.EErrDep.INDEPENDENT

    def get_error_type(self) -> sens.EErrType:
        return sens.EErrType.SYSTEMATIC

    def get_error_dep(self) -> sens.EErrDep:
        return self.dependence

    def set_error_dep(self, dependence: sens.EErrDep) -> None:
        self.dependence = dependence

    def reseed(self, seed: int | None = None) -> None:
        pass

    def sim_errs(
        self, err_basis: np.ndarray, sens_data: sens.SensorData
    ) -> tuple[np.ndarray, sens.SensorData]:
        self.count += 1
        return np.full_like(err_basis, self.count), sens_data


def test_seeded_experiment_streams_match_every_execution_strategy() -> None:
    simulation = pointsensscalar.simdata_2d_analytic()
    data = sens.SensorData(positions=np.array([[1.0, 1.0, 0.0]]))
    noisy = pointsensscalar.sens_array_noerrs(simulation, data, geom.EDim.TWOD)
    quiet = pointsensscalar.sens_array_noerrs(simulation, data, geom.EDim.TWOD)
    stateful = StatefulOffset()
    noisy.set_error_chain(
        [
            stateful,
            sens.ErrSysField(
                noisy.get_field(),
                sens.ErrFieldData(
                    pos_rand_xyz=(
                        sens.GenNormal(std=0.05, seed=10),
                        sens.GenNormal(std=0.05, seed=10),
                        None,
                    )
                ),
                err_dep=sens.EErrDep.DEPENDENT,
            ),
            sens.ErrRandGen(sens.GenNormal(seed=10)),
            sens.ErrRandGen(sens.GenNormal(seed=10)),
        ]
    )
    base = sens.ExpSimOpts(seed=23)
    keys = sens.ExpSimSaveKeys(truth="truth", pert_sens_times=None)
    simulations = {"first": simulation, "second": simulation}
    arrays: dict[str, sens.ISensorArray] = {"a": noisy, "quiet": quiet, "b": noisy}

    def run(options: sens.ExpSimOpts) -> dict[tuple[str, ...], np.ndarray]:
        simulator = sens.ExperimentSimulator(simulations, arrays, options, keys)
        return simulator.run_experiments(num_exp_per_sim=3)

    serial = run(base)
    test_modes = (
        base,
        replace(base, workers=1, para=sens.EExpSimPara.ALL),
        replace(base, workers=2, para=sens.EExpSimPara.ALL),
        replace(base, workers=1, para=sens.EExpSimPara.SPLIT),
        replace(base, workers=3, para=sens.EExpSimPara.SPLIT),
    )
    for options in test_modes:
        result = run(options)
        assert list(result) == list(serial)
        for key in serial:
            np.testing.assert_array_equal(result[key], serial[key])

    assert stateful.count == 0
    perturbed_positions = serial["first", "a", "pert_sens_pos"]
    assert not np.array_equal(perturbed_positions[..., 0], perturbed_positions[..., 1])
    random = "rand_errs"
    first = serial["first", "a", random]
    assert not np.array_equal(first[0], first[1])
    assert not np.array_equal(first, serial["second", "a", random])
    assert not np.array_equal(first, serial["first", "b", random])
    assert not np.array_equal(first, run(replace(base, seed=24))["first", "a", random])
    assert not np.array_equal(
        run(sens.ExpSimOpts())["first", "a", random],
        run(sens.ExpSimOpts())["first", "a", random],
    )
    np.testing.assert_array_equal(serial["first", "quiet", random], 0.0)
    assert base.seed == 23 and base.workers is None


def test_individual_error_sources_receive_different_child_streams() -> None:
    simulation = pointsensscalar.simdata_2d_analytic()
    data = sens.SensorData(positions=np.array([[1.0, 1.0, 0.0]]))
    array = pointsensscalar.sens_array_noerrs(simulation, data, geom.EDim.TWOD)
    array.set_error_chain(
        [
            sens.ErrRandGen(sens.GenNormal(seed=10)),
            sens.ErrRandGen(sens.GenNormal(seed=10)),
        ],
        sens.ErrIntOpts(store_all_errs=True),
    )
    working = sens.copy_sensor_array(array, seed=42)
    working.sim_measurements()
    integrator = working.get_error_integrator()
    assert integrator is not None
    errors = integrator.get_errs_by_chain()
    assert errors is not None
    assert not np.array_equal(errors[0], errors[1])


def test_split_results_survive_reverse_worker_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulation = pointsensscalar.simdata_2d_analytic()
    data = sens.SensorData(positions=np.array([[1.0, 1.0, 0.0]]))
    array = pointsensscalar.sens_array_noerrs(simulation, data, geom.EDim.TWOD)
    array.set_error_chain([sens.ErrRandGen(sens.GenNormal())])
    options = sens.ExpSimOpts(seed=42)
    sequential = sens.ExperimentSimulator(
        {"sim": simulation}, {"array": array}, options
    )
    expected = sequential.run_experiments(num_exp_per_sim=3)

    def submit_in_reverse(
        pool: Pool,
        worker: Callable[
            [exp_sim._ExperimentBatch], dict[tuple[str, str, str], np.ndarray]
        ],
        batches: list[exp_sim._ExperimentBatch],
    ) -> Iterator[dict[tuple[str, str, str], np.ndarray]]:
        # One process completes batches in submission order. Yield in input order,
        # matching the contract of the real imap iterator.
        pending = [pool.apply_async(worker, (batch,)) for batch in reversed(batches)]
        return (result.get() for result in reversed(pending))

    monkeypatch.setattr(Pool, "imap", submit_in_reverse)
    split = sens.ExperimentSimulator(
        {"sim": simulation},
        {"array": array},
        replace(options, workers=1, para=sens.EExpSimPara.SPLIT),
    )
    actual = split.run_experiments(num_exp_per_sim=3)
    assert list(actual) == list(expected)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
