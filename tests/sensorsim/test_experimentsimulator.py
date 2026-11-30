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
        workers=workers,
        parallel_mode=parallel_mode,
        exp_save_keys=sens.ExpSimSaveKeys(truth="truth", pert_sens_times=None),
        progress=False,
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
            workers=workers,
            parallel_mode=parallel_mode,
            progress=False,
            exp_save_keys=sens.ExpSimSaveKeys(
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
    keys = sens.ExpSimSaveKeys(truth="truth", pert_sens_times=None)
    simulations = {"first": simulation, "second": simulation}
    arrays: dict[str, sens.ISensorArray] = {"a": noisy, "quiet": quiet, "b": noisy}

    def run(
        workers: int | None = None,
        parallel_mode: sens.EExpSimPara = sens.EExpSimPara.ALL,
        *,
        seed: int | None = 23,
    ) -> dict[tuple[str, ...], np.ndarray]:
        simulator = sens.ExperimentSimulator(
            simulations,
            arrays,
            workers=workers,
            parallel_mode=parallel_mode,
            seed=seed,
            exp_save_keys=keys,
            progress=False,
        )
        return simulator.run_experiments(num_exp_per_sim=3)

    serial = run()
    test_modes = (
        (None, sens.EExpSimPara.ALL),
        (1, sens.EExpSimPara.ALL),
        (2, sens.EExpSimPara.ALL),
        (1, sens.EExpSimPara.SPLIT),
        (3, sens.EExpSimPara.SPLIT),
    )
    for workers, parallel_mode in test_modes:
        result = run(workers, parallel_mode)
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
    assert not np.array_equal(first, run(seed=24)["first", "a", random])
    assert not np.array_equal(
        run(seed=None)["first", "a", random],
        run(seed=None)["first", "a", random],
    )
    np.testing.assert_array_equal(serial["first", "quiet", random], 0.0)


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
    sequential = sens.ExperimentSimulator(
        {"sim": simulation}, {"array": array}, seed=42, progress=False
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
        workers=1,
        parallel_mode=sens.EExpSimPara.SPLIT,
        seed=42,
        progress=False,
    )
    actual = split.run_experiments(num_exp_per_sim=3)
    assert list(actual) == list(expected)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])


def test_named_layouts_match_serial_parallel_and_saved_archives(tmp_path: Path) -> None:
    simulation = pointsensscalar.simdata_2d_analytic()
    assert simulation.time is not None
    positions = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
    original = sens.SensorData(positions=positions)
    template = pointsensscalar.sens_array_noerrs(simulation, original, geom.EDim.TWOD)
    template.set_error_chain([sens.ErrRandGen(sens.GenNormal())])
    arrays = {"unused": template, "point": template}
    simulations = {"base": simulation, "other": simulation}
    layouts = {
        "single": {
            "point": replace(
                original, positions=positions[:1], sample_times=simulation.time[:1]
            )
        },
        "pair": {"point": replace(original, sample_times=simulation.time[:2])},
        "empty": {},
    }
    serial = sens.ExperimentSimulator(simulations, arrays, seed=42, progress=False)
    parallel = sens.ExperimentSimulator(
        simulations, arrays, workers=3, seed=42, progress=False
    )
    expected = serial.run_layouts(layouts, num_exp_per_sim=5)
    actual = parallel.run_layouts(layouts, num_exp_per_sim=5)
    reordered = parallel.run_layouts(
        dict(reversed(list(layouts.items()))), num_exp_per_sim=5
    )

    assert list(expected) == list(actual) == list(layouts)
    assert actual["empty"] == {}
    assert actual["single"]["base", "point", "meas"].shape == (5, 1, 1, 1)
    assert actual["pair"]["base", "point", "meas"].shape == (5, 2, 1, 2)
    assert not np.array_equal(
        actual["single"]["base", "point", "rand_errs"][:, 0, 0, 0],
        actual["pair"]["base", "point", "rand_errs"][:, 0, 0, 0],
    )
    for name, histories in expected.items():
        assert list(histories) == list(actual[name])
        archive = tmp_path / f"{name}.npz"
        sens.save_exp_sim_data(archive, actual[name])
        loaded = sens.load_exp_sim_data(archive)
        for key, values in histories.items():
            assert key[1] == "point"
            np.testing.assert_array_equal(actual[name][key], values)
            np.testing.assert_array_equal(reordered[name][key], values)
            np.testing.assert_array_equal(loaded[key], values)
    unchanged = template.get_sensor_data()
    np.testing.assert_array_equal(unchanged.positions, positions)
    assert unchanged.sample_times is None

    with pytest.raises(ValueError, match="unknown arrays"):
        serial.run_layouts({"bad": {"missing": original}}, num_exp_per_sim=1)


@pytest.mark.parametrize(
    ("workers", "mode", "heading", "total", "unit"),
    [
        (None, sens.EExpSimPara.ALL, "Serial", 2, "scenario–array pairs"),
        (2, sens.EExpSimPara.ALL, "ALL", 2, "scenario–array pairs"),
        (2, sens.EExpSimPara.SPLIT, "SPLIT", 6, "virtual experiments"),
    ],
)
def test_experiment_progress_reports_completed_work(
    workers: int | None,
    mode: sens.EExpSimPara,
    heading: str,
    total: int,
    unit: str,
    capfd: pytest.CaptureFixture[str],
) -> None:
    simulation = pointsensscalar.simdata_2d_analytic()
    data = sens.SensorData(positions=np.array([[1.0, 1.0, 0.0]]))
    array = pointsensscalar.sens_array_noerrs(simulation, data, geom.EDim.TWOD)
    simulator = sens.ExperimentSimulator(
        {"first": simulation, "second": simulation},
        {"array": array},
        workers=workers,
        parallel_mode=mode,
    )
    simulator.run_experiments(num_exp_per_sim=3)
    lines = capfd.readouterr().out.splitlines()
    assert lines[0].startswith(f"[ExpSim] {heading} | 2 scenarios | 1 array |")
    assert f"[ExpSim] 1/{total} {unit} complete |" in lines[1]
    assert f"[ExpSim] Finished | {total}/{total} {unit} complete |" in lines[-1]


def test_layout_progress_reports_one_line_per_chunk(
    capfd: pytest.CaptureFixture[str],
) -> None:
    simulation = pointsensscalar.simdata_2d_analytic()
    data = sens.SensorData(positions=np.array([[1.0, 1.0, 0.0]]))
    array = pointsensscalar.sens_array_noerrs(simulation, data, geom.EDim.TWOD)
    simulations = {"first": simulation, "second": simulation}
    layouts = {"a": {"array": data}, "b": {"array": data}, "empty": {}}
    simulator = sens.ExperimentSimulator(simulations, {"array": array}, workers=3)
    simulator.run_layouts(layouts, num_exp_per_sim=2)
    lines = capfd.readouterr().out.splitlines()
    assert lines[0] == (
        "[ExpSim] Layout comparison | 3 layouts | 2 scenarios | "
        "2 trials per pair | 3 workers"
    )
    assert len(lines) == 5
    for index, count in enumerate((2, 3, 4), start=1):
        label = f"Batch {index}/3 | {count}/4 layout–scenario pairs complete |"
        assert label in lines[index]
    assert "[ExpSim] Finished | 4/4 layout–scenario pairs complete |" in lines[-1]

    quiet = sens.ExperimentSimulator(simulations, {"array": array}, progress=False)
    quiet.run_layouts(layouts, num_exp_per_sim=2)
    quiet.run_experiments(num_exp_per_sim=2)
    assert capfd.readouterr().out == ""


def test_collect_virtual_experiments_stays_quiet(
    capsys: pytest.CaptureFixture[str],
) -> None:
    simulation = pointsensscalar.simdata_2d_analytic()
    data = sens.SensorData(positions=np.array([[1.0, 1.0, 0.0]]))
    array = pointsensscalar.sens_array_noerrs(simulation, data, geom.EDim.TWOD)
    outputs = sens.ExperimentSimulator.collect_virtual_exps(
        scenario_arrays={"simulation": {"array": array}},
        sensor_data={"array": data},
        num_virtual_exps=2,
        required_outputs=frozenset({sens.EExpSimKeys.MEASUREMENT}),
        seed=42,
    )
    assert outputs
    assert capsys.readouterr().out == ""


def test_archive_loads_overlapping_labels_by_exact_key(tmp_path: Path) -> None:
    exp_data = {
        ("hot", "temp", "meas"): np.array([20.0]),
        ("hotter", "temp", "meas"): np.array([23.0]),
    }
    archive_path = tmp_path / "experiment.npz"
    # ZIP member order can differ from the order of the recorded key tuples.
    np.savez(
        archive_path,
        keys=np.array(["hot", "temp", "meas", "hotter", "temp", "meas"]),
        key_lens=np.array([3, 3], dtype=np.uint8),
        **{"hotter-temp-meas": np.array([23.0]), "hot-temp-meas": np.array([20.0])},
    )
    loaded = sens.load_exp_sim_data(archive_path)

    assert loaded.keys() == exp_data.keys()
    for key, expected in exp_data.items():
        np.testing.assert_array_equal(loaded[key], expected)


def test_archive_rejects_ambiguous_keys(tmp_path: Path) -> None:
    exp_data = {
        ("two-parts", "reading"): np.array([23.0]),
        ("two", "parts-reading"): np.array([20.0]),
    }
    archive_path = tmp_path / "experiment.npz"

    with pytest.raises(ValueError, match="collides"):
        sens.save_exp_sim_data(archive_path, exp_data)
    assert not archive_path.exists()
