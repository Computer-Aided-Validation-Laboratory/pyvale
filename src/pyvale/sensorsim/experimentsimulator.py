# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
This module is used for performing Monte-Carlo virtual experiments over a series
of input simulation cases and sensor arrays.
"""

import enum
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import blake2b
from multiprocessing.pool import Pool
from numbers import Integral
from time import perf_counter
from typing import TypeVar

import numpy as np
import numpy.typing as npt

from pyvale.dataio.simdata import SimData
from pyvale.sensorsim.enums import EExpSimKeys
from pyvale.sensorsim.errorintegrator import _copy_error_integrator
from pyvale.sensorsim.exceptions import ExpSimError
from pyvale.sensorsim.field import _build_scenario_sampler
from pyvale.sensorsim.sensorarray import (
    ISensorArray,
    copy_sensor_array,
    resolve_sample_times,
)
from pyvale.sensorsim.sensordata import SensorData
from pyvale.sensorsim.sensorspoint import SensorsPoint


class EExpSimPara(enum.Enum):
    """Parallelisation strategy to use for simulated experiments."""

    ALL = enum.auto()
    """Each worker performs 'ALL' N simulated experiments for each combination of
    simulation data and sensor arrays. This is the best option of point sensors.
    """

    SPLIT = enum.auto()
    """Simulations are 'SPLIT' across workers each performing 1 of N simulations
    for any given combination of simulation data and sensor arrays. This is the
    best option for when each simulation is computationally heavy such as
    imaging workflows.
    """


@dataclass(slots=True)
class ExpSimSaveKeys:
    """Default string keys used for saving experiment simulation data in the
    returned data dictionary. These keys appear in the last position of the
    tuple key and indicate the data that is available. The first two positions
    in the tuple key indicate the simulation key and sensor array key. For
    example (sim_key,sensor_key,data_key). Setting any of the data keys in this
    class to None will mean that data is not saved from the simulation. This is
    useful if you only want the simulated measurements but not the error
    breakdown or if you are noy using field errors and don't need the perturbed
    sensor data. Note that the measurement key must be specified.
    """

    meas: str = "meas"
    """Default string key for the measurement array, must be specified.
    """

    sens_times: str = "sens_times"
    """Default string key for the nominal sensor sampling times. Must be
    specified and stored such that resuls traces can be plotted.
    """

    sys: str | None = "sys_errs"
    """Deafult string key for the systematic error array. Set to None to not
    save the array.
    """

    rand: str | None = "rand_errs"
    """Deafult string key for the random error array. Set to None to not
    save the array.
    """

    truth: str | None = None
    """String key for the truth array. By default None as the truth array can
    be calculated from the measurement array and error arrays.
    """

    pert_sens_times: str | None = "pert_sens_times"
    """Default string key for perturbed sensor times when field errors are used.
    Set to None if there are no field errors or if the field error is not
    perturbing the sensor sampling times.
    """

    pert_sens_pos: str | None = "pert_sens_pos"
    """Default string key for perturbed sensor positions when field errors are
    used. Set to None if there are no field errors or if the field error is not
    perturbing the sensor positions.
    """

    sens_pos: str | None = "sens_pos"
    """Key for nominal sensor positions, shaped (sensor, xyz). None omits them."""


_MEASURED_OUTPUTS = frozenset(
    {
        EExpSimKeys.MEASUREMENT,
        EExpSimKeys.SYSTEMATIC_ERROR,
        EExpSimKeys.RANDOM_ERROR,
    }
)
_VIRTUAL_EXP_OUTPUTS = _MEASURED_OUTPUTS | frozenset(
    {
        EExpSimKeys.TRUTH,
        EExpSimKeys.SENSOR_TIMES,
        EExpSimKeys.SENSOR_POSITIONS,
    }
)


@dataclass(slots=True)
class _ExpProgress:
    heading: str
    total: int
    unit: str
    num_batches: int | None = None
    min_interval: float = 0.0
    started: float = field(default_factory=perf_counter, init=False)
    completed: int = field(default=0, init=False)
    batch: int = field(default=0, init=False)
    last_update: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        print(f"[ExpSim] {self.heading}", flush=True)

    def advance(self, count: int = 1) -> None:
        self.completed += count
        now = perf_counter()
        if self.last_update is not None and now - self.last_update < self.min_interval:
            return
        self.last_update = now
        batch_label = ""
        if self.num_batches is not None:
            self.batch += 1
            batch_label = f"Batch {self.batch:,}/{self.num_batches:,} | "
        print(
            f"[ExpSim] {batch_label}{self.completed:,}/{self.total:,} "
            f"{self.unit} complete | {now - self.started:.1f} s",
            flush=True,
        )

    def finish(self) -> None:
        print(
            f"[ExpSim] Finished | {self.completed:,}/{self.total:,} "
            f"{self.unit} complete | {perf_counter() - self.started:.1f} s",
            flush=True,
        )


class ExperimentSimulator:
    """An experiment simulator for running Monte-Carlo simulation by applying a
    dictionary of sensor arrays to a dictionary of simulations over a given
    number of user defined experiments.
    """

    __slots__ = (
        "_workers", "_parallel_mode", "_seed", "_save_keys", "_sens_dict",
        "_sim_dict", "_progress",
    )

    def __init__(
        self,
        sim_dict: dict[str, SimData],
        sensor_arrays: dict[str, ISensorArray],
        *,
        workers: int | None = None,
        parallel_mode: EExpSimPara = EExpSimPara.ALL,
        seed: int | None = None,
        exp_save_keys: ExpSimSaveKeys | None = None,
        progress: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        sim_dict : dict[str,SimData]
            The simulations
        sensor_arrays : dict[str,ISensorArray]
            The sensor arrays that will be applied to each simulation to
            generate the virtual experiment data.
        workers : int | None
            Process count. None runs sequentially.
        parallel_mode : EExpSimPara
            Dispatch mode for run_experiments(). ALL keeps trials together.
        seed : int | None
            Master seed. None draws fresh entropy per run.
        exp_save_keys : ExpSimSaveKeys | None
            Specify which experiment outputs are stored and their keys.
        progress : bool
            Print progress for run_experiments() and run_layouts().
        """

        self._sim_dict = sim_dict
        self._sens_dict = sensor_arrays

        _validate_workers(workers)
        if not isinstance(parallel_mode, EExpSimPara):
            raise TypeError("parallel_mode must be an EExpSimPara member.")
        self._workers = workers
        self._parallel_mode = parallel_mode
        self._seed = seed
        self._progress = progress

        if exp_save_keys is None:
            self._save_keys = ExpSimSaveKeys()
        else:
            self._save_keys = exp_save_keys

    @staticmethod
    def collect_virtual_exps(
        *,
        scenario_arrays: Mapping[str, Mapping[str, ISensorArray]],
        sensor_data: Mapping[str, SensorData],
        num_virtual_exps: int,
        required_outputs: frozenset[EExpSimKeys],
        seed: int | None = None,
        candidate_key: tuple[int, ...] = (),
    ) -> dict[tuple[str, str, EExpSimKeys], npt.NDArray[np.float64]]:
        """Collect histories from already-bound working arrays in scenario order.

        Each logical experiment starts with an independent copy of the error chain.
        The candidate key extends the seed namespace without changing array indices.
        Truth is nominal and broadcast over virtual experiments. The positional
        and time outputs describe the nominal layout and have no experiment axis.
        """
        if num_virtual_exps < 1:
            raise ValueError("num_virtual_exps must be positive.")
        if not required_outputs <= _VIRTUAL_EXP_OUTPUTS:
            raise ValueError(
                "Requested a virtual experiment output that is unsupported."
            )

        histories: dict[tuple[str, str, EExpSimKeys], npt.NDArray[np.float64]] = {}
        if not required_outputs:
            return histories

        measured_outputs = required_outputs & _MEASURED_OUTPUTS

        entropy = _resolve_entropy(seed)
        for scenario_index, (scenario, arrays) in enumerate(scenario_arrays.items()):
            for array_index, (key, template) in enumerate(arrays.items()):
                if key not in sensor_data:
                    continue
                data = sensor_data[key]
                array = copy_sensor_array(template)
                array.set_sensor_data(data)
                outputs: dict[EExpSimKeys, npt.NDArray[np.float64]] = {}

                if measured_outputs:
                    shape = (num_virtual_exps, *array.get_measurement_shape())
                    for output in measured_outputs:
                        outputs[output] = np.empty(shape, dtype=np.float64)

                    experiments = _iter_experiment_arrays(
                        array,
                        entropy,
                        (*candidate_key, scenario_index, array_index),
                        start=0,
                        count=num_virtual_exps,
                    )
                    for index, task in enumerate(experiments):
                        measurement = task.sim_measurements()

                        for output in measured_outputs:
                            match output:
                                case EExpSimKeys.MEASUREMENT:
                                    reading = measurement
                                case EExpSimKeys.SYSTEMATIC_ERROR:
                                    reading = task.get_errors_systematic()
                                case EExpSimKeys.RANDOM_ERROR:
                                    reading = task.get_errors_random()
                                case _:
                                    raise ValueError(
                                        f"Unsupported measured output {output!r}."
                                    )
                            outputs[output][index] = 0.0 if reading is None else reading

                if EExpSimKeys.TRUTH in required_outputs:
                    truth = array.get_truth()
                    outputs[EExpSimKeys.TRUTH] = np.broadcast_to(
                        truth, (num_virtual_exps, *truth.shape)
                    )

                if EExpSimKeys.SENSOR_TIMES in required_outputs:
                    outputs[EExpSimKeys.SENSOR_TIMES] = resolve_sample_times(
                        data, array.get_field()
                    )

                if EExpSimKeys.SENSOR_POSITIONS in required_outputs:
                    if data.positions is None:
                        raise ValueError(f"Sensor array {key!r} requires positions.")
                    outputs[EExpSimKeys.SENSOR_POSITIONS] = data.positions

                for output, values in outputs.items():
                    view = values.view()
                    view.setflags(write=False)
                    histories[scenario, key, output] = view

        return histories

    def get_exp_save_keys(self) -> ExpSimSaveKeys:
        """Gets the experiment simulation data keys.

        Returns
        -------
        ExpSimSaveKeys
            Dataclass containing the keys used to identify output data from the
            simulated experiments.
        """
        return self._save_keys

    def get_sim_dict(self) -> dict[str, SimData]:
        """Gets the dicitionary of simulations to run simulated experiments for.

        Returns
        -------
        dict[str,SimData]
            Dictionary of simulation data objects.
        """
        return self._sim_dict

    def get_sensor_array_dict(self) -> dict[str, ISensorArray]:
        """Gets the sensor array dictionary for this experiment.

        Returns
        -------
        dict[str,ISensorArray]
            Dicitionary of sensor arrays for the simulated experiment.
        """
        return self._sens_dict

    def run_experiments(
        self, num_exp_per_sim: int
    ) -> dict[tuple[str, ...], np.ndarray]:
        """Runs the specified number of virtual experiments over the number of
        input simulation cases and virtual sensor arrays returning the results.

        Parameters
        ----------
        num_exp_per_sim : int
            Number of virtual experiments to perform for each combination of
            input physics simulations and sensor arrays. Must be a non-zero
            positive integer.

        Returns
        -------
        dict[tuple[str,...],np.ndarray]
            Dictionary of virtual experimental data arrays where the key is a
            tuple with form (sim_key,sens_key,data_key). The simulation and
            sensor keys correspond to the input simulation and sensor
            dictionaries and the data key returns a given output from the
            simulation. See the `ExpSimSaveKeys` dataclass for valid data keys.
            The 'measurement 'data arrays returned for simulated experiment
            output have shape=(n_exps,n_sens,n_comps,n_time_steps).

        Raises
        ------
        ExpSimError
            The number of virtual experiments to run is not a positive integer.
        """

        # -----------------------------------------------------------------------
        # Setup by checking and setting the number of experiments
        if num_exp_per_sim <= 0:
            raise ExpSimError(
                "Number of experiments per sim must be a positive integer"
            )

        exp_keys = self._save_keys
        sens_funcs, sens_vars = self._get_output_methods()

        # -----------------------------------------------------------------------
        nominal_positions: dict[str, np.ndarray] = {}
        if exp_keys.sens_pos is not None:
            for sensor_key, sensor_array in self._sens_dict.items():
                positions = sensor_array.get_sensor_data().positions
                if positions is not None:
                    nominal_positions[sensor_key] = positions.copy()

        entropy = _resolve_entropy(self._seed)
        split = self._workers is not None and self._parallel_mode is EExpSimPara.SPLIT
        status = None
        if self._progress:
            num_scenarios = len(self._sim_dict)
            num_arrays = len(self._sens_dict)
            mode = "Serial" if self._workers is None else self._parallel_mode.name
            heading = (
                f"{mode} | {_count_label(num_scenarios, 'scenario')} | "
                f"{_count_label(num_arrays, 'array')} | "
                f"{_count_label(num_exp_per_sim, 'trial')} per pair | "
                f"{_count_label(self._workers or 1, 'worker')}"
            )
            total = num_scenarios * num_arrays
            status = _ExpProgress(
                heading,
                total * num_exp_per_sim if split else total,
                "virtual experiments" if split else "scenario–array pairs",
                min_interval=1.0 if split else 0.0,
            )
        exp_data = self._run_experiment_tasks(
            num_exp_per_sim, sens_funcs, sens_vars, entropy, split=split, status=status
        )

        if exp_keys.sens_pos is not None:
            for sim_key in self._sim_dict:
                for sensor_key, positions in nominal_positions.items():
                    exp_data[(sim_key, sensor_key, exp_keys.sens_pos)] = positions
        if status is not None:
            status.finish()
        return exp_data

    def _get_output_methods(
        self,
    ) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        exp_keys = self._save_keys
        sens_funcs: list[tuple[str, str]] = [
            (exp_keys.meas, "sim_measurements"),
        ]

        if exp_keys.rand is not None:
            sens_funcs.append((exp_keys.rand, "get_errors_random"))

        if exp_keys.sys is not None:
            sens_funcs.append((exp_keys.sys, "get_errors_systematic"))

        if exp_keys.truth is not None:
            sens_funcs.append((exp_keys.truth, "get_truth"))

        sens_vars = []
        if exp_keys.pert_sens_times is not None:
            sens_vars.append((exp_keys.pert_sens_times, "sample_times"))

        if exp_keys.pert_sens_pos is not None:
            sens_vars.append((exp_keys.pert_sens_pos, "positions"))

        return sens_funcs, sens_vars

    def run_layouts(
        self,
        layouts: Mapping[str, Mapping[str, SensorData]],
        *,
        num_exp_per_sim: int,
    ) -> dict[str, dict[tuple[str, ...], np.ndarray]]:
        """Run named layouts in balanced batches of layout–scenario pairs.

        Each pair runs all trials locally, regardless of the parallel mode for
        run_experiments(). Unspecified arrays are omitted from a layout. The
        layout name enters the random seed namespace and keys the returned
        dictionaries, which can be saved individually with save_exp_sim_data().
        """
        if (
            not isinstance(num_exp_per_sim, Integral)
            or isinstance(num_exp_per_sim, bool)
            or num_exp_per_sim < 1
        ):
            raise ExpSimError(
                "Number of experiments per sim must be a positive integer"
            )
        entropy = _resolve_entropy(self._seed)
        sens_funcs, sens_vars = self._get_output_methods()
        pairs: list[_LayoutScenario] = []
        results: dict[str, dict[tuple[str, ...], np.ndarray]] = {
            name: {} for name in layouts
        }
        for name, layout in layouts.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Layout names must be nonempty strings.")
            if unknown := layout.keys() - self._sens_dict.keys():
                raise ValueError(
                    f"Layout {name!r} contains unknown arrays {unknown!r}."
                )
            digest = blake2b(name.encode(), digest_size=16).digest()
            layout_key = tuple(int(word) for word in np.frombuffer(digest, dtype="<u4"))
            arrays = []
            for array_index, (key, template) in enumerate(self._sens_dict.items()):
                if key in layout:
                    array = copy_sensor_array(template)
                    array.set_sensor_data(layout[key])
                    arrays.append((array_index, key, array))
            for scenario_index, (sim_key, sim_data) in enumerate(
                self._sim_dict.items()
            ):
                tasks = [
                    _ExperimentBatch(
                        sim_key, key, sim_data, array, sens_funcs, sens_vars,
                        entropy, scenario_index, index, 0, num_exp_per_sim, layout_key,
                    )
                    for index, key, array in arrays
                ]
                if tasks:
                    pairs.append(_LayoutScenario(name, self._save_keys, tasks))

        parallel = self._workers is not None and len(pairs) >= 2
        workers = min(self._workers or 1, len(pairs)) if parallel else 1
        status = None
        if self._progress:
            heading = (
                f"Layout comparison | {_count_label(len(layouts), 'layout')} | "
                f"{_count_label(len(self._sim_dict), 'scenario')} | "
                f"{_count_label(num_exp_per_sim, 'trial')} per pair | "
                f"{_count_label(workers, 'worker')}"
            )
            status = _ExpProgress(
                heading,
                len(pairs),
                "layout–scenario pairs",
                num_batches=workers if parallel else None,
            )
        if not parallel:
            outputs = map(_run_layout_scenario, pairs)
            for name, output in outputs:
                results[name].update(output)
                if status is not None:
                    status.advance()
        else:
            with Pool(workers) as pool:
                for name, output in _map_balanced(
                    pool,
                    workers,
                    _run_layout_scenario,
                    pairs,
                    on_chunk=None if status is None else status.advance,
                ):
                    results[name].update(output)
        if status is not None:
            status.finish()
        return results

    def _run_experiment_tasks(
        self,
        num_exp: int,
        sens_funcs: list[tuple[str, str]],
        sens_vars: list[tuple[str, str]],
        entropy: int,
        *,
        split: bool,
        status: _ExpProgress | None,
    ) -> dict[tuple[str, str, str], np.ndarray]:
        workers = self._workers
        exp_data: dict[tuple[str, str, str], np.ndarray] = {}
        tasks: list[_ExperimentBatch] = []
        for scenario_index, (sim_key, sim_data) in enumerate(self._sim_dict.items()):
            for array_index, (sensor_key, array) in enumerate(self._sens_dict.items()):
                exp_data[sim_key, sensor_key, self._save_keys.sens_times] = (
                    _get_sim_sample_times(array, sim_data)
                )
                batch_size = 1 if split else num_exp
                for start in range(0, num_exp, batch_size):
                    tasks.append(
                        _ExperimentBatch(
                            sim_key,
                            sensor_key,
                            sim_data,
                            array,
                            sens_funcs,
                            sens_vars,
                            entropy,
                            scenario_index,
                            array_index,
                            start,
                            batch_size,
                        )
                    )

        if workers is None:
            for task in tasks:
                exp_data.update(_run_batch(task))
                if status is not None:
                    status.advance()
            return exp_data

        with Pool(workers) as pool:
            for task, batch in zip(tasks, pool.imap(_run_batch, tasks), strict=True):
                for key, values in batch.items():
                    if not split:
                        exp_data[key] = values
                        continue
                    if key not in exp_data:
                        exp_data[key] = np.full(
                            (num_exp, *values.shape[1:]), np.nan, dtype=np.float64
                        )
                    exp_data[key][task.start] = values[0]
                if status is not None:
                    status.advance()
        return exp_data


def _get_sim_sample_times(sens_array: ISensorArray, sim_data: SimData) -> np.ndarray:
    times = sens_array.get_sensor_data().sample_times
    if times is None:
        times = sim_data.time
    if times is None:
        raise ValueError("A scenario needs default or configured sample times.")

    return times


def _validate_workers(workers: int | None) -> None:
    if workers is not None and (
        not isinstance(workers, Integral) or isinstance(workers, bool) or workers < 1
    ):
        raise ValueError("workers must be a positive integer or None.")


def _count_label(count: int, noun: str) -> str:
    return f"{count:,} {noun}" if count == 1 else f"{count:,} {noun}s"


_Work = TypeVar("_Work")
_Output = TypeVar("_Output")


def _run_chunk(
    work: tuple[Callable[[_Work], _Output], Sequence[_Work]],
) -> list[_Output]:
    evaluate, chunk = work
    return [evaluate(item) for item in chunk]


def _map_balanced(
    pool: Pool,
    workers: int,
    evaluate: Callable[[_Work], _Output],
    items: Sequence[_Work],
    *,
    on_chunk: Callable[[int], None] | None = None,
) -> Iterator[_Output]:
    """Submit one contiguous chunk per active worker and preserve input order."""
    count = min(workers, len(items))
    if not count:
        return
    size, extra = divmod(len(items), count)
    chunks = []
    start = 0
    for index in range(count):
        stop = start + size + (index < extra)
        chunks.append((evaluate, items[start:stop]))
        start = stop
    for output in pool.imap(_run_chunk, chunks, chunksize=1):
        yield from output
        if on_chunk is not None:
            on_chunk(len(output))


def _resolve_entropy(seed: int | None) -> int:
    if seed is not None and (
        not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0
    ):
        raise ValueError("seed must be a nonnegative integer.")
    if seed is not None:
        return int(seed)
    entropy = np.random.SeedSequence().entropy
    assert isinstance(entropy, int)
    return entropy


def _derive_task_seed(entropy: int, spawn_key: tuple[int, ...]) -> int:
    sequence = np.random.SeedSequence(entropy, spawn_key=spawn_key)
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def _iter_experiment_arrays(
    source: ISensorArray,
    entropy: int,
    task_prefix: tuple[int, ...],
    *,
    start: int,
    count: int,
) -> Iterator[ISensorArray]:
    """Isolate error state per trial and keep the point-array truth cache."""
    integrator = source.get_error_integrator()
    if type(source) is not SensorsPoint:
        for index in range(start, start + count):
            seed = (
                None
                if integrator is None
                else _derive_task_seed(entropy, (*task_prefix, index))
            )
            yield copy_sensor_array(source, seed=seed)
        return

    sensor_data = source.get_sensor_data()
    field = source.get_field()
    working = source.new_unrun(sensor_data=sensor_data, field=field)
    shape = working.get_measurement_shape()
    for index in range(start, start + count):
        if integrator is not None:
            trial_errors = _copy_error_integrator(
                integrator,
                sensor_data=sensor_data,
                measurement_shape=shape,
                field_memo={id(field): field},
            )
            trial_errors.reseed_error_chain(
                _derive_task_seed(entropy, (*task_prefix, index))
            )
            working.set_error_integrator(trial_errors)
        yield working


@dataclass(slots=True)
class _ExperimentBatch:
    sim_key: str
    sensor_key: str
    sim_data: SimData
    array: ISensorArray
    sens_funcs: list[tuple[str, str]]
    sens_vars: list[tuple[str, str]]
    entropy: int
    scenario_index: int
    array_index: int
    start: int
    count: int
    candidate_key: tuple[int, ...] = ()


@dataclass(slots=True)
class _LayoutScenario:
    name: str
    save_keys: ExpSimSaveKeys
    tasks: list[_ExperimentBatch]


def _run_layout_scenario(
    pair: _LayoutScenario,
) -> tuple[str, dict[tuple[str, ...], np.ndarray]]:
    outputs: dict[tuple[str, ...], np.ndarray] = {}
    for task in pair.tasks:
        outputs[task.sim_key, task.sensor_key, pair.save_keys.sens_times] = (
            _get_sim_sample_times(task.array, task.sim_data)
        )
        outputs.update(_run_batch(task))
        if pair.save_keys.sens_pos is not None:
            positions = task.array.get_sensor_data().positions
            if positions is not None:
                outputs[task.sim_key, task.sensor_key, pair.save_keys.sens_pos] = (
                    positions.copy()
                )
    return pair.name, outputs


def _run_batch(task: _ExperimentBatch) -> dict[tuple[str, str, str], np.ndarray]:
    field = task.array.get_field()
    sampler = _build_scenario_sampler(task.sim_data, field)
    template = copy_sensor_array(task.array, sampler=sampler)
    shape = template.get_measurement_shape()
    outputs: dict[tuple[str, str, str], np.ndarray] = {
        (task.sim_key, task.sensor_key, key): np.empty((task.count, *shape))
        for key, _ in task.sens_funcs
    }
    experiments = _iter_experiment_arrays(
        template,
        task.entropy,
        (*task.candidate_key, task.scenario_index, task.array_index),
        start=task.start,
        count=task.count,
    )
    for offset, array in enumerate(experiments):
        for key, method in task.sens_funcs:
            values = getattr(array, method)()
            outputs[task.sim_key, task.sensor_key, key][offset] = (
                0.0 if values is None else values
            )

        integrator = array.get_error_integrator()
        perturbed = (
            array.get_sensor_data()
            if integrator is None
            else integrator.get_sens_data_accumulated()
        )
        for key, attribute in task.sens_vars:
            values = getattr(perturbed, attribute)
            if values is None:
                continue
            output_key = (task.sim_key, task.sensor_key, key)
            if output_key not in outputs:
                outputs[output_key] = np.full((task.count, *values.shape), np.nan)
            outputs[output_key][offset] = values
    return outputs
