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
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from multiprocessing.pool import Pool
from numbers import Integral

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


@dataclass(slots=True)
class ExpSimOpts:
    """Experiment simulation options dataclass specifying options for what data
    arrays to store in the data dictionary and options for parallelisation of
    the simulated experiments.
    """

    workers: int | None = None
    """Number of workers when running simulations in parallel. Defaults to None.
    If None then simulations are run sequentially without multi-processing.
    """

    para: EExpSimPara = EExpSimPara.ALL
    """Options for running 'ALL' N simulations per worker or 'SPLIT' N
    simulations across workers. 'ALL' is most efficient for point sensors and
    'SPLIT' should be used for computationally heavy single simulations.
    """

    seed: int | None = None
    """Master seed for logical experiments. None draws fresh entropy per run."""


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


class ExperimentSimulator:
    """An experiment simulator for running Monte-Carlo simulation by applying a
    dictionary of sensor arrays to a dictionary of simulations over a given
    number of user defined experiments.
    """

    __slots__ = ("_exp_sim_opts", "_save_keys", "_sens_dict", "_sim_dict")

    def __init__(
        self,
        sim_dict: dict[str, SimData],
        sensor_arrays: dict[str, ISensorArray],
        exp_sim_opts: ExpSimOpts | None = None,
        exp_save_keys: ExpSimSaveKeys | None = None,
    ) -> None:
        """
        Parameters
        ----------
        sim_dict : dict[str,SimData]
            The simulations
        sensor_arrays : dict[str,ISensorArray]
            The sensor arrays that will be applied to each simulation to
            generate the virtual experiment data.

        """

        self._sim_dict = sim_dict
        self._sens_dict = sensor_arrays

        if exp_sim_opts is None:
            self._exp_sim_opts = ExpSimOpts()
        else:
            self._exp_sim_opts = exp_sim_opts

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

        # -----------------------------------------------------------------------
        # Build function call list and associated keys for the simulation
        # NOTE: avoids if/else in the hot loop and only calls the required
        # functions using a loop over the list and getattr() on the sens_array
        # or perturbed sens_data objects.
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

        # -----------------------------------------------------------------------
        nominal_positions: dict[str, np.ndarray] = {}
        if exp_keys.sens_pos is not None:
            for sensor_key, sensor_array in self._sens_dict.items():
                positions = sensor_array.get_sensor_data().positions
                if positions is not None:
                    nominal_positions[sensor_key] = positions.copy()

        entropy = _resolve_entropy(self._exp_sim_opts.seed)
        exp_data = self._run_experiment_tasks(
            num_exp_per_sim, sens_funcs, sens_vars, entropy
        )

        if exp_keys.sens_pos is not None:
            for sim_key in self._sim_dict:
                for sensor_key, positions in nominal_positions.items():
                    exp_data[(sim_key, sensor_key, exp_keys.sens_pos)] = positions
        return exp_data

    def _run_experiment_tasks(
        self,
        num_exp: int,
        sens_funcs: list[tuple[str, str]],
        sens_vars: list[tuple[str, str]],
        entropy: int,
    ) -> dict[tuple[str, str, str], np.ndarray]:
        workers = self._exp_sim_opts.workers
        if workers is not None and workers < 1:
            raise ValueError("workers must be positive.")
        split = workers is not None and self._exp_sim_opts.para is EExpSimPara.SPLIT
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
        return exp_data


def _get_sim_sample_times(sens_array: ISensorArray, sim_data: SimData) -> np.ndarray:
    times = sens_array.get_sensor_data().sample_times
    if times is None:
        times = sim_data.time
    if times is None:
        raise ValueError("A scenario needs default or configured sample times.")

    return times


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
        (task.scenario_index, task.array_index),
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
