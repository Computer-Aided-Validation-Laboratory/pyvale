# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from pyvale.sensorsim.errorsimulator import EErrDep, EErrType, IErrSimulator
from pyvale.sensorsim.errorsysfield import ErrSysField
from pyvale.sensorsim.sensorchannels import ChannelSelector
from pyvale.sensorsim.sensordata import SensorData


@dataclass(slots=True, kw_only=True, frozen=True)
class ErrOnChannels:
    channels: tuple[ChannelSelector, ...]
    errors: tuple[IErrSimulator, ...]


@dataclass(slots=True)
class ErrIntOpts:
    force_dependence: EErrDep | None = None

    store_all_errs: bool = False


class ErrIntegrator:
    __slots__ = (
        "_channel_groups",
        "_channel_indices",
        "_channel_keys",
        "_entries",
        "_err_chain",
        "_err_int_opts",
        "_errs_by_chain",
        "_errs_random",
        "_errs_systematic",
        "_errs_total",
        "_sens_data_accumulated",
        "_sens_data_by_chain",
        "_sens_data_initial",
    )

    def __init__(
        self,
        err_chain: list[IErrSimulator | ErrOnChannels],
        sensor_data_initial: SensorData,
        meas_shape: tuple[int, int, int],
        err_int_opts: ErrIntOpts | None = None,
        *,
        channel_keys: tuple[str, ...] = (),
        channel_groups: Mapping[ChannelSelector, tuple[str, ...]] | None = None,
    ) -> None:
        if err_int_opts is None:
            self._err_int_opts = ErrIntOpts()
        else:
            self._err_int_opts = err_int_opts

        self._channel_keys = channel_keys
        self._channel_groups = {} if channel_groups is None else dict(channel_groups)
        self.set_error_chain(err_chain)
        self.set_sensor_data(sensor_data_initial, measurement_shape=meas_shape)

    def set_sensor_data(
        self, sensor_data: SensorData, *, measurement_shape: tuple[int, int, int]
    ) -> None:
        initial_data = copy.deepcopy(sensor_data)
        accumulated_data = copy.deepcopy(sensor_data)
        systematic_errors = np.zeros(measurement_shape)
        random_errors = np.zeros(measurement_shape)
        total_errors = np.zeros(measurement_shape)

        errors_by_chain = None
        if self._err_int_opts.store_all_errs:
            chain_shape = (len(self._err_chain), *measurement_shape)
            errors_by_chain = np.zeros(chain_shape)

        self._sens_data_initial = initial_data
        self._sens_data_accumulated = accumulated_data
        self._errs_by_chain = errors_by_chain
        self._sens_data_by_chain = [] if errors_by_chain is not None else None
        self._errs_systematic = systematic_errors
        self._errs_random = random_errors
        self._errs_total = total_errors

    def reseed_error_chain(self, seed: int | None = None) -> None:
        seed_sequence = np.random.SeedSequence(seed)
        for error, child in zip(
            self._err_chain, seed_sequence.spawn(len(self._err_chain))
        ):
            error.reseed(int(child.generate_state(1, dtype=np.uint64)[0]))

    def set_error_chain(self, err_chain: list[IErrSimulator | ErrOnChannels]) -> None:
        errors: list[IErrSimulator] = []
        indices: list[np.ndarray | None] = []
        for entry in err_chain:
            if not isinstance(entry, ErrOnChannels):
                errors.append(entry)
                indices.append(None)
                continue

            if not entry.channels or not entry.errors:
                raise ValueError(
                    "ErrOnChannels requires channels and at least one error."
                )
            selected: list[int] = []
            for channel in entry.channels:
                if isinstance(channel, str):
                    keys = (channel,)
                else:
                    keys = self._channel_groups.get(channel, ())
                if not keys or any(key not in self._channel_keys for key in keys):
                    raise ValueError(f"Unknown reported channel {channel!r}.")
                selected.extend(self._channel_keys.index(key) for key in keys)
            if len(set(selected)) != len(selected):
                raise ValueError("ErrOnChannels cannot select the same channel twice.")

            channel_indices = np.array(selected, dtype=np.intp)
            for error in entry.errors:
                if (
                    not isinstance(error, IErrSimulator)
                    or not error.supports_channel_scoping
                ):
                    raise ValueError("ErrOnChannels only accepts reading-only errors.")
                errors.append(error)
                indices.append(channel_indices)

        self._entries = tuple(err_chain)
        self._err_chain = errors
        self._channel_indices = indices

        if self._err_int_opts.force_dependence is not None:
            for ee in self._err_chain:
                ee.set_error_dep(self._err_int_opts.force_dependence)

    def calc_errors_from_chain(
        self,
        truth: np.ndarray,
        *,
        project_channels: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        # Restart acquisition perturbations from nominal for each realisation.
        self._sens_data_accumulated = copy.deepcopy(self._sens_data_initial)
        self._errs_total = np.zeros_like(truth)
        self._errs_systematic = np.zeros_like(truth)
        self._errs_random = np.zeros_like(truth)
        store_all = self._err_int_opts.store_all_errs
        errors_by_chain = (
            np.zeros((len(self._err_chain), *truth.shape)) if store_all else None
        )
        sensor_data_by_chain: list[SensorData] | None = [] if store_all else None

        for index, (error, channels) in enumerate(
            zip(self._err_chain, self._channel_indices, strict=True)
        ):
            dependent = error.get_error_dep() is EErrDep.DEPENDENT
            state = (
                self._sens_data_accumulated if dependent else self._sens_data_initial
            )
            if channels is not None:
                basis = truth[:, channels, :]
                if dependent:
                    basis = basis + self._errs_total[:, channels, :]
                # Reading-only errors cannot change the array's acquisition state.
                delta, _ = error.sim_errs(basis, copy.deepcopy(state))
                if delta.shape != basis.shape:
                    raise ValueError(
                        "A scoped error must return the selected measurement shape."
                    )
                updated = state
            else:
                basis = truth + self._errs_total if dependent else truth
                if project_channels is not None and isinstance(error, ErrSysField):
                    delta, updated = error.sim_errs(
                        basis, state, project_channels=project_channels
                    )
                else:
                    delta, updated = error.sim_errs(basis, state)
                if dependent:
                    self._sens_data_accumulated = copy.deepcopy(updated)

            systematic = error.get_error_type() is EErrType.SYSTEMATIC
            error_sum = self._errs_systematic if systematic else self._errs_random
            if channels is None:
                # Preserve NumPy promotion for custom error models with wider dtypes.
                if np.result_type(error_sum, delta) == error_sum.dtype:
                    error_sum += delta
                else:
                    error_sum = error_sum + delta
                if systematic:
                    self._errs_systematic = error_sum
                else:
                    self._errs_random = error_sum
                if np.result_type(self._errs_total, delta) == self._errs_total.dtype:
                    self._errs_total += delta
                else:
                    self._errs_total = self._errs_total + delta
            else:
                error_sum[:, channels, :] += delta
                self._errs_total[:, channels, :] += delta

            if errors_by_chain is not None:
                selection = slice(None) if channels is None else channels
                errors_by_chain[index][:, selection, :] = delta
                assert sensor_data_by_chain is not None
                sensor_data_by_chain.append(updated)

        self._errs_by_chain = errors_by_chain
        self._sens_data_by_chain = sensor_data_by_chain
        return self._errs_total

    def get_errs_by_chain(self) -> np.ndarray | None:
        return self._errs_by_chain

    def get_sens_data_by_chain(self) -> list[SensorData] | None:
        return self._sens_data_by_chain

    def get_sens_data_accumulated(self) -> SensorData:
        return self._sens_data_accumulated

    def get_errs_systematic(self) -> np.ndarray:
        return self._errs_systematic

    def get_errs_random(self) -> np.ndarray:
        return self._errs_random

    def get_errs_total(self) -> np.ndarray:
        return self._errs_total


def _copy_error_integrator(
    integrator: ErrIntegrator,
    *,
    sensor_data: SensorData,
    measurement_shape: tuple[int, int, int],
    field_memo: Mapping[int, object],
) -> ErrIntegrator:
    memo = dict(field_memo)
    for error in integrator._err_chain:
        if isinstance(error, ErrSysField):
            field = error.get_field()
            memo.setdefault(id(field), field)

    chain = copy.deepcopy(list(integrator._entries), memo)
    options = copy.deepcopy(integrator._err_int_opts)

    return ErrIntegrator(
        chain,
        sensor_data,
        measurement_shape,
        options,
        channel_keys=integrator._channel_keys,
        channel_groups=integrator._channel_groups,
    )
