# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import numpy as np

from pyvale.sensorsim.errorsimulator import EErrDep, EErrType, IErrSimulator
from pyvale.sensorsim.generatorsrandom import IGenRandom
from pyvale.sensorsim.sensordata import SensorData


class ErrRandGen(IErrSimulator):
    supports_channel_scoping = True

    __slots__ = ("_err_dep", "_generator")

    def __init__(
        self, generator: IGenRandom, err_dep: EErrDep = EErrDep.INDEPENDENT
    ) -> None:
        self._generator = generator
        self._err_dep = err_dep

    def get_error_dep(self) -> EErrDep:
        return self._err_dep

    def set_error_dep(self, dependence: EErrDep) -> None:
        self._err_dep = dependence

    def get_error_type(self) -> EErrType:
        return EErrType.RANDOM

    def reseed(self, seed: int | None = None) -> None:
        self._generator.reseed(seed)

    def sim_errs(
        self,
        err_basis: np.ndarray,
        sens_data: SensorData,
    ) -> tuple[np.ndarray, SensorData]:
        rand_errs = self._generator.generate(shape=err_basis.shape)

        return (rand_errs, sens_data)


class ErrRandGenPercent(IErrSimulator):
    supports_channel_scoping = True

    __slots__ = ("_err_dep", "_generator")

    def __init__(
        self, generator: IGenRandom, err_dep: EErrDep = EErrDep.INDEPENDENT
    ) -> None:
        self._generator = generator
        self._err_dep = err_dep

    def get_error_dep(self) -> EErrDep:
        return self._err_dep

    def set_error_dep(self, dependence: EErrDep) -> None:
        self._err_dep = dependence

    def get_error_type(self) -> EErrType:
        return EErrType.RANDOM

    def reseed(self, seed: int | None = None) -> None:
        self._generator.reseed(seed)

    def sim_errs(
        self,
        err_basis: np.ndarray,
        sens_data: SensorData,
    ) -> tuple[np.ndarray, SensorData]:
        rand_errs = err_basis * self._generator.generate(shape=err_basis.shape) / 100.0

        return (rand_errs, sens_data)
