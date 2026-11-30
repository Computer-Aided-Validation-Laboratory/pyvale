# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import numpy as np

from pyvale.sensorsim.errorsimulator import EErrDep, EErrType, IErrSimulator
from pyvale.sensorsim.generatorsrandom import IGenRandom
from pyvale.sensorsim.sensordata import SensorData


class ErrSysOffset(IErrSimulator):
    supports_channel_scoping = True

    __slots__ = ("_err_dep", "_offset")

    def __init__(self, offset: float, err_dep: EErrDep = EErrDep.INDEPENDENT) -> None:
        self._offset = offset
        self._err_dep = err_dep

    def get_error_dep(self) -> EErrDep:
        return self._err_dep

    def set_error_dep(self, dependence: EErrDep) -> None:
        self._err_dep = dependence

    def get_error_type(self) -> EErrType:
        return EErrType.SYSTEMATIC

    def reseed(self, seed: int | None = None) -> None:
        pass

    def sim_errs(
        self,
        err_basis: np.ndarray,
        sens_data: SensorData,
    ) -> tuple[np.ndarray, SensorData]:
        return (self._offset * np.ones(shape=err_basis.shape), sens_data)


class ErrSysOffsetPercent(IErrSimulator):
    supports_channel_scoping = True

    __slots__ = ("_err_dep", "_offset_percent")

    def __init__(
        self, offset_percent: float, err_dep: EErrDep = EErrDep.INDEPENDENT
    ) -> None:
        self._offset_percent = offset_percent
        self._err_dep = err_dep

    def get_error_dep(self) -> EErrDep:
        return self._err_dep

    def set_error_dep(self, dependence: EErrDep) -> None:
        self._err_dep = dependence

    def get_error_type(self) -> EErrType:
        return EErrType.SYSTEMATIC

    def reseed(self, seed: int | None = None) -> None:
        pass

    def sim_errs(
        self,
        err_basis: np.ndarray,
        sens_data: SensorData,
    ) -> tuple[np.ndarray, SensorData]:
        return (
            self._offset_percent / 100 * err_basis * np.ones(shape=err_basis.shape),
            sens_data,
        )


class ErrSysGen(IErrSimulator):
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
        return EErrType.SYSTEMATIC

    def reseed(self, seed: int | None = None) -> None:
        self._generator.reseed(seed)

    def sim_errs(
        self,
        err_basis: np.ndarray,
        sens_data: SensorData,
    ) -> tuple[np.ndarray, SensorData]:
        # One systematic offset per (sensor, channel), shared across time.
        offset = self._generator.generate(shape=(*err_basis.shape[:-1], 1))
        return np.broadcast_to(offset, err_basis.shape).copy(), sens_data


class ErrSysGenPercent(IErrSimulator):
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
        return EErrType.SYSTEMATIC

    def reseed(self, seed: int | None = None) -> None:
        self._generator.reseed(seed)

    def sim_errs(
        self,
        err_basis: np.ndarray,
        sens_data: SensorData,
    ) -> tuple[np.ndarray, SensorData]:
        percent = self._generator.generate(shape=(*err_basis.shape[:-1], 1))
        return err_basis * (percent / 100.0), sens_data
