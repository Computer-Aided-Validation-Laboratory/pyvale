# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import enum
from abc import ABC, abstractmethod
from typing import ClassVar
import numpy as np
from pyvale.sensorsim.sensordata import SensorData


class EErrType(enum.Enum):
    SYSTEMATIC = enum.auto()
    RANDOM = enum.auto()


class EErrDep(enum.Enum):
    INDEPENDENT = enum.auto()
    DEPENDENT = enum.auto()


class IErrSimulator(ABC):
    # Opt in only for errors that leave positions, times and angles unchanged.
    supports_channel_scoping: ClassVar[bool] = False

    @abstractmethod
    def get_error_type(self) -> EErrType:
        ...

    @abstractmethod
    def get_error_dep(self) -> EErrDep:
        ...

    @abstractmethod
    def set_error_dep(self, dependence: EErrDep) -> None:
        ...

    @abstractmethod
    def reseed(self,seed: int | None = None) -> None:
        ...


    @abstractmethod
    def sim_errs(self,
                  err_basis: np.ndarray,
                  sens_data: SensorData,
                  ) -> tuple[np.ndarray, SensorData]:
        ...
