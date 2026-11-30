# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from abc import ABC, abstractmethod

import numpy as np


class IDriftCalculator(ABC):
    @abstractmethod
    def calc_drift(self, drift_var: np.ndarray) -> np.ndarray:
        pass


class DriftConstant(IDriftCalculator):
    __slots__ = ("_offset",)

    def __init__(self, offset: float) -> None:
        self._offset = offset

    def calc_drift(self, drift_var: np.ndarray) -> np.ndarray:
        return self._offset * np.ones_like(drift_var)


class DriftLinear(IDriftCalculator):
    __slots__ = ("_offset", "_slope")

    def __init__(self, slope: float, offset: float = 0.0) -> None:
        self._slope = slope
        self._offset = offset

    def calc_drift(self, drift_var: np.ndarray) -> np.ndarray:
        return self._slope * drift_var + self._offset


class DriftPolynomial(IDriftCalculator):
    __slots__ = ("_coeffs",)

    def __init__(self, coeffs: np.ndarray) -> None:
        self._coeffs = coeffs

    def calc_drift(self, drift_var: np.ndarray) -> np.ndarray:
        poly = np.zeros_like(drift_var)
        for ii, cc in enumerate(self._coeffs):
            poly += cc * drift_var**ii

        return poly
