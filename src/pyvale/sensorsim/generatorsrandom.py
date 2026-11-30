# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from abc import ABC, abstractmethod

import numpy as np


class IGenRandom(ABC):
    @abstractmethod
    def reseed(self, seed: int | None = None) -> None:

        pass

    @abstractmethod
    def generate(self, shape: tuple[int, ...]) -> np.ndarray:
        pass


class GenNormal(IGenRandom):
    __slots__ = ("_mean", "_rng", "_std")

    def __init__(
        self, std: float = 1.0, mean: float = 0.0, seed: int | None = None
    ) -> None:
        self._std = std
        self._mean = mean
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, ...]) -> np.ndarray:
        return self._rng.normal(loc=self._mean, scale=self._std, size=shape)


class GenLogNormal(IGenRandom):
    __slots__ = ("_mean", "_rng", "_std")

    def __init__(
        self, std: float = 1.0, mean: float = 0.0, seed: int | None = None
    ) -> None:
        self._std = std
        self._mean = mean
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, ...]) -> np.ndarray:
        return self._rng.lognormal(mean=self._mean, sigma=self._std, size=shape)


class GenUniform(IGenRandom):
    __slots__ = ("_high", "_low", "_rng")

    def __init__(
        self, low: float = -1.0, high: float = 1.0, seed: int | None = None
    ) -> None:

        self._low = low
        self._high = high
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, ...]) -> np.ndarray:
        return self._rng.uniform(low=self._low, high=self._high, size=shape)


class GenExponential(IGenRandom):
    __slots__ = ("_rng", "_scale")

    def __init__(self, scale: float = 1.0, seed: int | None = None) -> None:
        self._scale = np.abs(scale)
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, ...]) -> np.ndarray:
        return self._rng.exponential(scale=self._scale, size=shape)


class GenChiSquare(IGenRandom):
    __slots__ = ("_dofs", "_rng")

    def __init__(self, dofs: float, seed: int | None = None) -> None:
        self._dofs = np.abs(dofs)
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, ...]) -> np.ndarray:
        return self._rng.chisquare(df=self._dofs, size=shape)


class GenDirichlet(IGenRandom):
    __slots__ = ("_alpha", "_rng")

    def __init__(self, alpha: float, seed: int | None = None) -> None:
        self._alpha = alpha
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, ...]) -> np.ndarray:
        return self._rng.dirichlet(alpha=self._alpha, size=shape)


class GenF(IGenRandom):
    __slots__ = ("_denominator_dofs", "_numerator_dofs", "_rng")

    def __init__(
        self, numerator_dofs: float, denominator_dofs: float, *, seed: int | None = None
    ) -> None:
        if not np.isfinite(numerator_dofs) or numerator_dofs <= 0:
            raise ValueError(
                "Numerator degrees of freedom must be finite and positive."
            )
        if not np.isfinite(denominator_dofs) or denominator_dofs <= 0:
            raise ValueError(
                "Denominator degrees of freedom must be finite and positive."
            )
        self._numerator_dofs = numerator_dofs
        self._denominator_dofs = denominator_dofs
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, ...]) -> np.ndarray:
        return self._rng.f(
            dfnum=self._numerator_dofs, dfden=self._denominator_dofs, size=shape
        )


class GenGamma(IGenRandom):
    __slots__ = ("_rng", "_scale", "_shape")

    def __init__(
        self, shape: float, scale: float = 1.0, *, seed: int | None = None
    ) -> None:
        if not np.isfinite(shape) or shape <= 0:
            raise ValueError("Gamma shape must be finite and positive.")
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Gamma scale must be finite and positive.")
        self._shape = shape
        self._scale = scale
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, ...]) -> np.ndarray:
        return self._rng.gamma(shape=self._shape, scale=self._scale, size=shape)


class GenStandardT(IGenRandom):
    __slots__ = ("_dofs", "_rng")

    def __init__(self, dofs: float, seed: int | None = None) -> None:
        self._dofs = np.abs(dofs)
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, ...]) -> np.ndarray:
        return self._rng.standard_t(df=self._dofs, size=shape)


class GenBeta(IGenRandom):
    __slots__ = ("_a", "_b", "_rng")

    def __init__(self, a: float, b: float, seed: int | None = None) -> None:
        self._a = np.abs(a)
        self._b = np.abs(b)
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, ...]) -> np.ndarray:
        return self._rng.beta(a=self._a, b=self._b, size=shape)


class GenTriangular(IGenRandom):
    __slots__ = ("_left", "_mode", "_right", "_rng")

    def __init__(
        self,
        left: float = -1.0,
        mode: float = 0.0,
        right: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self._left = left
        self._mode = mode
        self._right = right

        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, ...]) -> np.ndarray:
        return self._rng.triangular(
            left=self._left, mode=self._mode, right=self._right, size=shape
        )
