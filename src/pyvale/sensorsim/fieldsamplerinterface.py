# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Interfaces for sampling physical fields in world coordinates."""

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.interpolate import PchipInterpolator, make_interp_spline

from pyvale.sensorsim.enums import ETimeInterp

FieldFunc = Callable[
    [npt.NDArray[np.float64], npt.NDArray[np.float64]],
    npt.NDArray[np.float64],
]


class IFieldSampler(ABC):
    """Sample a field at XYZ points and times, in world coordinates."""

    @abstractmethod
    def get_time_steps(self) -> npt.NDArray[np.float64]:
        """Return the default sampling times."""

    @abstractmethod
    def get_num_components(self) -> int:
        """Return the size of the sampler's component axis."""

    @abstractmethod
    def sample(
        self,
        points: npt.NDArray[np.float64],
        times: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Return values shaped (point, component, time)."""


def interp_to_sample_time(
    sample_at_sim_time: npt.NDArray[np.float64],
    sim_time_steps: npt.NDArray[np.float64],
    sample_times: npt.NDArray[np.float64],
    *,
    method: ETimeInterp = ETimeInterp.LINEAR,
) -> npt.NDArray[np.float64]:
    """Interpolate the last axis from simulation times to requested times.

    Values have shape (point, component, time). Requests at native times
    return the original value. Out-of-range requests use the nearest endpoint.
    PCHIP and cubic B-splines leave incomplete traces as NaN between knots.
    """
    if not isinstance(method, ETimeInterp):
        raise TypeError("method must be an ETimeInterp member.")
    if (
        sim_time_steps.ndim != 1
        or not sim_time_steps.size
        or not np.all(np.isfinite(sim_time_steps))
        or np.any(sim_time_steps[1:] <= sim_time_steps[:-1])
    ):
        raise ValueError(
            "Simulation time steps must be finite and strictly increasing."
        )
    if sample_times.ndim != 1:
        raise ValueError("Sample times must be one-dimensional.")
    if sample_at_sim_time.ndim != 3 or sample_at_sim_time.shape[-1] != len(
        sim_time_steps
    ):
        raise ValueError("Expected values shaped (point, component, simulation time).")

    requested = np.clip(sample_times, sim_time_steps[0], sim_time_steps[-1])
    native_indices = np.searchsorted(sim_time_steps, requested)
    native_indices = native_indices.clip(0, len(sim_time_steps) - 1)
    native = requested == sim_time_steps[native_indices]

    if np.all(native):
        return sample_at_sim_time[..., native_indices]

    output_shape = (*sample_at_sim_time.shape[:2], len(requested))
    sampled = np.full(output_shape, np.nan, dtype=np.float64)
    between = np.isfinite(requested) & ~native
    between_times = requested[between]

    if between_times.size:
        if method is ETimeInterp.LINEAR:

            def interp_trace(trace: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
                return np.interp(between_times, sim_time_steps, trace)

            if sample_at_sim_time.size:
                sampled[..., between] = np.apply_along_axis(
                    interp_trace, -1, sample_at_sim_time
                )

        else:
            if method is ETimeInterp.CUBIC_BSPLINE and len(sim_time_steps) < 4:
                raise ValueError(
                    "Cubic B-spline interpolation requires at least four time steps."
                )

            valid_traces = np.all(np.isfinite(sample_at_sim_time), axis=-1)
            if np.any(valid_traces):
                values = sample_at_sim_time[valid_traces]
                if method is ETimeInterp.PCHIP:
                    fit = PchipInterpolator(sim_time_steps, values, axis=-1)
                else:
                    fit = make_interp_spline(sim_time_steps, values, k=3, axis=-1)

                point_indices, component_indices = np.nonzero(valid_traces)
                time_indices = np.flatnonzero(between)
                sampled[
                    point_indices[:, None], component_indices[:, None], time_indices
                ] = fit(between_times)

    sampled[..., native] = sample_at_sim_time[..., native_indices[native]]
    return sampled
