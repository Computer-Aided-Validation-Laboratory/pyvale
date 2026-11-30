# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import numpy as np
from scipy.interpolate import LinearNDInterpolator

import pyvale.geomops as _geom
from pyvale.dataio.simdata import SimData
from pyvale.sensorsim.enums import ETimeInterp
from pyvale.sensorsim.fieldsamplerinterface import IFieldSampler, interp_to_sample_time


class FieldInterpPoints(IFieldSampler):
    __slots__ = (
        "_comp_keys",
        "_interpolate",
        "_sim_data",
        "_sim_time_steps",
        "_spatial_dims",
        "_time_interp",
    )

    def __init__(
        self,
        sim_data: SimData,
        comp_keys: tuple[str, ...],
        spatial_dims: _geom.EDim,
        *,
        time_interp: ETimeInterp = ETimeInterp.LINEAR,
    ) -> None:
        if (
            sim_data.time is None
            or sim_data.coords is None
            or sim_data.node_vars is None
        ):
            raise ValueError(
                "Point field sampling requires coordinates, times and nodal fields."
            )
        self._time_interp = time_interp
        self._sim_data = sim_data
        self._sim_time_steps = sim_data.time
        self._comp_keys = comp_keys
        self._spatial_dims = spatial_dims

        coordinates = sim_data.coords
        if spatial_dims is _geom.EDim.TWOD:
            coordinates = _geom.coords_to_2D(coordinates)

        # Interpolate all (component, time) values with one simplex lookup per point.
        history_shape = (len(coordinates), len(self._sim_time_steps))
        component_histories = [sim_data.node_vars[key] for key in self._comp_keys]
        if not component_histories or any(
            history.shape != history_shape for history in component_histories
        ):
            raise ValueError("Nodal components must each have shape (node, time).")
        nodal_values = np.stack(component_histories, axis=1, dtype=np.float64)
        self._interpolate = LinearNDInterpolator(coordinates, nodal_values)

    def get_time_interp(self) -> ETimeInterp:
        return self._time_interp

    def get_time_steps(self) -> np.ndarray:
        return self._sim_time_steps

    def get_num_components(self) -> int:
        return len(self._comp_keys)

    def get_component_keys(self) -> tuple[str, ...]:
        return self._comp_keys

    def get_sim_data(self) -> SimData:
        return self._sim_data

    def sample(self, points: np.ndarray, times: np.ndarray | None = None) -> np.ndarray:
        if self._spatial_dims == _geom.EDim.TWOD:
            points = _geom.coords_to_2D(points)

        sample_at_sim_time = self._interpolate(points)

        if times is None:
            return sample_at_sim_time

        return interp_to_sample_time(
            sample_at_sim_time, self._sim_time_steps, times, method=self._time_interp
        )
