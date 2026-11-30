# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from typing import cast

import numpy as np
import pyvista as pv

import pyvale.geomops as _geom
from pyvale.dataio.simdata import SimData
from pyvale.geomops.meshconv import enforce_mesh_convention
from pyvale.sensorsim.enums import ETimeInterp
from pyvale.sensorsim.fieldconverter import simdata_to_pyvista_interp
from pyvale.sensorsim.fieldsamplerinterface import IFieldSampler, interp_to_sample_time


class FieldInterpMesh(IFieldSampler):
    __slots__ = (
        "_comp_keys",
        "_pyvista_interp",
        "_sim_data",
        "_sim_time_steps",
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
        sim_data = enforce_mesh_convention(sim_data)
        if sim_data.time is None:
            raise ValueError("Mesh field sampling requires simulation time steps.")
        self._time_interp = time_interp
        self._sim_data = sim_data
        self._sim_time_steps = sim_data.time
        self._comp_keys = comp_keys
        self._pyvista_interp = simdata_to_pyvista_interp(
            sim_data, self._comp_keys, spatial_dims
        )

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
        pv_points = pv.PolyData(points)
        sample_data = cast(pv.PolyData, pv_points.sample(self._pyvista_interp))

        num_times = len(self._sim_time_steps)
        output_shape = (len(points), len(self._comp_keys), num_times)
        sample_at_sim_time = np.empty(output_shape, dtype=np.float64)
        for index, component in enumerate(self._comp_keys):
            values = np.asarray(sample_data[component])
            sample_at_sim_time[:, index, :] = values.reshape(len(points), num_times)

        if times is None:
            return sample_at_sim_time

        return interp_to_sample_time(
            sample_at_sim_time,
            self._sim_time_steps,
            times,
            method=self._time_interp,
        )
