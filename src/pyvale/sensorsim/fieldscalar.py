# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from typing import Self

import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation

import pyvale.geomops as _geom
from pyvale.dataio.simdata import SimData
from pyvale.sensorsim.enums import ETimeInterp
from pyvale.sensorsim.field import IField, _bind_field_source, _get_sampler_sim_data
from pyvale.sensorsim.fieldsamplerinterface import IFieldSampler


class FieldScalar(IField):
    __slots__ = (
        "_comp_key",
        "_sampler",
        "_spatial_dims",
        "_visualiser",
    )

    def __init__(
        self,
        field_source: SimData | IFieldSampler,
        comp_key: str,
        spatial_dims: _geom.EDim,
        *,
        time_interp: ETimeInterp | None = None,
    ) -> None:
        self._comp_key = comp_key
        self._spatial_dims = spatial_dims

        self._sampler = _bind_field_source(
            field_source,
            self.get_all_components(),
            spatial_dims,
            time_interp=time_interp,
        )
        self._visualiser: pv.UnstructuredGrid | pv.PolyData | None = None

    def with_sampler(self, sampler: IFieldSampler) -> Self:
        return type(self)(
            field_source=sampler,
            comp_key=self._comp_key,
            spatial_dims=self._spatial_dims,
        )

    def get_spatial_dims(self) -> _geom.EDim:
        return self._spatial_dims

    def get_sampler(self) -> IFieldSampler:
        return self._sampler

    def get_sim_data(self) -> SimData:
        return _get_sampler_sim_data(self._sampler)

    def get_time_steps(self) -> np.ndarray:
        return self._sampler.get_time_steps()

    def get_visualiser(self) -> pv.UnstructuredGrid | pv.PolyData:
        if self._visualiser is None:
            self._visualiser = _geom.simdata_to_pyvista_vis(
                self.get_sim_data(), self._spatial_dims
            )
        return self._visualiser

    def get_all_components(self) -> tuple[str, ...]:
        return (self._comp_key,)

    def get_component_index(self, comp_key: str) -> int:
        return 0  # scalar fields only have one component!

    def sample_field(
        self,
        points: np.ndarray,
        times: np.ndarray | None = None,
        angles: tuple[Rotation, ...] | None = None,
    ) -> np.ndarray:
        return self._sampler.sample(points, times)
