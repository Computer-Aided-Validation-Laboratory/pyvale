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
from pyvale.sensorsim.field import (
    IField,
    _bind_field_source,
    _get_sampler_sim_data,
    _rotate_field_samples,
)
from pyvale.sensorsim.fieldsamplerinterface import IFieldSampler

from pyvale.sensorsim.fieldtransform import (
    transform_tensor_2d,
    transform_tensor_2d_batch,
    transform_tensor_3d,
    transform_tensor_3d_batch,
)


class FieldTensor(IField):
    __slots__ = (
        "_dev_comp_keys",
        "_norm_comp_keys",
        "_sampler",
        "_spatial_dims",
        "_visualiser",
    )

    def __init__(
        self,
        field_source: SimData | IFieldSampler,
        norm_comp_keys: tuple[str, ...],
        dev_comp_keys: tuple[str, ...],
        spatial_dims: _geom.EDim,
        *,
        time_interp: ETimeInterp | None = None,
    ) -> None:
        self._norm_comp_keys = norm_comp_keys
        self._dev_comp_keys = dev_comp_keys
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
            norm_comp_keys=self._norm_comp_keys,
            dev_comp_keys=self._dev_comp_keys,
            spatial_dims=self._spatial_dims,
        )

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
        return self._norm_comp_keys + self._dev_comp_keys

    def get_spatial_dims(self) -> _geom.EDim:
        return self._spatial_dims

    def get_component_index(self, comp_key: str) -> int:
        return self.get_all_components().index(comp_key)

    def sample_field(
        self,
        points: np.ndarray,
        times: np.ndarray | None = None,
        angles: tuple[Rotation, ...] | None = None,
    ) -> np.ndarray:
        field_data = self._sampler.sample(points, times)

        if angles is None:
            return field_data

        if self._spatial_dims is _geom.EDim.TWOD:
            return _rotate_field_samples(
                field_data, angles, 2, transform_tensor_2d, transform_tensor_2d_batch
            )
        return _rotate_field_samples(
            field_data, angles, 3, transform_tensor_3d, transform_tensor_3d_batch
        )
