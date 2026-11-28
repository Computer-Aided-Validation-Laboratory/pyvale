# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from typing import Self

import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation

from pyvale.dataio.simdata import SimData
from pyvale.sensorsim.enums import EDim, ETimeInterp
from pyvale.sensorsim.field import IField, _bind_field_source, _get_sampler_sim_data
from pyvale.sensorsim.fieldconverter import simdata_to_pyvista_vis
from pyvale.sensorsim.fieldsamplerinterface import IFieldSampler


class FieldScalar(IField):
    """Class for sampling (interpolating) scalar fields from simulations to
    provide sensor values at specified locations and times. Supports
    interpolation of mesh-based data (with a connectivity table) and point
    clouds.

    Implements the `IField` interface.
    """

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
        spatial_dims: EDim,
        *,
        time_interp: ETimeInterp | None = None,
    ) -> None:
        """
        Parameters
        ----------
        field_source : SimData or IFieldSampler
            Simulation data or a sampler supplying the world-frame field.
        comp_key : str
            String key for the scalar field component in the `SimData` nodal
            variables dictionary.
        spatial_dims : EDim
            Number of spatial dimensions (TWOD or THREED) used for identifying
            element types. If point cloud data then set to the number of
            dimensions of the problem as 2D triangulation is much faster than
            3D.
        time_interp : ETimeInterp or None, optional
            Method used when constructing a sampler from SimData.
            The default is linear interpolation.
        """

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

    def get_spatial_dims(self) -> EDim:
        return self._spatial_dims

    def get_sampler(self) -> IFieldSampler:
        return self._sampler

    def get_sim_data(self) -> SimData:
        return _get_sampler_sim_data(self._sampler)

    def get_time_steps(self) -> np.ndarray:
        return self._sampler.get_time_steps()

    def get_visualiser(self) -> pv.UnstructuredGrid | pv.PolyData:
        if self._visualiser is None:
            self._visualiser = simdata_to_pyvista_vis(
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
