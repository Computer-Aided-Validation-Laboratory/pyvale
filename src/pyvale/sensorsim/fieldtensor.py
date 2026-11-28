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

# TODO: cythonise these transformations
from pyvale.sensorsim.fieldtransform import (
    transform_tensor_2d,
    transform_tensor_2d_batch,
    transform_tensor_3d,
    transform_tensor_3d_batch,
)

# TODO:
# - Checking to ensure normal and dev components are consistent


class FieldTensor(IField):
    """Class for sampling (interpolating) tensor fields from simulations to
    provide sensor values at specified locations and times. Supports
    interpolation of mesh-based data (with a connectivity table) and point
    clouds.

    Implements the `IField` interface.
    """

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
        spatial_dims: EDim,
        *,
        time_interp: ETimeInterp | None = None,
    ) -> None:
        """
        Parameters
        ----------
        field_source : SimData or IFieldSampler
            Simulation data or a sampler supplying the world-frame field.
        norm_comp_keys : tuple[str,...]
            String keys for the tensor normal field components in the `SimData`
            nodal variables dictionary. For example ('stain_xx','strain_yy',)
            for strain in 2D and ('strain_xx','strain_yy','strain_zz') in 3D.
        norm_dev_keys : tuple[str,...]
            String keys for the tensor deviatoric field components in the
            `SimData` nodal variables dictionary. For example ('stain_xy',)
            for strain in 2D and ('strain_xy','strain_xz','strain_yz') in 3D.
        spatial_dims : EDim
            Number of spatial dimensions (TWOD or THREED) used for identifying
            element types. If point cloud data then set to the number of
            dimensions of the problem as 2D triangulation is much faster than
            3D.
        time_interp : ETimeInterp or None, optional
            Method used when constructing a sampler from SimData.
            The default is linear interpolation.
        """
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
            self._visualiser = simdata_to_pyvista_vis(
                self.get_sim_data(), self._spatial_dims
            )
        return self._visualiser

    def get_all_components(self) -> tuple[str, ...]:
        return self._norm_comp_keys + self._dev_comp_keys

    def get_spatial_dims(self) -> EDim:
        """Return the spatial dimensions used for tensor rotations."""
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

        # NOTE:
        # ROTATION= object rotates with coords fixed
        # For Z rotation: sin negative in row 1.
        # TRANSFORMATION= coords rotate with object fixed
        # For Z transformation: sin negative in row 2, transpose scipy mat.

        # If we only have one angle we assume all sensors have the same angle
        # and we can batch process the rotations
        if len(angles) == 1:
            rmat = angles[0].as_matrix().T

            # TODO: assumes 2D in the x-y plane
            if self._spatial_dims == EDim.TWOD:
                rmat = rmat[:2, :2]
                field_data = transform_tensor_2d_batch(rmat, field_data)
            else:
                field_data = transform_tensor_3d_batch(rmat, field_data)

        else:  #  Need to rotate each sensor using individual rotation = loop :(
            field_data = field_data.copy()
            # TODO: assumes 2D in the x-y plane
            if self._spatial_dims == EDim.TWOD:
                for ii, rr in enumerate(angles):
                    rmat = rr.as_matrix().T
                    rmat = rmat[:2, :2]
                    field_data[ii, :, :] = transform_tensor_2d(
                        rmat, field_data[ii, :, :]
                    )

            else:
                for ii, rr in enumerate(angles):
                    rmat = rr.as_matrix().T
                    field_data[ii, :, :] = transform_tensor_3d(
                        rmat, field_data[ii, :, :]
                    )

        return field_data
