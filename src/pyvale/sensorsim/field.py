# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from abc import ABC, abstractmethod
from typing import Self

import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation

import pyvale.geomops as _geom
from pyvale.dataio.simdata import SimData
from pyvale.sensorsim.enums import ETimeInterp
from pyvale.sensorsim.fieldinterpmesh import FieldInterpMesh
from pyvale.sensorsim.fieldinterppoints import FieldInterpPoints
from pyvale.sensorsim.fieldsamplerinterface import IFieldSampler


class IField(ABC):
    """Interface (abstract base class) for sampling (interpolating) physical
    fields from simulations to provide sensor values at specified locations and
    times.
    """

    @abstractmethod
    def with_sampler(self, sampler: IFieldSampler) -> Self:
        """Return a new field with the same components and a replacement sampler."""

    @abstractmethod
    def get_sampler(self) -> IFieldSampler:
        """Return the sampler used to evaluate the world-frame field."""

    @abstractmethod
    def get_spatial_dims(self) -> _geom.EDim:
        """Return the spatial dimensions used by the field."""

    @abstractmethod
    def get_sim_data(self) -> SimData:
        """Gets the simulation data object associated with this field. Used by
        pyvale visualisation tools to display simulation data with simulated
        sensor values.

        Returns
        -------
        SimData
            Mooseherder SimData object. Contains a mesh and a simulated
            physical field.
        """

    @abstractmethod
    def get_time_steps(self) -> np.ndarray:
        """Gets the sampler's default 1D array of time steps.

        Returns
        -------
        np.ndarray
            1D array of simulation time steps. shape=(num_time_steps,)
        """

    @abstractmethod
    def get_visualiser(self) -> pv.UnstructuredGrid | pv.PolyData:
        """Gets the display geometry when the sampler is backed by SimData.

        Returns
        -------
        pv.UnstructuredGrid or pv.PolyData
            Pyvista unstructured grid object containing only a mesh without any
            physical field data attached.
        """

    @abstractmethod
    def get_all_components(self) -> tuple[str, ...]:
        """Gets the string keys for the component of the physical field. For
        example: a scalar field might just have ('temperature',) whereas a
        vector field might have ('disp_x','disp_y','disp_z').

        Returns
        -------
        tuple[str,...]
            Tuple containing the string keys for all components of the physical
            field.
        """

    @abstractmethod
    def get_component_index(self, comp_key: str) -> int:
        """Gets the index for a component of the physical field. Used for
        getting the index of a component in the sensor measurement array based
        on its string key.

        Parameters
        ----------
        comp_key : str
            String key for the field component (e.g. 'temperature' or 'disp_x').

        Returns
        -------
        int
            Index for the selected field component.
        """

    @abstractmethod
    def sample_field(
        self,
        points: np.ndarray,
        times: np.ndarray | None = None,
        angles: tuple[Rotation, ...] | None = None,
    ) -> np.ndarray:
        """Samples (interpolates) the simulation field at the specified
        positions, times, and angles.

        Parameters
        ----------
        points : np.ndarray
            Spatial points to be sampled with the rows indicating the point
            number of the columns indicating the X,Y and Z coordinates.
        times : np.ndarray | None, optional
            Times to sample the underlying field. If None the sampler's
            default times are used.
        angles : tuple[Rotation,...] | None, optional
            Angles to rotate the sampled values into with rotations specified
            with respect to the simulation world coordinates. If a single
            rotation is specified then all points are assumed to have the same
            angle and are batch processed for speed. If None then no rotation is
            performed, by default None.

        Returns
        -------
        np.ndarray
            An array of sampled (interpolated) values with the following
            dimensions: shape=(num_points,num_components,num_time_steps).
        """


def _bind_field_source(
    source: SimData | IFieldSampler,
    comp_keys: tuple[str, ...],
    spatial_dims: _geom.EDim,
    *,
    time_interp: ETimeInterp | None = None,
) -> IFieldSampler:
    """Build or validate a sampler against the field's component layout."""

    if isinstance(source, SimData):
        source = build_sim_data_sampler(
            source,
            comp_keys=comp_keys,
            spatial_dims=spatial_dims,
            time_interp=ETimeInterp.LINEAR if time_interp is None else time_interp,
        )
    elif time_interp is not None:
        raise ValueError("Configure temporal interpolation on the supplied sampler.")

    if source.get_num_components() != len(comp_keys):
        raise ValueError(
            "Sampler component count must match the field's component keys."
        )

    if (
        isinstance(source, (FieldInterpMesh, FieldInterpPoints))
        and source.get_component_keys() != comp_keys
    ):
        raise ValueError("Sampler component keys and order must match the field.")

    return source


def _get_sampler_sim_data(sampler: IFieldSampler) -> SimData:
    """Get the data owned by a simulation-backed sampler."""
    if isinstance(sampler, (FieldInterpMesh, FieldInterpPoints)):
        return sampler.get_sim_data()

    raise ValueError("This field sampler has no simulation data.")


def build_sim_data_sampler(
    sim_data: SimData,
    *,
    comp_keys: tuple[str, ...],
    spatial_dims: _geom.EDim,
    time_interp: ETimeInterp = ETimeInterp.LINEAR,
) -> IFieldSampler:
    """Construct a sampler for the requested components of a simulation."""
    if sim_data.connect is None:
        return FieldInterpPoints(
            sim_data, comp_keys, spatial_dims, time_interp=time_interp
        )

    return FieldInterpMesh(sim_data, comp_keys, spatial_dims, time_interp=time_interp)


def _build_scenario_sampler(sim_data: SimData, field: IField) -> IFieldSampler:
    """Build a scenario sampler using the source field's interpolation method."""
    source = field.get_sampler()
    time_interp = ETimeInterp.LINEAR
    if isinstance(source, (FieldInterpMesh, FieldInterpPoints)):
        time_interp = source.get_time_interp()

    return build_sim_data_sampler(
        sim_data,
        comp_keys=field.get_all_components(),
        spatial_dims=field.get_spatial_dims(),
        time_interp=time_interp,
    )
