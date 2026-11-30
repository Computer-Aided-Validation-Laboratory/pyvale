# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from abc import ABC, abstractmethod
from collections.abc import Callable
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
    @abstractmethod
    def with_sampler(self, sampler: IFieldSampler) -> Self:
        ...

    @abstractmethod
    def get_sampler(self) -> IFieldSampler:
        ...

    @abstractmethod
    def get_spatial_dims(self) -> _geom.EDim:
        ...

    @abstractmethod
    def get_sim_data(self) -> SimData:
        ...

    @abstractmethod
    def get_time_steps(self) -> np.ndarray:
        ...

    @abstractmethod
    def get_visualiser(self) -> pv.UnstructuredGrid | pv.PolyData:
        ...

    @abstractmethod
    def get_all_components(self) -> tuple[str, ...]:
        ...

    @abstractmethod
    def get_component_index(self, comp_key: str) -> int:
        ...

    @abstractmethod
    def sample_field(
        self,
        points: np.ndarray,
        times: np.ndarray | None = None,
        angles: tuple[Rotation, ...] | None = None,
    ) -> np.ndarray:
        ...


def _bind_field_source(
    source: SimData | IFieldSampler,
    comp_keys: tuple[str, ...],
    spatial_dims: _geom.EDim,
    *,
    time_interp: ETimeInterp | None = None,
) -> IFieldSampler:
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
    if sim_data.connect is None:
        return FieldInterpPoints(
            sim_data, comp_keys, spatial_dims, time_interp=time_interp
        )

    return FieldInterpMesh(sim_data, comp_keys, spatial_dims, time_interp=time_interp)


def _build_scenario_sampler(sim_data: SimData, field: IField) -> IFieldSampler:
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


def _rotate_field_samples(
    samples: np.ndarray,
    angles: tuple[Rotation, ...],
    dimensions: int,
    transform: Callable[[np.ndarray, np.ndarray], np.ndarray],
    transform_batch: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    # Transpose the active rotation for a world-to-sensor frame transformation.
    # In 2D the field and its rotation are restricted to the XY plane.
    if len(angles) == 1:
        matrix = angles[0].as_matrix().T[:dimensions, :dimensions]
        return transform_batch(matrix, samples)
    if len(angles) != len(samples):
        raise ValueError("Supply one rotation or one per sample point.")

    rotated = samples.copy()
    for index, angle in enumerate(angles):
        matrix = angle.as_matrix().T[:dimensions, :dimensions]
        rotated[index] = transform(matrix, samples[index])
    return rotated
