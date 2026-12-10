# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Preserved mesh-convention tools for the existing ``SimData`` API.

Rendering uses Riley's public conversion types directly. This module keeps the
DataIO, SensorSim, and Mooseherder-facing contract independent until ``SimData``
is migrated in a separate change.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from pyvale.geomops import _simdata_meshconv_api as _core
from pyvale.geomops import _simdata_meshconv_impl as _impl

if TYPE_CHECKING:
    from pyvale.dataio.simdata import EMeshType as PyValeMeshType
    from pyvale.dataio.simdata import SimData

MeshCheckCode = _core.MeshCheckCode
MeshConvCheck = _core.MeshConvCheck
MeshConvErr = _core.MeshConvErr
EElementType = _core.EElementType
ElementSpec = _impl.ElementSpec
ELEMENT_SPECS = _impl.ELEMENT_SPECS
MeshConvention = _core.MeshConvention

ELEMENT_SYMMETRIES = MappingProxyType({
    element_type: element_type.calc_orient_preserving_perms()
    for element_type in EElementType
})

# PyVale's historical Exodus fixtures use this documented source layout.  It
# is adapter-owned metadata, not a Riley convention special case.
PYVALE_EXODUS_MESH_CONVENTION = MeshConvention({
    _core.EElementType.HEX20: (
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
        16, 17, 18, 19, 12, 13, 14, 15,
    ),
    _core.EElementType.HEX27: (
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
        16, 17, 18, 19, 12, 13, 14, 15,
        25, 24, 26, 23, 21, 22, 20,
    ),
})


def check_mesh_convention(
    mesh_in: SimData,
    source_convention: MeshConvention | None = None,
) -> MeshConvCheck:
    return _core.check_mesh_convention(
        _to_riley_mesh(mesh_in),
        _resolve_source_convention(mesh_in, source_convention),
    )


def enforce_mesh_convention(
    mesh_in: SimData,
    source_convention: MeshConvention | None = None,
) -> SimData:
    mesh_out = _core.enforce_mesh_convention(
        _to_riley_mesh(mesh_in),
        _resolve_source_convention(mesh_in, source_convention),
    )
    return _from_riley_mesh(mesh_out, mesh_in.num_spat_dims)


def is_mesh_2d(mesh_in: SimData) -> bool:
    return _impl._check_mesh_2d(_to_riley_mesh(mesh_in))


def is_volume_mesh(mesh_in: SimData) -> bool:
    return _impl._check_vol_mesh(_to_riley_mesh(mesh_in))


def extract_surf_mesh(
    mesh_in: SimData,
    enforce_convention: bool = True,
) -> SimData:
    mesh_out = _core.extract_surf_mesh(
        _to_riley_mesh(mesh_in),
        enforce_convention=enforce_convention,
    )
    if enforce_convention:
        mesh_out = _copy_with_row_major_tables(mesh_out)
    return _from_riley_mesh(mesh_out, mesh_in.num_spat_dims)


def extract_surf_between(
    mesh_in: SimData,
    point: np.ndarray | list[float] | tuple[float, ...],
    normal: np.ndarray | list[float] | tuple[float, ...],
    distance: float | None = None,
    tolerance: float = 1.0e-6,
    enforce_convention: bool = True,
) -> SimData:
    mesh_out = _core.extract_surf_between(
        _to_riley_mesh(mesh_in),
        point,
        normal,
        distance=distance,
        tolerance=tolerance,
        enforce_convention=enforce_convention,
    )
    if enforce_convention:
        mesh_out = _copy_with_row_major_tables(mesh_out)
    return _from_riley_mesh(mesh_out, mesh_in.num_spat_dims)


def _copy_with_row_major_tables(mesh_in: _core.SimData) -> _core.SimData:
    """Return the mesh with every connectivity table in element-per-row form.

    Riley can emit extracted surface tables with faces as columns when the
    input mesh declares an explicit volume type, so enforced outputs are
    normalised here as well.
    """
    if mesh_in.connect is None or mesh_in.coords is None:
        return mesh_in
    num_coords = mesh_in.coords.shape[0]
    connect_out = {}
    changed = False
    for name, connect_raw in mesh_in.connect.items():
        connect = np.asarray(connect_raw)
        if _table_prefers_transpose(connect, num_coords):
            connect_out[name] = np.ascontiguousarray(connect.T)
            changed = True
        else:
            connect_out[name] = connect
    if not changed:
        return mesh_in
    return _core.SimData(
        coords=mesh_in.coords,
        connect=connect_out,
        mesh_type=mesh_in.mesh_type,
        time=mesh_in.time,
        side_sets=mesh_in.side_sets,
        node_vars=mesh_in.node_vars,
        elem_vars=mesh_in.elem_vars,
        glob_vars=mesh_in.glob_vars,
    )


def _table_prefers_transpose(
    connect: np.ndarray,
    num_coords: int,
) -> bool:
    """Return whether a table most plausibly holds faces as columns.

    Extracted surface tables must have one face per row, so the orientation
    whose row width is a surface-topology node count wins. Ambiguous or
    already-plausible tables are left untouched.
    """
    if connect.ndim != 2 or connect.shape[0] == 0 or connect.shape[1] == 0:
        return False
    surf_widths = {
        spec.nodes_per_elem
        for spec in ELEMENT_SPECS.values()
        if spec.is_surf
    }
    width_as_is = int(connect.shape[1])
    width_transposed = int(connect.shape[0])
    as_is_is_surf = width_as_is in surf_widths
    transposed_is_surf = width_transposed in surf_widths
    if as_is_is_surf or transposed_is_surf == as_is_is_surf:
        return False
    return (
        int(np.min(connect)) >= 0
        and int(np.max(connect)) < num_coords
    )


def _to_riley_mesh(mesh_in: SimData) -> _core.SimData:
    return _core.SimData(
        coords=mesh_in.coords,
        connect=mesh_in.connect,
        mesh_type=_to_riley_mesh_type(mesh_in.mesh_type),
        time=mesh_in.time,
        side_sets=mesh_in.side_sets,
        node_vars=mesh_in.node_vars,
        elem_vars=mesh_in.elem_vars,
        glob_vars=mesh_in.glob_vars,
    )


def _resolve_source_convention(
    mesh_in: SimData,
    source_convention: MeshConvention | None,
) -> MeshConvention | None:
    if source_convention is not None:
        return source_convention
    if mesh_in.coords is None or mesh_in.connect is None:
        return None
    for connect in mesh_in.connect.values():
        connect_array = np.asarray(connect, dtype=np.int64)
        if (
            _impl._check_transpose_needed(connect_array)
            or int(connect_array.min()) == 1
        ):
            return PYVALE_EXODUS_MESH_CONVENTION
    return None


def _from_riley_mesh(mesh_in: _core.SimData, num_spat_dims: int) -> SimData:
    from pyvale.dataio.simdata import SimData

    return SimData(
        num_spat_dims=num_spat_dims,
        mesh_type=_to_pyvale_mesh_type(mesh_in.mesh_type),
        time=mesh_in.time,
        coords=mesh_in.coords,
        connect=mesh_in.connect,
        side_sets=mesh_in.side_sets,
        node_vars=mesh_in.node_vars,
        elem_vars=mesh_in.elem_vars,
        glob_vars=mesh_in.glob_vars,
    )


def _to_riley_mesh_type(
    mesh_type: PyValeMeshType | None,
) -> _core.EMeshType | None:
    from pyvale.dataio.simdata import EMeshType as PyValeMeshType

    if mesh_type is PyValeMeshType.VOL:
        return _core.EMeshType.VOL
    if mesh_type is PyValeMeshType.SURF:
        return _core.EMeshType.SURF
    return None


def _to_pyvale_mesh_type(
    mesh_type: _core.EMeshType | None,
) -> PyValeMeshType | None:
    from pyvale.dataio.simdata import EMeshType as PyValeMeshType

    if mesh_type is _core.EMeshType.VOL:
        return PyValeMeshType.VOL
    if mesh_type is _core.EMeshType.SURF:
        return PyValeMeshType.SURF
    return None


__all__ = [
    "MeshCheckCode",
    "MeshConvCheck",
    "check_mesh_convention",
    "enforce_mesh_convention",
    "extract_surf_between",
    "extract_surf_mesh",
    "is_mesh_2d",
    "is_volume_mesh",
]
