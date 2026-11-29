# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Reference element kernels backed by VTK's isoparametric shape functions."""

from itertools import product

import numpy as np
from numpy.polynomial.legendre import leggauss
from vtkmodules.vtkCommonDataModel import (
    vtkBiQuadraticQuad,
    vtkHexahedron,
    vtkQuad,
    vtkQuadraticHexahedron,
    vtkQuadraticQuad,
    vtkQuadraticTetra,
    vtkQuadraticTriangle,
    vtkTetra,
    vtkTriangle,
    vtkTriQuadraticHexahedron,
)

from pyvale.dataio.simdata import EMeshType

_SURFACE = {
    3: vtkTriangle,
    4: vtkQuad,
    6: vtkQuadraticTriangle,
    8: vtkQuadraticQuad,
    9: vtkBiQuadraticQuad,
}
_VOLUME = {
    4: vtkTetra,
    10: vtkQuadraticTetra,
    8: vtkHexahedron,
    20: vtkQuadraticHexahedron,
    27: vtkTriQuadraticHexahedron,
}


def get_reference_nodes(mesh_type: EMeshType | None, count: int) -> np.ndarray:
    cell = _make_cell(mesh_type, count)
    return np.asarray(cell.GetParametricCoords(), dtype=np.float64).reshape(-1, 3)


def get_reference_centre(mesh_type: EMeshType | None, count: int) -> np.ndarray:
    cell = _make_cell(mesh_type, count)
    centre = [0.0, 0.0, 0.0]
    cell.GetParametricCenter(centre)
    return np.array([centre])


def gen_reference_samples(
    mesh_type: EMeshType | None, count: int, subdivisions: int
) -> np.ndarray:
    """Include both endpoints in each reference axis, clipping simplex lattices."""
    cell = _make_cell(mesh_type, count)
    dim = cell.GetCellDimension()
    simplex = count in ((3, 6) if dim == 2 else (4, 10))
    indices = [
        index
        for index in product(range(subdivisions + 1), repeat=dim)
        if not simplex or sum(index) <= subdivisions
    ]
    grid = np.asarray(indices, dtype=np.float64) / subdivisions
    return np.pad(grid, ((0, 0), (0, 3 - dim)))


def map_reference_points(
    mesh_type: EMeshType | None,
    vertices: np.ndarray,
    references: np.ndarray,
    *,
    normals: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Map a block of elements. Shapes are (element, node/sample, xyz)."""
    count = vertices.shape[1]
    cell = _make_cell(mesh_type, count)
    weights = np.empty((len(references), count))
    derivatives = np.empty((len(references), 2, count)) if normals else None
    for index, reference in enumerate(references):
        point = reference.tolist()
        weights_out = [0.0] * count
        cell.InterpolateFunctions(point, weights_out)
        weights[index] = weights_out
        if derivatives is not None:
            derivative_out = [0.0] * (2 * count)
            cell.InterpolateDerivs(point, derivative_out)
            derivatives[index] = np.reshape(derivative_out, (2, count))

    points = np.einsum("sn,enk->esk", weights, vertices)
    if derivatives is None:
        return points, None

    tangents = np.einsum("sdn,enk->esdk", derivatives, vertices)
    cross = np.cross(tangents[:, :, 0], tangents[:, :, 1])
    scale = np.linalg.norm(tangents[:, :, 0], axis=-1)
    scale *= np.linalg.norm(tangents[:, :, 1], axis=-1)
    if np.any(np.linalg.norm(cross, axis=-1) <= 1e-12 * scale):
        raise ValueError("Degenerate surface mapping cannot define a normal.")
    return points, cross


def get_surface_areas(vertices: np.ndarray) -> np.ndarray:
    """Integrate the surface Jacobian using fifth-order tensor Gauss quadrature."""
    abscissas, weights = leggauss(5)
    abscissas = 0.5 * (abscissas + 1.0)
    weights *= 0.5
    u_coords, v_coords = np.meshgrid(abscissas, abscissas, indexing="ij")
    quad_weights = np.outer(weights, weights).ravel()
    u_coords, v_coords = u_coords.ravel(), v_coords.ravel()
    if vertices.shape[1] in (3, 6):
        # Duffy transform from the unit square to the reference triangle.
        quad_weights *= 1.0 - u_coords
        v_coords *= 1.0 - u_coords
    refs = np.column_stack((u_coords, v_coords, np.zeros_like(u_coords)))
    _, cross = map_reference_points(EMeshType.SURF, vertices, refs, normals=True)
    assert cross is not None
    return np.linalg.norm(cross, axis=-1) @ quad_weights


def _make_cell(
    mesh_type: EMeshType | None, count: int
) -> (
    vtkTriangle
    | vtkQuad
    | vtkQuadraticTriangle
    | vtkQuadraticQuad
    | vtkBiQuadraticQuad
    | vtkTetra
    | vtkQuadraticTetra
    | vtkHexahedron
    | vtkQuadraticHexahedron
    | vtkTriQuadraticHexahedron
):
    if mesh_type is EMeshType.SURF and count in _SURFACE:
        return _SURFACE[count]()
    if mesh_type is EMeshType.VOL and count in _VOLUME:
        return _VOLUME[count]()
    raise ValueError(
        f"Unsupported reference element with {count} nodes for {mesh_type}."
    )
