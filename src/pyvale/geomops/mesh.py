# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Convert simulation geometry to PyVista grids."""

import numpy as np
import numpy.typing as npt
import pyvista as pv
from pyvista import CellType

from pyvale.dataio.simdata import EMeshType, SimData
from pyvale.geomops.enums import EDim
from pyvale.geomops.meshconv import enforce_mesh_convention


def simdata_to_pyvista_vis(
    sim_data: SimData,
    spatial_dims: EDim | int,
) -> pv.UnstructuredGrid | pv.PolyData:
    """Converts the mesh and field data in a `SimData` object into a pyvista
    UnstructuredGrid or PolyData object for visualisation.

    Parameters
    ----------
    sim_data : SimData
        Object containing a mesh and associated field data from a simulation.
    elem_dim : EDim
        Number of spatial dimensions in the simulation (TWOD or THREED).  For
        mesh-based data this is used to determine the element type and
        distinguish between 4 node quads in 2D and 4 node tets in 3D. For point
        cloud data this determines if 2D or 3D Delaunay triangulation is used.

    Returns
    -------
    pv.UnstructuredGrid | pv.PolyData
        A pyvista unstructured grid or poly data object that has no field data
        attached for visualisation purposes.
    """
    if sim_data.connect is None:
        return pv.PolyData(sim_data.coords)

    return build_pyvista_mesh(sim_data, spatial_dims)


def build_pyvista_mesh(
    sim_data: SimData, spatial_dims: EDim | int
) -> pv.UnstructuredGrid:
    """Build a convention-normalised PyVista mesh without attached fields."""
    mesh = enforce_mesh_convention(sim_data)
    if mesh.mesh_type is EMeshType.SURF:
        spatial_dims = EDim.TWOD
    elif mesh.mesh_type is EMeshType.VOL:
        spatial_dims = EDim.THREED
    return _gen_pyvista_grid(mesh, spatial_dims)


def _gen_pyvista_grid(
    sim_data: SimData, spatial_dims: EDim | int
) -> pv.UnstructuredGrid:
    """Helper function for generating a blank pyvista unstructure grid mesh from
    a SimData object.

    Parameters
    ----------
    sim_data : SimData
        Object containing a mesh and associated field data from a simulation.
    elem_dim : EDim
        Number of spatial dimensions in the simulation (TWOD or THREED).  For
        mesh-based data this is used to determine the element type and
        distinguish between 4 node quads in 2D and 4 node tets in 3D. For point
        cloud data this determines if 2D or 3D Delaunay triangulation is used.

    Returns
    -------
    pv.UnstructuredGrid
        A pyvista unstructured grid that has no field data attached.
    """
    flat_connect = np.array([], dtype=np.int64)
    cell_types = np.array([], dtype=np.int64)

    if sim_data.coords is None or sim_data.connect is None:
        raise ValueError(
            "PyVista mesh conversion requires coordinates and connectivity."
        )
    for rows in sim_data.connect.values():
        this_connect = np.ascontiguousarray(rows, dtype=np.int64)
        (n_elems, nodes_per_elem) = this_connect.shape

        this_cell_type = _get_pyvista_cell_type(nodes_per_elem, spatial_dims)
        assert this_cell_type is not None, (
            "Cell type with dimension "
            + f"{spatial_dims} and {nodes_per_elem} nodes per element not "
            + "recognised."
        )

        this_connect = this_connect.flatten()
        idxs = np.arange(0, n_elems * nodes_per_elem, nodes_per_elem, dtype=np.int64)

        this_connect = np.insert(this_connect, idxs, nodes_per_elem)

        cell_types = np.hstack((cell_types, np.full(n_elems, this_cell_type)))
        flat_connect = np.hstack((flat_connect, this_connect), dtype=np.int64)

    cells = flat_connect

    points = sim_data.coords
    pv_grid = pv.UnstructuredGrid(cells, cell_types, points)
    return pv_grid


def _get_pyvista_cell_type(
    nodes_per_elem: int, spat_dim: EDim | int
) -> CellType | None:
    """Helper function to identify the pyvista element type in the mesh.

    Parameters
    ----------
    nodes_per_elem : int
        Number of nodes per element.
    spat_dim : EDim
        Number of spatial dimensions in the simulation (TWOD or THREED).

    Returns
    -------
    CellType | None
        Enumeration describing the element type in pyvista.
    """
    cell_type = None

    if spat_dim == EDim.TWOD or spat_dim == 2:
        if nodes_per_elem == 4:
            cell_type = CellType.QUAD
        elif nodes_per_elem == 3:
            cell_type = CellType.TRIANGLE
        elif nodes_per_elem == 6:
            cell_type = CellType.QUADRATIC_TRIANGLE
        elif nodes_per_elem == 7:
            cell_type = CellType.BIQUADRATIC_TRIANGLE
        elif nodes_per_elem == 8:
            cell_type = CellType.QUADRATIC_QUAD
        elif nodes_per_elem == 9:
            cell_type = CellType.BIQUADRATIC_QUAD
    elif spat_dim == EDim.THREED or spat_dim == 3:
        if nodes_per_elem == 8:
            cell_type = CellType.HEXAHEDRON
        elif nodes_per_elem == 4:
            cell_type = CellType.TETRA
        elif nodes_per_elem == 10:
            cell_type = CellType.QUADRATIC_TETRA
        elif nodes_per_elem == 20:
            cell_type = CellType.QUADRATIC_HEXAHEDRON
        elif nodes_per_elem == 27:
            cell_type = CellType.TRIQUADRATIC_HEXAHEDRON

    return cell_type


def filter_points_in_mesh(
    sites: npt.NDArray[np.float64], sim_data: SimData
) -> npt.NDArray[np.float64]:
    """Keep candidate sites contained in the simulation mesh.

    Parameters
    ----------
    sites : numpy.ndarray
        Coordinates shaped (site, xyz), in the same frame and units as the mesh.
    sim_data : SimData
        Simulation with a surface mesh or a volume mesh.

    Returns
    -------
    numpy.ndarray
        Copy of the contained sites in their original order, shaped (site, xyz).

    Raises
    ------
    ValueError
        If sites are malformed or the simulation has no mesh.
    """
    if sites.ndim != 2 or sites.shape[1] != 3 or not np.all(np.isfinite(sites)):
        raise ValueError("Candidate sites must be finite and have shape (site, 3).")
    if sim_data.coords is None or not sim_data.connect:
        raise ValueError("Filtering points requires a mesh with connectivity.")

    match sim_data.mesh_type:
        case EMeshType.SURF:
            dimensions = EDim.TWOD
        case EMeshType.VOL:
            dimensions = EDim.THREED
        case _:
            raise ValueError("Point filtering requires a surface or volume mesh.")
    if sites.shape[0] == 0:
        return sites.copy()

    mesh = simdata_to_pyvista_vis(sim_data, dimensions)
    in_mesh = np.asarray(mesh.find_containing_cell(sites)) >= 0
    return sites[in_mesh]
