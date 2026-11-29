# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
This module provides functions for manipulating simulation data objects to be
compatible with the underlying machinery of pyvale.
"""

import pyvista as pv

import pyvale.geomops as _geom
from pyvale.dataio.simdata import SimData


def simdata_to_pyvista_interp(sim_data: SimData,
                              components: tuple[str,...] | None,
                              spatial_dims: _geom.EDim,
                              ) -> pv.UnstructuredGrid:
    """Converts the mesh and field data in a `SimData` object into a pyvista
    UnstructuredGrid for interpolating the data.

    Parameters
    ----------
    sim_data : SimData
        Object containing a mesh and associated field data from a simulation.
    components : tuple[str,...] | None
        String keys for the components of the field to extract from the
        simulation data.
    elem_dim : EDim
        Number of spatial dimensions in the simulation (TWOD or THREED).  For 
        mesh-based data this is used to determine the element type and 
        distinguish between 4 node quads in 2D and 4 node tets in 3D. For point
        cloud data this determines if 2D or 3D Delaunay triangulation is used.

    Returns
    -------
    pv.UnstructuredGrid
        As pyvista grid with attached field data to allow for interpolation on
        the mesh using the element shape functions.
    """

    pv_grid = _geom.build_pyvista_mesh(sim_data, spatial_dims)

    if components is not None and sim_data.node_vars is not None:
        for cc in components:
            pv_grid[cc] = sim_data.node_vars[cc]

    return pv_grid
