# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import pyvista as pv

import pyvale.geomops as _geom
from pyvale.dataio.simdata import SimData


def simdata_to_pyvista_interp(sim_data: SimData,
                              components: tuple[str,...] | None,
                              spatial_dims: _geom.EDim,
                              ) -> pv.UnstructuredGrid:
    pv_grid = _geom.build_pyvista_mesh(sim_data, spatial_dims)

    if components is not None and sim_data.node_vars is not None:
        for cc in components:
            pv_grid[cc] = sim_data.node_vars[cc]

    return pv_grid
