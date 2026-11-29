# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Geometry processing independent of measurement and optimisation."""

from pyvale.geomops.coordinates import (
    centre_mesh_nodes,
    coords_to_2D,
    gen_pos_grid_inside,
    get_deformed_nodes,
    get_sim_dims,
    get_sim_zero_axs,
    is_sim_2D,
    scale_length_units,
)
from pyvale.geomops.enums import Collapse2Dto3DError, EDim
from pyvale.geomops.mesh import (
    build_pyvista_mesh,
    filter_points_in_mesh,
    simdata_to_pyvista_vis,
)
from pyvale.geomops.meshconv import (
    ELEMENT_SPECS,
    ELEMENT_SYMMETRIES,
    EElementType,
    ElementSpec,
    MeshCheckCode,
    MeshConvCheck,
    MeshConvention,
    MeshConvErr,
    check_mesh_convention,
    enforce_mesh_convention,
    extract_surf_between,
    extract_surf_mesh,
    is_mesh_2d,
    is_volume_mesh,
)
from pyvale.geomops.recipes import (
    SelectionRecipe,
    load_selection_recipe,
    save_selection_recipe,
)
from pyvale.geomops.selection import (
    CoordGenOpts,
    CoordGrid,
    CoordSelect,
    EElemBounds,
    ESelectOp,
    MeshSelect,
    MeshSource,
    SelectCoordBounds,
    SelectCoords,
    SelectElemBounds,
    SelectElemIndices,
    SelectElemNormal,
    SelectNodeBounds,
    SelectNodeIndices,
    mask_coord_bounds,
)
from pyvale.geomops.visual import (
    create_geometry_plotter,
    plot_coord_selection,
    plot_mesh_selection,
)

__all__ = [
    "ELEMENT_SPECS",
    "ELEMENT_SYMMETRIES",
    "Collapse2Dto3DError",
    "CoordGenOpts",
    "CoordGrid",
    "CoordSelect",
    "EDim",
    "EElemBounds",
    "EElementType",
    "ESelectOp",
    "ElementSpec",
    "MeshCheckCode",
    "MeshConvCheck",
    "MeshConvErr",
    "MeshConvention",
    "MeshSelect",
    "MeshSource",
    "SelectCoordBounds",
    "SelectCoords",
    "SelectElemBounds",
    "SelectElemIndices",
    "SelectElemNormal",
    "SelectNodeBounds",
    "SelectNodeIndices",
    "SelectionRecipe",
    "build_pyvista_mesh",
    "centre_mesh_nodes",
    "check_mesh_convention",
    "coords_to_2D",
    "create_geometry_plotter",
    "enforce_mesh_convention",
    "extract_surf_between",
    "extract_surf_mesh",
    "filter_points_in_mesh",
    "gen_pos_grid_inside",
    "get_deformed_nodes",
    "get_sim_dims",
    "get_sim_zero_axs",
    "is_mesh_2d",
    "is_sim_2D",
    "is_volume_mesh",
    "load_selection_recipe",
    "mask_coord_bounds",
    "plot_coord_selection",
    "plot_mesh_selection",
    "save_selection_recipe",
    "scale_length_units",
    "simdata_to_pyvista_vis",
]
