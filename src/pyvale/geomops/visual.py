# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""PyVista inspection of geometric selections."""

from collections.abc import Sequence

import numpy as np
import pyvista as pv

from pyvale.dataio.simdata import EMeshType, SimData
from pyvale.geomops.enums import EDim
from pyvale.geomops.mesh import _gen_pyvista_grid, simdata_to_pyvista_vis
from pyvale.geomops.selection import XYZ, CoordSelect, MeshSelect, _validate_points
from pyvale.geomops.visualbackend import _configure_windows_headless_backend


def create_geometry_plotter(
    *,
    off_screen: bool = False,
    shape: tuple[int, int] = (1, 1),
    theme: pv.themes.Theme | None = None,
    window_size: Sequence[int] | None = None,
    background: str | None = None,
) -> pv.Plotter:
    """Create a geometry plotter using the shared headless backend selection."""
    with _configure_windows_headless_backend(off_screen=off_screen):
        plotter = pv.Plotter(
            off_screen=off_screen,
            shape=shape,
            theme=theme,
            window_size=None if window_size is None else list(window_size),
        )
    if background is not None:
        plotter.renderer.set_background(background)
    return plotter


def plot_coord_selection(
    selection: CoordSelect | np.ndarray,
    *,
    source: SimData | np.ndarray | None = None,
    plotter: pv.Plotter | None = None,
    off_screen: bool = False,
    point_size: float = 10.0,
    selected_colour: str = "darkorange",
    source_colour: str = "lightgray",
    opacity: float = 0.4,
) -> pv.Plotter:
    """Show candidate points over optional geometry or a source point cloud."""
    coords = (
        selection.gen_coord_array()
        if isinstance(selection, CoordSelect)
        else _validate_points(selection)
    )
    if plotter is None:
        plotter = create_geometry_plotter(off_screen=off_screen)
    if isinstance(source, SimData):
        if source.connect:
            dimension = EDim.THREED if source.mesh_type is EMeshType.VOL else EDim.TWOD
            grid = simdata_to_pyvista_vis(source, dimension)
            if grid.n_points:
                plotter.add_mesh(grid, color=source_colour, opacity=opacity)
        else:
            _add_nodes(
                plotter, _validate_points(source.coords), source_colour, point_size
            )
    elif source is not None:
        _add_nodes(plotter, _validate_points(source), source_colour, point_size)
    _add_nodes(plotter, coords, selected_colour, point_size)
    return plotter


def plot_mesh_selection(
    selection: MeshSelect,
    *,
    coords: np.ndarray | None = None,
    plotter: pv.Plotter | None = None,
    off_screen: bool = False,
    selected_colour: str = "steelblue",
    deselected_colour: str = "lightgray",
    candidate_colour: str = "darkorange",
    selected_opacity: float = 1.0,
    deselected_opacity: float = 0.25,
    show_edges: bool = True,
    show_nodes: bool = True,
    clip_normal: XYZ | None = None,
    clip_origin: XYZ | None = None,
    point_size: float = 8.0,
) -> pv.Plotter:
    """Draw selected and deselected cells and nodes from the original masks.

    A clipping plane is applied to the displayed cell regions only.
    """
    points = _validate_points(selection.source.coords)
    nodes, elements = selection.get_masks()
    if plotter is None:
        plotter = create_geometry_plotter(off_screen=off_screen)

    if elements:
        mesh_type = selection.source.mesh_type
        if mesh_type not in (EMeshType.SURF, EMeshType.VOL):
            raise ValueError("The source must declare a surface or volume mesh.")
        dimension = EDim.THREED if mesh_type is EMeshType.VOL else EDim.TWOD
        grid = _gen_pyvista_grid(selection.source, dimension)
        origin = grid.center if clip_origin is None else clip_origin
        selected = np.concatenate(list(elements.values()))
        for mask, colour, opacity in (
            (~selected, deselected_colour, deselected_opacity),
            (selected, selected_colour, selected_opacity),
        ):
            if not np.any(mask):
                continue
            region = grid.extract_cells(mask)
            assert isinstance(region, pv.UnstructuredGrid)
            if clip_normal is not None:
                clipped = region.clip(normal=clip_normal, origin=origin)
                assert isinstance(clipped, pv.UnstructuredGrid)
                region = clipped
            if region.n_cells:
                plotter.add_mesh(
                    region, color=colour, opacity=opacity, show_edges=show_edges
                )

    if show_nodes:
        _add_nodes(plotter, points[~nodes], deselected_colour, point_size)
        _add_nodes(plotter, points[nodes], selected_colour, point_size)
    if coords is not None:
        _add_nodes(plotter, _validate_points(coords), candidate_colour, point_size)
    return plotter


def _add_nodes(
    plotter: pv.Plotter, coords: np.ndarray, colour: str, point_size: float
) -> None:
    if len(coords):
        plotter.add_points(
            coords, color=colour, point_size=point_size, render_points_as_spheres=True
        )
