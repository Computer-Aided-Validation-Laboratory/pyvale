# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import pyvista as pv

from pyvale.dataio import SimData
from pyvale.geomops import EDim, MeshSelect, plot_coord_selection, plot_mesh_selection
from pyvale.sensoropt.designspace import ConstrainSensSep, DesignSpace
from pyvale.sensoropt.sites import ConstrainSensSites
from pyvale.sensorsim import (
    SensorData,
    SensorDescriptor,
    VisOptsSimSensors,
    add_sensor_points_nom,
    create_pv_plotter,
    plot_sim_mesh,
)

_SENSOR_COLOURS = ("darkorange", "royalblue", "mediumvioletred", "teal")


def plot_opt_layout(
    layout: Mapping[str, SensorData],
    *,
    sim_data: SimData,
    spatial_dims: EDim,
    design_space: DesignSpace | None = None,
    mesh_selection: MeshSelect | None = None,
    gauge_axis_length: float | None = None,
    vis_opts: VisOptsSimSensors | None = None,
) -> pv.Plotter:
    """Plot selected sensors and optional installation geometry.

    Site acceptance is evaluated per sensor array. Wireframes show half the
    common minimum separation around each selected sensor, in mesh units.
    Pair-specific distances are listed separately. Gauge axes follow local X.
    """
    opts = VisOptsSimSensors(show_edges=False, sens_label_font_size=12)
    if vis_opts is not None:
        opts = vis_opts
    legend: dict[str, str] = {}
    if mesh_selection is None:
        plotter = plot_sim_mesh(sim_data, spatial_dims.value, opts)
    else:
        plotter = create_pv_plotter(opts)
        plot_mesh_selection(
            mesh_selection,
            plotter=plotter,
            show_edges=opts.show_edges,
            show_nodes=False,
        )
        legend["Mounting faces"] = "steelblue"

    spacing_limits: list[ConstrainSensSep] = []
    if design_space is not None:
        site_constraints = tuple(
            constraint
            for constraint in design_space.input_constraints
            if isinstance(constraint, ConstrainSensSites)
        )
        spacing_limits = [
            constraint
            for constraint in design_space.input_constraints
            if isinstance(constraint, ConstrainSensSep)
        ]
        site_status: dict[tuple[float, ...], set[bool]] = {}
        for key, sites in design_space.positions.items():
            allowed = np.ones(len(sites), dtype=bool)
            for constraint in site_constraints:
                residuals = constraint.eval({key: SensorData(positions=sites)})
                if residuals.size:
                    allowed &= residuals <= 0
            for position, accepted in zip(sites, allowed, strict=True):
                site_status.setdefault(tuple(position), set()).add(bool(accepted))
        for status, colour, label in (
            ({True}, "seagreen", "Candidate sites"),
            ({False}, "firebrick", "Excluded sites"),
            ({True, False}, "goldenrod", "Array-dependent sites"),
        ):
            points = [
                position
                for position, accepted in site_status.items()
                if accepted == status
            ]
            if points:
                plot_coord_selection(
                    np.asarray(points), plotter=plotter, selected_colour=colour
                )
                legend[label] = colour

    minimum = max(
        (constraint.min_distance for constraint in spacing_limits), default=0.0
    )
    pair_labels = [
        f"{first} / {second}: {distance:g}"
        for constraint in spacing_limits
        for (first, second), distance in constraint.pair_distances.items()
    ]
    if minimum or pair_labels:
        plotter.add_text(
            "\n".join([f"Minimum spacing: {minimum:g} (mesh units)", *pair_labels]),
            position="upper_left",
            font_size=10,
        )
    for index, (key, sensor_data) in enumerate(layout.items()):
        positions = sensor_data.positions
        if positions is None or not len(positions):
            continue
        colour = (
            opts.sens_colour_nom
            if len(layout) == 1
            else (_SENSOR_COLOURS[index % len(_SENSOR_COLOURS)])
        )
        add_sensor_points_nom(
            plotter,
            positions,
            SensorDescriptor(tag=f"{key} "),
            replace(opts, sens_colour_nom=colour),
        )
        if minimum and not pair_labels:
            for position in positions:
                if spatial_dims is EDim.TWOD:
                    clearance = pv.Polygon(radius=minimum / 2, n_sides=48, fill=False)
                    clearance.translate(position, inplace=True)
                else:
                    clearance = pv.Sphere(radius=minimum / 2, center=position)
                plotter.add_mesh(
                    clearance,
                    color=colour,
                    style="wireframe",
                    line_width=2 if spatial_dims is EDim.TWOD else 1,
                    opacity=0.65 if spatial_dims is EDim.TWOD else 0.25,
                )
        if gauge_axis_length is not None and sensor_data.angles is not None:
            directions = np.array(
                [angle.apply((1.0, 0.0, 0.0)) for angle in sensor_data.angles]
            )
            if len(directions) == 1:
                directions = np.broadcast_to(directions, positions.shape)
            endpoints = 0.5 * gauge_axis_length * directions
            segments = np.stack((positions - endpoints, positions + endpoints), axis=1)
            plotter.add_lines(
                segments.reshape(-1, 3),
                color=colour,
                width=4,
            )

    if legend:
        plotter.add_legend(list(legend.items()), size=(0.29, 0.12), face="circle")
    plotter.camera_position = opts.camera_position
    return plotter
