# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from dataclasses import replace

import numpy as np
import pyvista as pv

from pyvale.sensorsim.sensorspoint import SensorsPoint
from pyvale.sensorsim.visualopts import VisOptsAnimation, VisOptsSimSensors
from pyvale.sensorsim.visualsimsensors import plot_point_sensors_on_sim
from pyvale.sensorsim.visualtools import get_colour_lims, set_animation_writer


def animate_sim_with_sensors(
    sensor_array: SensorsPoint,
    component: str,
    *,
    time_steps: np.ndarray | None = None,
    vis_opts: VisOptsSimSensors | None = None,
    anim_opts: VisOptsAnimation | None = None,
) -> pv.Plotter:
    if vis_opts is None:
        vis_opts = VisOptsSimSensors()
    if anim_opts is None:
        anim_opts = VisOptsAnimation()

    field = sensor_array.get_field()
    simulation = field.get_sim_data()
    simulation_times = simulation.time
    if simulation_times is None or not simulation_times.size:
        raise ValueError("Animation requires simulation time steps.")
    if simulation.node_vars is None or component not in simulation.node_vars:
        raise ValueError(f"Simulation has no nodal component {component!r}.")
    field_values = simulation.node_vars[component]

    if time_steps is None:
        frame_indices = np.arange(simulation_times.size)
    else:
        frame_indices = np.asarray(time_steps)
        if (
            frame_indices.ndim != 1
            or not frame_indices.size
            or frame_indices.dtype.kind not in "iu"
            or np.any(frame_indices >= simulation_times.size)
            or np.any(frame_indices < 0)
        ):
            raise ValueError("Animation frames must be valid simulation time indices.")

    vis_opts = replace(
        vis_opts,
        interactive=vis_opts.interactive and not anim_opts.off_screen,
        colour_bar_lims=get_colour_lims(
            field_values[:, frame_indices], vis_opts.colour_bar_lims
        ),
    )
    plotter = plot_point_sensors_on_sim(
        sensor_array, component, time_step=int(frame_indices[0]), vis_opts=vis_opts
    )
    grid = field.get_visualiser()
    descriptor = sensor_array.get_descriptor()
    plotter.show(auto_close=False, interactive=False)
    set_animation_writer(plotter, replace(anim_opts))

    for frame_index in frame_indices:
        grid[component] = field_values[:, frame_index]
        if vis_opts.time_label_pos is not None:
            plotter.add_text(
                f"Time: {simulation_times[frame_index]} {descriptor.time_units}",
                position=vis_opts.time_label_pos,
                font_size=vis_opts.time_label_font_size,
                name="time-label",
            )
        if anim_opts.save_animation is not None:
            plotter.write_frame()

    plotter.show(auto_close=False, interactive=vis_opts.interactive)
    return plotter
