# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import math
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

from pyvale.sensorsim.sensorarray import resolve_sample_times
from pyvale.sensorsim.sensorspoint import SensorsPoint
from pyvale.sensorsim.visualopts import PlotOptsGeneral, TraceOptsSensor


def plot_time_traces(
    sensor_array: SensorsPoint,
    comp_key: str | None = None,
    *,
    trace_opts: TraceOptsSensor | None = None,
    plot_opts: PlotOptsGeneral | None = None,
) -> tuple[Figure, list[Axes]]:
    if trace_opts is None:
        trace_opts = TraceOptsSensor()
    if plot_opts is None:
        plot_opts = PlotOptsGeneral()
    if trace_opts.total_sensors <= 0:
        raise ValueError("total_sensors must be positive.")
    if trace_opts.sensors_per_plot is not None and trace_opts.sensors_per_plot <= 0:
        raise ValueError("sensors_per_plot must be positive.")
    legend_location = None
    if trace_opts.legend_loc is not None:
        legend_location = Legend.codes.get(trace_opts.legend_loc)
        if legend_location is None:
            raise ValueError(f"Unknown legend location {trace_opts.legend_loc!r}.")

    sensor_data = sensor_array.get_sensor_data()
    positions = sensor_data.positions
    if positions is None or len(positions) == 0:
        raise ValueError("At least one sensor is required to plot time traces.")
    num_sensors = len(positions)
    if trace_opts.sensors_to_plot is None:
        step = math.ceil(num_sensors / trace_opts.total_sensors)
        sensor_indices = range(0, num_sensors, step)
    else:
        sensor_numbers = np.asarray(trace_opts.sensors_to_plot)
        if (
            sensor_numbers.ndim != 1
            or not sensor_numbers.size
            or sensor_numbers.dtype.kind not in "iu"
            or np.any(sensor_numbers < 1)
            or np.any(sensor_numbers > num_sensors)
        ):
            raise ValueError("Select sensor numbers from 1 through the sensor count.")
        # Plot options use one-based sensor numbers. Array indices are zero-based.
        sensor_indices = sensor_numbers.astype(np.intp, copy=False) - 1

    field = sensor_array.get_field()
    sample_times = resolve_sample_times(sensor_data, field)
    if sample_times.size == 0:
        raise ValueError("At least one sample time is required to plot time traces.")
    channel_key = sensor_array.get_channel_keys()[0] if comp_key is None else comp_key
    channel_index = sensor_array.get_channel_index(channel_key)
    measurements = sensor_array.get_measurements()
    integrator = sensor_array.get_error_integrator()
    measured_times = sample_times
    if integrator is not None:
        perturbed_times = integrator.get_sens_data_accumulated().sample_times
        if perturbed_times is not None:
            measured_times = perturbed_times

    simulated_times = (
        field.get_time_steps() if trace_opts.sim_line is not None else None
    )
    simulated = None
    if simulated_times is not None:
        simulated = sensor_array.sample_channels(
            replace(sensor_data, sample_times=None)
        )
    truth = sensor_array.get_truth() if trace_opts.truth_line is not None else None

    sensors_per_plot = trace_opts.sensors_per_plot or len(sensor_indices)
    sensors_per_plot = min(sensors_per_plot, 10)
    num_plots = math.ceil(len(sensor_indices) / sensors_per_plot)
    if trace_opts.one_line:
        rows, columns = 1, num_plots
    else:
        columns = math.ceil(math.sqrt(num_plots))
        rows = math.ceil(num_plots / columns)
    figure, axes_grid = plt.subplots(
        rows,
        columns,
        squeeze=False,
        figsize=plot_opts.single_fig_size_landscape,
        layout="constrained",
    )
    figure.set_dpi(plot_opts.resolution)
    axes: list[Axes] = list(axes_grid.flat)
    sensor_tags = sensor_array.get_descriptor().create_sensor_tags(num_sensors)
    measurement_lines: list[list[Line2D]] = [[] for _ in range(num_plots)]
    reference_traces = (
        (simulated_times, simulated, trace_opts.sim_line),
        (sample_times, truth, trace_opts.truth_line),
    )
    for plot_index, sensor_index in enumerate(sensor_indices):
        axis_index = plot_index // sensors_per_plot
        axis = axes[axis_index]
        color = plot_opts.colors[plot_index % plot_opts.colors_num]
        for times, traces_values, style in reference_traces:
            if times is None or traces_values is None or style is None:
                continue
            axis.plot(
                times,
                traces_values[sensor_index, channel_index, :],
                style,
                linewidth=plot_opts.lw,
                markersize=plot_opts.ms,
                color=color,
            )
        (line,) = axis.plot(
            measured_times,
            measurements[sensor_index, channel_index, :],
            trace_opts.meas_line,
            label=sensor_tags[sensor_index],
            linewidth=plot_opts.lw,
            markersize=plot_opts.ms,
            color=color,
        )
        measurement_lines[axis_index].append(line)

    time_limits = trace_opts.time_min_max
    if time_limits is None:
        time_limits = (
            float(min(sample_times.min(), measured_times.min())),
            float(max(sample_times.max(), measured_times.max())),
        )

    for axis, handles in zip(axes[:num_plots], measurement_lines, strict=True):
        axis.set_xlabel(
            trace_opts.time_label,
            fontsize=plot_opts.font_ax_size,
            fontname=plot_opts.font_name,
        )
        axis.set_ylabel(
            sensor_array.get_channel_label(channel_key),
            fontsize=plot_opts.font_ax_size,
            fontname=plot_opts.font_name,
        )
        if time_limits[0] != time_limits[1]:
            axis.set_xlim(time_limits)
        if legend_location is not None:
            axis.legend(
                handles=handles,
                fontsize=plot_opts.font_leg_size,
                loc=legend_location,
                bbox_to_anchor=(1, 1),
            )
        axis.grid(True)
    for axis in axes[num_plots:]:
        axis.set_visible(False)
    return figure, axes
