# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Matplotlib plots for discrete optimisation history."""

from dataclasses import replace
from enum import Enum, auto

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure

from pyvale.sensoropt.engine import OptResult
from pyvale.sensoropt.history import EOptMoveKind, OptHistoryRun
from pyvale.sensorsim.sensorspoint import SensorsPoint
from pyvale.sensorsim.visualopts import PlotOptsGeneral, VisOptsSimSensors
from pyvale.sensorsim.visualsimsensors import add_sim_field
from pyvale.sensorsim.visualtools import create_pv_plotter, get_colour_lims


class EOptHistoryAxis(Enum):
    """Horizontal axis of an optimisation history plot."""

    ITERATION = auto()
    SCORED_CANDIDATES = auto()


def plot_opt_history(
    result: OptResult,
    *,
    plot_opts: PlotOptsGeneral | None = None,
    ax: Axes | None = None,
    x_axis: EOptHistoryAxis = EOptHistoryAxis.ITERATION,
    run_index: int | None = None,
) -> tuple[Figure, Axes]:
    """Plot one schedule search, defaulting to the returned solution's search."""
    run_index, run = _get_run(result, run_index)
    plot_opts = _resolve_plot_opts(plot_opts)
    if ax is None:
        figure, ax = plt.subplots(
            figsize=plot_opts.single_fig_size_landscape, dpi=plot_opts.resolution
        )
    else:
        figure = ax.get_figure()
        while isinstance(figure, SubFigure):
            figure = figure.figure
        assert isinstance(figure, Figure)

    x_values, x_label = _get_history_axis(run, x_axis)
    by_iteration = x_axis is EOptHistoryAxis.ITERATION
    current = [
        np.nan if step.current_objective is None else step.current_objective
        for step in run.steps
    ]
    best = [
        np.nan if step.best_objective is None else step.best_objective
        for step in run.steps
    ]
    ax.plot(
        x_values,
        current,
        marker=".",
        markersize=plot_opts.ms,
        linewidth=plot_opts.lw,
        label="Current objective",
    )
    ax.plot(
        x_values,
        best,
        linestyle="--",
        linewidth=plot_opts.lw,
        label="Lowest feasible objective",
    )
    selected = run.selected_step
    if selected is not None and selected.current_objective is not None:
        selected_x = selected.iteration if by_iteration else selected.num_scored
        label = (
            "Returned layout"
            if result.history is not None
            and run_index == result.history.selected_run_index
            else "Run selection"
        )
        ax.plot(
            selected_x,
            selected.current_objective,
            marker="o",
            markersize=plot_opts.ms * 1.5,
            linestyle="none",
            label=label,
        )

    _label_axes(ax, x_label, "Objective value", plot_opts)
    ax.legend(prop={"size": plot_opts.font_leg_size, "family": plot_opts.font_name})
    return figure, ax


class EOptTermScale(Enum):
    """Stage of the objective term used for plotting."""

    RAW = auto()
    NORMALISED = auto()
    WEIGHTED = auto()


def plot_opt_objective_terms(
    result: OptResult,
    *,
    scale: EOptTermScale = EOptTermScale.WEIGHTED,
    plot_opts: PlotOptsGeneral | None = None,
    x_axis: EOptHistoryAxis = EOptHistoryAxis.ITERATION,
    run_index: int | None = None,
) -> tuple[Figure, tuple[Axes, ...]]:
    """Plot the objective term values of each checkpointed layout."""
    _, run = _get_run(result, run_index)
    plot_opts = _resolve_plot_opts(plot_opts)
    x_values, x_label = _get_history_axis(run, x_axis)
    if not isinstance(scale, EOptTermScale):
        raise TypeError("scale must be an EOptTermScale.")
    assert result.history is not None
    labels = result.history.term_labels
    if not labels:
        raise ValueError("The search history has no objective term labels.")

    num_cols = min(3, len(labels))
    num_rows = (len(labels) + num_cols - 1) // num_cols
    width, height = plot_opts.single_fig_size_landscape
    figure, grid = plt.subplots(
        num_rows,
        num_cols,
        sharex=True,
        squeeze=False,
        figsize=(width * num_cols, height * num_rows),
        dpi=plot_opts.resolution,
        layout="constrained",
    )
    axes: list[Axes] = []
    for index, ax in enumerate(grid.flat):
        if index >= len(labels):
            figure.delaxes(ax)
            continue

        values: list[float] = []
        for step in run.steps:
            if not step.term_values:
                values.append(np.nan)
                continue
            term = step.term_values[index]
            match scale:
                case EOptTermScale.RAW:
                    values.append(term.raw)
                case EOptTermScale.NORMALISED:
                    values.append(term.normalised)
                case EOptTermScale.WEIGHTED:
                    values.append(term.weighted)

        ax.plot(x_values, values, marker=".", ms=plot_opts.ms, lw=plot_opts.lw)
        if run.selected_step is not None:
            selected_index = run.steps.index(run.selected_step)
            ax.plot(
                x_values[selected_index],
                values[selected_index],
                marker="o",
                ms=plot_opts.ms * 1.5,
                linestyle="none",
            )
        ax.set_title(
            labels[index],
            fontsize=plot_opts.font_head_size,
            fontfamily=plot_opts.font_name,
        )
        _label_axes(ax, x_label, f"{scale.name.title()} value", plot_opts)
        axes.append(ax)
    return figure, tuple(axes)


def plot_opt_search_counts(
    result: OptResult,
    *,
    plot_opts: PlotOptsGeneral | None = None,
    x_axis: EOptHistoryAxis = EOptHistoryAxis.ITERATION,
    run_index: int | None = None,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Plot selected sensor count and cumulative candidate outcomes."""
    _, run = _get_run(result, run_index)
    plot_opts = _resolve_plot_opts(plot_opts)
    x_values, x_label = _get_history_axis(run, x_axis)
    width, height = plot_opts.single_fig_size_landscape
    figure, (sensor_ax, candidate_ax) = plt.subplots(
        1,
        2,
        sharex=True,
        figsize=(2 * width, height),
        dpi=plot_opts.resolution,
        layout="constrained",
    )

    sensor_ax.plot(
        x_values,
        [
            np.nan if step.sensor_count is None else step.sensor_count
            for step in run.steps
        ],
        marker=".",
        ms=plot_opts.ms,
        lw=plot_opts.lw,
    )
    if run.selected_step is not None:
        selected_index = run.steps.index(run.selected_step)
        sensor_ax.plot(
            x_values[selected_index],
            run.selected_step.sensor_count,
            marker="o",
            ms=plot_opts.ms * 1.5,
            linestyle="none",
        )
    _label_axes(sensor_ax, x_label, "Sensors in current layout", plot_opts)

    for label, counts in (
        ("Considered", [step.num_considered for step in run.steps]),
        ("Scored", [step.num_scored for step in run.steps]),
        ("Input rejected", [step.num_input_rejected for step in run.steps]),
        ("Output rejected", [step.num_output_rejected for step in run.steps]),
    ):
        candidate_ax.plot(x_values, counts, label=label, lw=plot_opts.lw)
    _label_axes(candidate_ax, x_label, "Cumulative candidates", plot_opts)
    candidate_ax.legend(
        prop={"size": plot_opts.font_leg_size, "family": plot_opts.font_name}
    )
    return figure, (sensor_ax, candidate_ax)


def plot_opt_sensor_order(
    result: OptResult,
    *,
    sensor_array: SensorsPoint,
    sensor_key: str,
    comp_key: str,
    time_step: int = -1,
    vis_opts: VisOptsSimSensors | None = None,
) -> pv.Plotter:
    """Label accepted moves for one array on the selected run's simulation mesh."""
    _, run = _get_run(result, None)
    assert result.history is not None
    if result.history.selected_run_index is None:
        raise ValueError("The search returned no layout.")
    selected = result.sensor_data.get(sensor_key)
    moves = [move for move in run.moves if move.sensor_key == sensor_key]
    if selected is None and not moves:
        raise ValueError(f"No selected sensors or moves for array {sensor_key!r}.")

    opts = VisOptsSimSensors() if vis_opts is None else replace(vis_opts)
    sim_data = sensor_array.get_field().get_sim_data()
    if sim_data is None or sim_data.node_vars is None or not sim_data.connect:
        raise ValueError(
            "Sensor order plots require a simulation mesh and nodal field."
        )
    opts.colour_bar_lims = get_colour_lims(
        sim_data.node_vars[comp_key][:, time_step], opts.colour_bar_lims
    )
    plotter = create_pv_plotter(opts)
    add_sim_field(plotter, sensor_array, comp_key, time_step, opts)

    labels: dict[tuple[float, ...], list[str]] = {}
    removal_only = any(move.kind is EOptMoveKind.REMOVED for move in run.moves) and all(
        move.kind in (EOptMoveKind.START, EOptMoveKind.REMOVED) for move in moves
    )
    selected_iteration = (
        None if run.selected_step is None else run.selected_step.iteration
    )
    continued_after_selection = selected_iteration is not None and any(
        move.iteration > selected_iteration for move in moves
    )
    for move in moves:
        match move.kind:
            case EOptMoveKind.START:
                if removal_only:
                    continue
                label = "Start"
            case EOptMoveKind.PLACED:
                label = f"+{move.iteration}"
            case EOptMoveKind.REMOVED:
                label = f"-{move.iteration}"
            case EOptMoveKind.ROTATED:
                label = f"Turn {move.iteration}"
        labels.setdefault(move.position, []).append(label)

    if selected is not None and selected.positions is not None:
        for position in selected.positions:
            tags = labels.setdefault(tuple(position), [])
            if removal_only or continued_after_selection or not tags:
                tags.append("Kept")

    plotter.add_point_labels(
        np.array(list(labels)),
        [" / ".join(tags) for tags in labels.values()],
        font_size=opts.sens_label_font_size,
        shape_color=opts.sens_label_colour,
        point_color=opts.sens_colour_nom,
        point_size=opts.sens_point_size,
        render_points_as_spheres=True,
        always_visible=True,
    )
    # PyVista accepts named views such as the Sensorsim default "xy".
    plotter.camera_position = opts.camera_position  # pyright: ignore[reportAttributeAccessIssue]
    return plotter


def _get_run(result: OptResult, run_index: int | None) -> tuple[int, OptHistoryRun]:
    history = result.history
    if history is None or not history.runs:
        raise ValueError(
            "No search history is available. Set history_stride to record it."
        )
    if run_index is None:
        run_index = history.selected_run_index or 0
    if not 0 <= run_index < len(history.runs):
        raise ValueError("run_index must identify a recorded schedule search.")
    return run_index, history.runs[run_index]


def _resolve_plot_opts(plot_opts: PlotOptsGeneral | None) -> PlotOptsGeneral:
    if plot_opts is not None:
        return plot_opts
    # PlotOptsGeneral sets rc parameters when instantiated.
    with plt.rc_context():
        return PlotOptsGeneral()


def _get_history_axis(
    run: OptHistoryRun, x_axis: EOptHistoryAxis
) -> tuple[list[int], str]:
    match x_axis:
        case EOptHistoryAxis.ITERATION:
            return [step.iteration for step in run.steps], "Iteration"
        case EOptHistoryAxis.SCORED_CANDIDATES:
            return [step.num_scored for step in run.steps], "Scored candidates"
        case _:
            raise TypeError("x_axis must be an EOptHistoryAxis.")


def _label_axes(ax: Axes, x_label: str, y_label: str, opts: PlotOptsGeneral) -> None:
    ax.set_xlabel(x_label, fontsize=opts.font_ax_size, fontfamily=opts.font_name)
    ax.set_ylabel(y_label, fontsize=opts.font_ax_size, fontfamily=opts.font_name)
    ax.tick_params(labelsize=opts.font_tick_size)
