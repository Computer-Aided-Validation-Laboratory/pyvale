# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from collections.abc import Mapping
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from pyvale.sensorsim import VisOptsSimSensors, create_pv_plotter


@dataclass(slots=True, kw_only=True)
class OptReconSnapshot:
    label: str
    truth: np.ndarray
    reconstructed: np.ndarray


def plot_opt_reconstruction(
    mesh: pv.DataSet,
    snapshots: tuple[OptReconSnapshot, ...],
    *,
    sample_time: float,
    vis_opts: VisOptsSimSensors | None = None,
) -> pv.Plotter:
    """Compare true, reconstructed, and absolute error values at mesh points."""
    if not snapshots:
        raise ValueError("Supply at least one reconstruction snapshot.")
    opts = vis_opts or VisOptsSimSensors(camera_position="iso", show_edges=False)
    plotter = create_pv_plotter(opts, shape=(len(snapshots), 3))
    for row, snapshot in enumerate(snapshots):
        truth, prediction = snapshot.truth, snapshot.reconstructed
        error = np.abs(prediction - truth)
        limits = (
            min(truth.min(), prediction.min()),
            max(truth.max(), prediction.max()),
        )
        for column, (title, values, colour_limits, colour_map) in enumerate(
            (
                ("Simulation truth", truth, limits, "viridis"),
                ("Reconstruction", prediction, limits, "viridis"),
                ("Absolute error", error, (0.0, error.max()), "magma"),
            )
        ):
            plotter.subplot(row, column)
            plotter.add_text(f"{title} · {sample_time:g} s", font_size=11)
            plotter.add_mesh(
                mesh,
                scalars=values,
                clim=colour_limits,
                cmap=colour_map,
                lighting=False,
                show_edges=opts.show_edges,
                show_scalar_bar=opts.colour_bar_show,
                scalar_bar_args={
                    "title": f"{snapshot.label} · {title}",
                    "n_labels": 4,
                    "fmt": "%.3g",
                    "width": 0.7,
                    "position_x": 0.15,
                    "position_y": 0.05,
                    "title_font_size": 12,
                    "label_font_size": 11,
                },
            )
            plotter.camera_position = opts.camera_position
            plotter.camera.zoom(0.85)
    plotter.link_views()
    return plotter


def plot_opt_sample_schedules(
    times: np.ndarray,
    trace: np.ndarray,
    schedules: Mapping[str, np.ndarray],
    *,
    trace_label: str,
) -> tuple[Figure, Axes]:
    """Overlay candidate acquisition schedules on a reference trace."""
    figure, axis = plt.subplots(layout="constrained")
    axis.plot(times, trace, color="black", label=trace_label)
    markers = ("o", "s", "x", "+")
    for index, (label, schedule) in enumerate(schedules.items()):
        axis.plot(
            schedule,
            np.interp(schedule, times, trace),
            markers[index % len(markers)],
            label=label,
        )
    axis.set(xlabel="Time (s)", ylabel=trace_label)
    axis.legend()
    return figure, axis


def plot_opt_metric_comparison(
    metrics: Mapping[str, Mapping[str, float]],
    *,
    limits: Mapping[str, float] | None = None,
) -> tuple[Figure, tuple[Axes, ...]]:
    """Compare layout scores in their native units with optional limits."""
    figure, grid = plt.subplots(
        1,
        len(metrics),
        squeeze=False,
        figsize=(4 * len(metrics), 4),
        layout="constrained",
    )
    axes = tuple(grid[0])
    for axis, (metric, scores) in zip(axes, metrics.items(), strict=True):
        axis.bar(tuple(scores), tuple(scores.values()))
        axis.set_ylabel(metric)
        axis.tick_params(axis="x", labelrotation=20)
        if limits is not None and metric in limits:
            axis.axhline(limits[metric], color="black", linestyle="--", label="Limit")
            axis.legend()
    return figure, axes
