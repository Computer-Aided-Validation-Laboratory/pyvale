# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import enum
import platform
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib as plt
import numpy as np


@dataclass(slots=True)
class PlotOptsGeneral:
    aspect_ratio: float = 1.62

    single_fig_scale: float = 0.5

    resolution: float = 300.0

    font_def_weight: str = "normal"

    font_def_size: float = 8.0

    font_tick_size: float = 8.0

    font_head_size: float = 9.0

    font_ax_size: float = 8.0

    font_leg_size: float = 8.0

    ms: float = 3.2

    lw: float = 0.8

    cmap_seq: str = "viridis"

    cmap_div: str = "RdBu"

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # These are in inches because of matplotlib
    a4_width: float = 8.25

    a4_height: float = 11.75

    a4_margin_width: float = 0.5

    a4_margin_height: float = 0.5

    font_name: str = field(init=False)

    a4_print_width: float = field(init=False)

    a4_print_height: float = field(init=False)

    single_fig_size_square: tuple[float, float] = field(init=False)

    single_fig_size_portrait: tuple[float, float] = field(init=False)

    single_fig_size_landscape: tuple[float, float] = field(init=False)

    colors_num: int = field(init=False)

    def __post_init__(self) -> None:

        self.font_name = "Arial"
        if platform.system() == "Linux":
            self.font_name = "Liberation Sans"

        self.a4_print_width = self.a4_width - 2 * self.a4_margin_width
        self.a4_print_height = self.a4_height - 2 * self.a4_margin_height

        self.single_fig_size_square = (
            self.a4_print_width * self.single_fig_scale,
            self.a4_print_width * self.single_fig_scale,
        )

        self.single_fig_size_portrait = (
            self.a4_print_width * self.single_fig_scale / self.aspect_ratio,
            self.a4_print_width * self.single_fig_scale,
        )
        self.single_fig_size_landscape = (
            self.a4_print_width * self.single_fig_scale,
            self.a4_print_width * self.single_fig_scale / self.aspect_ratio,
        )

        self.colors_num = len(self.colors)

        plt.rc("font", size=self.font_def_size)
        plt.rc("axes", titlesize=self.font_def_size)


@dataclass(slots=True)
class TraceOptsSensor:
    legend_loc: str | None = "best"

    x_label: str = r"x [$mm$]"

    y_label: str = r"y [$mm$]"

    z_label: str = r"z [$mm$]"

    time_label: str = r"Time, $t$ [$s$]"

    truth_line: str | None = "-"

    sim_line: str | None = None

    meas_line: str = "--+"

    total_sensors: int = 1000

    sensors_to_plot: np.ndarray | None = None

    time_min_max: tuple[float, float] | None = None

    sensors_per_plot: int | None = None

    one_line: bool | None = None


class EExpVisCentre(enum.Enum):
    MEAN = enum.auto()

    MEDIAN = enum.auto()


class EExpVisBounds(enum.Enum):
    MINMAX = enum.auto()

    QUARTILE = enum.auto()

    MAD = enum.auto()

    STD = enum.auto()


@dataclass(slots=True)
class TraceOptsExperiment:
    legend_loc: str | None = "best"

    x_label: str = r"x [$mm$]"

    y_label: str = r"y [$mm$]"

    z_label: str = r"z [$mm$]"

    time_label: str = r"Time, $t$ [$s$]"

    truth_line: str | None = "-"

    sim_line: str | None = None

    exp_centre_line: str = "--"

    exp_marker_line: str = "+"

    sensors_to_plot: np.ndarray | None = None

    time_min_max: tuple[float, float] | None = None

    centre: EExpVisCentre = EExpVisCentre.MEAN

    fill_between: EExpVisBounds | None = EExpVisBounds.MINMAX

    fill_scale: float = 1.0

    plot_all_exp_points: bool = False


@dataclass(slots=True)
class VisOptsSimSensors:
    # pyvista ops
    window_size_px: tuple[int, int] = (1280, 800)

    camera_position: np.ndarray | str = "xy"

    show_edges: bool = True

    interactive: bool = True

    font_colour: str = "black"

    background_colour: str = "white"

    time_label_pos: str | None = "upper_left"

    time_label_font_size: int = 12

    colour_bar_show: bool = True

    colour_bar_font_size: int = 18

    colour_bar_lims: tuple[float, float] | None = None

    colour_bar_vertical: bool = True

    # pyvale ops
    show_perturbed_pos: bool = True

    sens_colour_nom: str = "red"

    sens_colour_pert: str = "blue"

    sens_point_size: float = 20.0

    sens_label_font_size: int = 30

    sens_label_colour: str = "grey"


class EImageType(enum.Enum):
    PNG = enum.auto()
    SVG = enum.auto()


@dataclass(slots=True)
class VisOptsImageSave:
    path: Path | None = None
    image_type: EImageType = EImageType.PNG
    transparent_background: bool = False


class EAnimationType(enum.Enum):
    MP4 = enum.auto()
    GIF = enum.auto()


@dataclass(slots=True)
class VisOptsAnimation:
    frames_per_second: float = 10.0
    off_screen: bool = False
    save_animation: EAnimationType | None = None
    save_path: Path | None = None
