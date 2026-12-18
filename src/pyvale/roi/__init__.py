"""Shared ROI shapes, GUI, file handling, and coordinate conversions."""

from .helpers import (
    circle,
    create_from_shapes,
    gui,
    load_mask,
    polygon,
    rect_boundary,
    rectangle,
    save_overlay,
)
from .gui import RegionOfInterest
from .roi import (
    Roi,
    RoiMaskFormat,
    Shape,
    build_roi_geometry,
    convert_mask_to_physical,
    convert_to_mask,
    convert_to_physical,
    generate_vfm_input_roi,
    load_roi_definition,
    load_yaml,
    parse_matchid_input_file,
    sample_at_physical,
    sample_at_pixel,
    save_mask,
    save_yaml,
)


__all__ = [
    "RegionOfInterest",
    "Roi",
    "RoiMaskFormat",
    "Shape",
    "build_roi_geometry",
    "circle",
    "convert_mask_to_physical",
    "convert_to_mask",
    "convert_to_physical",
    "create_from_shapes",
    "generate_vfm_input_roi",
    "gui",
    "load_mask",
    "load_roi_definition",
    "load_yaml",
    "parse_matchid_input_file",
    "polygon",
    "rect_boundary",
    "rectangle",
    "sample_at_physical",
    "sample_at_pixel",
    "save_mask",
    "save_overlay",
    "save_yaml",
]
