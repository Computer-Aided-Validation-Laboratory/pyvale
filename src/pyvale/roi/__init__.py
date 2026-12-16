"""Shared ROI shapes, GUI, file handling, and coordinate conversions."""

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .gui import RegionOfInterest
from .roi import (
    Roi,
    Shape,
    VfmInputRoiArtifacts,
    build_roi_geometry,
    convert_mask_to_physical_roi,
    convert_roi_definition_to_physical_coordinates,
    generate_vfm_input_roi,
    infer_vfm_input_roi_source_kind,
    load_roi_definition,
    load_roi_yaml,
    parse_matchid_input_file,
    rasterise_roi_definition,
    roi_definition_from_entries,
    sample_roi_definition_at_coordinates,
    sample_roi_definition_at_pixel_coordinates,
    sample_roi_mask_at_pixel_coordinates,
    write_mask_tiff,
    write_roi_yaml,
)


def load_yaml(path: str | Path) -> Roi:
    """Load an ROI definition from the shared or legacy DIC YAML format."""
    return load_roi_yaml(path)


def save_yaml(roi: Roi, path: str | Path) -> Path:
    """Save ROI shapes using the established YAML format."""
    return write_roi_yaml(roi, path)


def create_from_shapes(*shapes: Shape) -> Roi:
    """Create an ROI definition from an ordered sequence of shapes."""
    indexed_shapes = tuple(
        replace(shape, index=index) for index, shape in enumerate(shapes)
    )
    return Roi(shapes=indexed_shapes)


def rectangle(
    *,
    x: float,
    y: float,
    width: float,
    height: float,
    is_cutting: bool = False,
) -> Shape:
    """Create a rectangular ROI shape in the caller's coordinate system."""
    if width <= 0.0 or height <= 0.0:
        raise ValueError("Rectangle width and height must be positive.")
    return Shape(
        shape_type="rectangle",
        index=0,
        is_cutting=is_cutting,
        rectangle=(x, y, width, height),
    )


def circle(
    *,
    x: float,
    y: float,
    radius: float,
    is_cutting: bool = False,
) -> Shape:
    """Create a circular ROI shape in the caller's coordinate system."""
    if radius <= 0.0:
        raise ValueError("Circle radius must be positive.")
    return Shape(
        shape_type="circle",
        index=0,
        is_cutting=is_cutting,
        center=(x, y),
        radius=radius,
    )


def polygon(
    vertices: Iterable[tuple[float, float]],
    *,
    is_cutting: bool = False,
) -> Shape:
    """Create a polygonal ROI shape in the caller's coordinate system."""
    vertices = tuple(vertices)
    if len(vertices) < 3:
        raise ValueError("A polygon ROI must have at least three vertices.")
    return Shape(
        shape_type="polygon",
        index=0,
        is_cutting=is_cutting,
        vertices=vertices,
    )


def convert_to_mask(
    roi: Roi,
    *,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Rasterise ROI shapes to a boolean mask."""
    return rasterise_roi_definition(roi, image_shape=image_shape)


def convert_to_physical(
    roi: Roi,
    *,
    x: np.ndarray,
    y: np.ndarray,
    x_pixels: np.ndarray,
    y_pixels: np.ndarray,
) -> Roi:
    """Map a pixel-coordinate ROI onto calibrated physical coordinates."""
    return convert_roi_definition_to_physical_coordinates(
        roi,
        x=x,
        y=y,
        x_pixels=x_pixels,
        y_pixels=y_pixels,
    )


def rect_boundary(
    background: str | Path | np.ndarray,
    *,
    left: int,
    right: int,
    top: int,
    bottom: int,
) -> Roi:
    """Create a rectangular pixel ROI inset from the image boundaries."""
    editor = RegionOfInterest(background, require_seed=False)
    image_height, image_width = editor.ref_image.shape[:2]
    if min(left, right, top, bottom) < 0:
        raise ValueError("Boundary margins cannot be negative.")
    if left + right >= image_width or top + bottom >= image_height:
        raise ValueError("Boundary margins leave no pixels inside the ROI.")
    return create_from_shapes(
        rectangle(
            x=float(left),
            y=float(bottom),
            width=float(image_width - left - right),
            height=float(image_height - top - bottom),
        )
    )


def gui(
    background: str | Path | np.ndarray,
    *,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
) -> Roi:
    """Edit and return an ROI using an image or strain field as the backdrop.

    Supply calibrated ``x`` and ``y`` grids to return the edited ROI in
    physical coordinates. Without them, ROI coordinates remain pixel indices.
    """
    if (x is None) != (y is None):
        raise ValueError("x and y coordinate grids must be supplied together.")

    editor = RegionOfInterest(background, require_seed=False)
    editor.interactive_selection()
    editor_state = editor._capture_editor_state()
    roi = roi_definition_from_entries(editor_state.roi_entries)
    if not roi.shapes:
        raise ValueError("The GUI closed without any ROI shapes.")

    if x is None or y is None:
        return roi

    physical_x = np.asarray(x, dtype=np.float64)
    physical_y = np.asarray(y, dtype=np.float64)
    if (
        physical_x.shape != editor.ref_image.shape[:2]
        or physical_y.shape != editor.ref_image.shape[:2]
    ):
        raise ValueError("x and y must match the background image grid shape.")

    pixel_rows, pixel_columns = np.indices(physical_x.shape, dtype=np.float64)
    return convert_to_physical(
        roi,
        x=physical_x,
        y=physical_y,
        x_pixels=pixel_columns + 0.5,
        y_pixels=pixel_rows + 0.5,
    )


def load_mask(path: str | Path, *, binary: bool = False) -> np.ndarray:
    """Load a boolean ROI mask from a NumPy or text file."""
    mask_values = np.load(path) if binary else np.loadtxt(path, delimiter=" ")
    if not np.isin(mask_values, [0, 1]).all():
        raise ValueError("Loaded ROI mask contains values other than 0 and 1.")
    return np.asarray(mask_values, dtype=bool)


def save_mask(
    mask: np.ndarray,
    path: str | Path,
    *,
    binary: bool = False,
) -> Path:
    """Save a boolean ROI mask as NumPy binary or space-delimited text."""
    output_path = Path(path)
    if binary:
        if output_path.suffix != ".npy":
            output_path = Path(f"{output_path}.npy")
        np.save(output_path, np.asarray(mask, dtype=bool))
    else:
        np.savetxt(output_path, np.asarray(mask, dtype=bool), fmt="%d", delimiter=" ")
    return output_path


def save_overlay(
    background: str | Path | np.ndarray,
    roi_mask: np.ndarray,
    path: str | Path,
) -> Path:
    """Save the ROI mask blended over its background image or field."""
    if isinstance(background, (str, Path)):
        background_image = cv2.imread(str(background), cv2.IMREAD_UNCHANGED)
    else:
        background_image = np.asarray(background).copy()
    if background_image is None or background_image.shape[:2] != roi_mask.shape:
        raise ValueError("The ROI mask must match the background image shape.")
    if background_image.ndim == 2:
        background_image = cv2.cvtColor(
            cv2.normalize(background_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
            cv2.COLOR_GRAY2BGR,
        )
    elif background_image.ndim != 3 or background_image.shape[2] != 3:
        raise ValueError("Background must be a grayscale or three-channel image.")
    elif background_image.dtype != np.uint8:
        background_image = cv2.normalize(
            background_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )

    overlay = background_image.copy()
    overlay[np.asarray(roi_mask, dtype=bool)] = (0, 255, 0)
    blended_image = cv2.addWeighted(background_image, 0.6, overlay, 0.4, 0)
    output_path = Path(path)
    if not cv2.imwrite(str(output_path), blended_image):
        raise OSError(f"Could not save ROI overlay to '{output_path}'.")
    return output_path


__all__ = [
    "RegionOfInterest",
    "Roi",
    "Shape",
    "VfmInputRoiArtifacts",
    "build_roi_geometry",
    "circle",
    "convert_mask_to_physical_roi",
    "convert_roi_definition_to_physical_coordinates",
    "convert_to_mask",
    "convert_to_physical",
    "create_from_shapes",
    "generate_vfm_input_roi",
    "gui",
    "infer_vfm_input_roi_source_kind",
    "load_mask",
    "load_roi_definition",
    "load_roi_yaml",
    "load_yaml",
    "parse_matchid_input_file",
    "polygon",
    "rasterise_roi_definition",
    "rect_boundary",
    "rectangle",
    "roi_definition_from_entries",
    "sample_roi_definition_at_coordinates",
    "sample_roi_definition_at_pixel_coordinates",
    "sample_roi_mask_at_pixel_coordinates",
    "save_mask",
    "save_overlay",
    "save_yaml",
    "write_mask_tiff",
    "write_roi_yaml",
]
