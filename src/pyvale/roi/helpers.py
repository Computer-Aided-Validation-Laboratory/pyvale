"""Public ROI creation, conversion, GUI, and file functions."""

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .gui import RegionOfInterest
from .roi import (
    Roi,
    Shape,
    convert_to_physical,
    roi_from_gui,
)


def create_from_shapes(
    *shapes: Shape,
    seed: tuple[int, int] | None = None,
) -> Roi:
    """Create an ROI definition from shapes and an optional pixel seed."""
    indexed_shapes = tuple(
        replace(shape, index=index) for index, shape in enumerate(shapes)
    )
    return Roi(shapes=indexed_shapes, seed=seed)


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


def rect_boundary(
    background: str | Path | np.ndarray,
    *,
    left: int,
    right: int,
    top: int,
    bottom: int,
    seed: tuple[int, int] | None = None,
) -> Roi:
    """Create an inset rectangular pixel ROI with an optional seed."""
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
        ),
        seed=seed,
    )


def gui(
    background: str | Path | np.ndarray,
    *,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
    seed: tuple[int, int] | None = None,
) -> Roi:
    """Edit and return an ROI using an image or strain field as the backdrop.

    Supply calibrated ``x`` and ``y`` grids to return the edited ROI in
    physical coordinates. Without them, ROI coordinates remain pixel indices.
    Set ``seed`` to attach an RG seed in reference-image pixel coordinates.
    """
    if (x is None) != (y is None):
        raise ValueError("x and y coordinate grids must be supplied together.")

    editor = RegionOfInterest(background, require_seed=False)
    editor.interactive_selection()
    editor_state = editor._capture_editor_state()
    roi = roi_from_gui(editor_state.roi_entries)
    if not roi.shapes:
        raise ValueError("The GUI closed without any ROI shapes.")
    if seed is not None:
        roi = replace(roi, seed=seed)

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

