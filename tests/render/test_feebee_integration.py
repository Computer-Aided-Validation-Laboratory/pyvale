# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 The Computer Aided Validation Team
# ==============================================================================
"""End-to-end tests of Feebee's Python API and compiled renderer.

Failed test: Feebee does not byte-align odd-width rows in packed 12-bit TIFFs. TODO"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pyvale.feebee import Camera, RenderType, Scene, render_scene
from pyvale.feebee.rtmesh import RTMesh
from pyvale.feebee.rtoutputformat import (
    BitDepth,
    ChannelCount,
    ImageFormat,
    OutputFormat,
)
from pyvale.render import FeebeeConfig


IMAGE_WIDTH = 25
IMAGE_HEIGHT = 17
CENTER_PIXEL = (IMAGE_HEIGHT // 2, IMAGE_WIDTH // 2)
RGB_COLOUR = (255, 127, 0)
RGB_BMP = ImageFormat(
    output_format=OutputFormat.IMG_BMP_24BIT,
    channel_count=ChannelCount.RGB,
    grayscale=False,
)


def make_triangle_scene(
    camera_offsets: tuple[float, ...],
    frame_offsets: tuple[float, ...],
) -> Scene:
    """Create a front-facing unlit triangle and parallel pinhole cameras."""
    coordinates = np.array(((-0.3, -0.3, 0.0), (0.3, -0.3, 0.0), (0.0, 0.3, 0.0)))
    mesh = RTMesh(
        node_coords=coordinates,
        connectivity=np.array(((0, 1, 2),)),
        node_count=3,
        element_count=1,
    )
    displacements = np.zeros((len(frame_offsets), mesh.node_count, 3))
    displacements[:, :, 0] = np.asarray(frame_offsets)[:, None]
    mesh.add_temporal_displacement(displacements)
    mesh.set_surface(surface_fill=np.array((1.0, 0.5, 0.0)))

    scene = Scene()
    scene.add_rtmesh(mesh)
    for offset in camera_offsets:
        scene.add_camera(
            Camera(
                image_width=IMAGE_WIDTH,
                image_height=IMAGE_HEIGHT,
                camera_center=np.array((offset, 0.0, 1.0)),
                point_camera_target=np.array((offset, 0.0, 0.0)),
                angle_vertical_view=60.0,
            ),
        )
    return scene


@pytest.mark.parametrize("output_format", (
    OutputFormat.IMG_BMP_24BIT,
    OutputFormat.IMG_TIFF_8BIT,
))
def test_feebee_writes_rgb_images(
    tmp_path: Path,
    output_format: OutputFormat,
) -> None:
    """Check decoded shape, colour channels and scene background."""
    scene = make_triangle_scene((0.0,), (0.0,))
    image_format = ImageFormat(
        output_format=output_format,
        channel_count=ChannelCount.RGB,
        grayscale=False,
    )
    render_scene(
        IMAGE_HEIGHT, IMAGE_WIDTH, scene,
        FeebeeConfig(background_colour=np.zeros(3), output_dir=tmp_path),
        render_type=RenderType.STATIC,
        image_format=image_format,
        omp_thread_count=1,
    )

    image_path = tmp_path / f"rtimage_0_cam0{image_format.file_extension()}"
    with Image.open(image_path) as image:
        pixels = np.asarray(image)
    assert pixels.shape == (IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    assert pixels.dtype == np.uint8
    np.testing.assert_array_equal(pixels[CENTER_PIXEL], RGB_COLOUR)
    np.testing.assert_array_equal(pixels[0, 0], (0, 0, 0))


@pytest.mark.xfail(
    raises=OSError,
    strict=True,
    reason="Feebee does not byte-align odd-width rows in packed 12-bit TIFFs.",
)
def test_feebee_writes_odd_width_12_bit_tiff(tmp_path: Path) -> None:
    """Check that an odd-width monochrome TIFF preserves 12-bit samples."""
    scene = make_triangle_scene((0.0,), (0.0,))
    render_scene(
        IMAGE_HEIGHT, IMAGE_WIDTH, scene,
        FeebeeConfig(background_colour=np.ones(3), output_dir=tmp_path),
        render_type=RenderType.STATIC,
        image_format=ImageFormat(
            output_format=OutputFormat.IMG_TIFF_16BIT,
            bit_depth=BitDepth.BIT_12,
        ),
        omp_thread_count=1,
    )

    with Image.open(tmp_path / "rtimage_0_cam0.tiff") as image:
        pixels = np.asarray(image)
    assert pixels.shape == (IMAGE_HEIGHT, IMAGE_WIDTH)
    assert pixels.dtype == np.uint16
    assert pixels[0, 0] == 4095
    # The triangle's linear luminance is 0.2126 + 0.7152 * 0.5 = 0.5702.
    assert pixels[CENTER_PIXEL] == round(0.5702 * 4095)


def test_feebee_renders_each_frame_and_camera(tmp_path: Path) -> None:
    """Track a moving triangle across two cameras and check static frame selection."""
    offsets = (0.0, 0.75)
    render_requests = ((RenderType.DYNAMIC, None), (RenderType.STATIC, 1))
    for render_type, frame_index in render_requests:
        output_dir = tmp_path / render_type.name.lower()
        output_dir.mkdir()
        render_scene(
            IMAGE_HEIGHT, IMAGE_WIDTH, make_triangle_scene(offsets, offsets),
            FeebeeConfig(background_colour=np.zeros(3), output_dir=output_dir),
            render_type=render_type,
            frames_to_render=frame_index,
            image_format=RGB_BMP,
            omp_thread_count=1,
        )

    dynamic_dir = tmp_path / "dynamic"
    static_dir = tmp_path / "static"
    assert {path.name for path in dynamic_dir.iterdir()} == {
        "rtimage_0_cam0.bmp", "rtimage_0_cam1.bmp",
        "rtimage_1_cam0.bmp", "rtimage_1_cam1.bmp",
    }
    assert {path.name for path in static_dir.iterdir()} == {
        "rtimage_0_cam0.bmp", "rtimage_0_cam1.bmp",
    }
    for frame in range(2):
        for camera in range(2):
            with Image.open(dynamic_dir / f"rtimage_{frame}_cam{camera}.bmp") as image:
                pixels = np.asarray(image)
            expected = RGB_COLOUR if camera == frame else (0, 0, 0)
            np.testing.assert_array_equal(pixels[CENTER_PIXEL], expected)
            if frame == 1:
                with Image.open(static_dir / f"rtimage_0_cam{camera}.bmp") as image:
                    np.testing.assert_array_equal(np.asarray(image), pixels)
