# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 The Computer Aided Validation Team
# ==============================================================================
"""End-to-end tests of Feebee's Python API and compiled renderer."""

from pathlib import Path

import numpy as np
import pytest
import riley
from PIL import Image
from scipy.spatial.transform import Rotation

from pyvale import render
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


def make_triangle_mesh(frame_offsets: tuple[float, ...], *, position_x: float = 0.0) -> RTMesh:
    """Create a front-facing unlit triangle with optional motion."""
    coordinates = np.array(((-0.3, -0.3, 0.0), (0.3, -0.3, 0.0), (0.0, 0.3, 0.0)))
    coordinates[:, 0] += position_x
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
    return mesh


def make_triangle_scene(
    camera_offsets: tuple[float, ...],
    frame_offsets: tuple[float, ...],
) -> Scene:
    """Create a triangle scene viewed by parallel pinhole cameras."""

    scene = Scene()
    scene.add_rtmesh(make_triangle_mesh(frame_offsets))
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


def test_feebee_renders_meshes_in_unbalanced_tlas() -> None:
    """An early leaf with a high mesh index keeps the correct BLAS."""
    # The isolated rightmost mesh forms a leaf before the three left meshes
    # have been split into their own leaves.
    offsets = (0.0, 0.9, 1.8, 7.0)
    scene = make_triangle_scene(offsets, (0.0,))
    for offset in offsets[1:]:
        scene.add_rtmesh(make_triangle_mesh((0.0,), position_x=offset))

    images = render_scene(
        IMAGE_HEIGHT, IMAGE_WIDTH, scene,
        FeebeeConfig(background_colour=np.zeros(3)),
        render_type=RenderType.STATIC, image_format=RGB_BMP, omp_thread_count=1,
        return_images=True,
    )

    assert images is not None
    for camera in range(len(offsets)):
        np.testing.assert_array_equal(images[0, camera][CENTER_PIXEL], (1.0, 0.5, 0.0))


def test_common_feebee_matches_native_images_and_files(tmp_path: Path) -> None:
    """Render identical moving geometry through the public and native APIs."""
    offsets = (0.0, 0.75)
    native_scene = make_triangle_scene(offsets, offsets)
    triangle = native_scene.coords_expanded[0][:, 0]
    material = render.FeebeeMaterial(render.EFeebeeMaterialType.UNLIT)
    common_mesh = render.Mesh3D(
        render.EElemType.TRI3,
        triangle[0],
        np.array(((0, 1, 2),)),
        render.FeebeeColourShader(np.array([[[1.0, 0.5, 0.0]]]), material),
        displacements=triangle - triangle[0],
    )
    pixel_pitch = 2 * np.tan(np.pi / 6) / IMAGE_HEIGHT
    cameras = [
        render.Camera(
            pixels_num=np.array((IMAGE_WIDTH, IMAGE_HEIGHT)),
            pixels_size=np.full(2, pixel_pitch),
            pos_world=np.array((offset, 0.0, 1.0)),
            roi_cent_world=np.array((offset, 0.0, 0.0)),
            rot_world=Rotation.identity(),
            focal_length=1.0,
            render_format=riley.RenderFormat.rgb,
        )
        for offset in offsets
    ]
    native_output = tmp_path / "native"
    native_output.mkdir()
    expected = render_scene(
        IMAGE_HEIGHT, IMAGE_WIDTH, native_scene,
        FeebeeConfig(background_colour=np.zeros(3), output_dir=native_output),
        image_format=RGB_BMP, omp_thread_count=1, return_images=True,
    )
    common_output = tmp_path / "common"
    renderer = render.Feebee(
        FeebeeConfig(background_colour=np.zeros(3), output_dir=common_output),
        omp_thread_count=1,
    )
    common_scene = render.Scene3D([common_mesh], cameras)
    result = renderer.render(common_scene)
    assert result.images is not None
    assert result.images.shape == (2, 2, IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    assert result.images.flags.c_contiguous
    np.testing.assert_allclose(result.images, expected, rtol=0.0, atol=1.0e-15)
    assert result.output_paths == tuple(
        common_output / f"rtimage_{frame}_cam{camera}.bmp"
        for frame in range(2)
        for camera in range(2)
    )
    for output_path in result.output_paths:
        native_file = native_output / output_path.name
        assert output_path.read_bytes() == native_file.read_bytes()
    np.testing.assert_array_equal(renderer.render(common_scene).images, result.images)


def test_feebee_adapter_selects_a_native_frame_and_writes_tiff(tmp_path: Path) -> None:
    """Render native objects through Scene3D without modifying their frame data."""
    moving_mesh = make_triangle_mesh((0.0, 0.75))
    stationary_mesh = make_triangle_mesh((0.0,))
    camera = Camera(
        image_width=IMAGE_WIDTH,
        image_height=IMAGE_HEIGHT,
        camera_center=np.array((0.75, 0.0, 1.0)),
        point_camera_target=np.array((0.75, 0.0, 0.0)),
        angle_vertical_view=60.0,
    )
    scene = render.Scene3D([moving_mesh, stationary_mesh], [camera])
    renderer = render.Feebee(
        FeebeeConfig(background_colour=np.zeros(3), output_dir=tmp_path),
        image_format=ImageFormat(output_format=OutputFormat.IMG_TIFF_8BIT),
        frame_index=1,
        omp_thread_count=1,
    )

    selected = renderer.render(scene)

    assert selected.images is not None
    assert selected.images.shape == (1, 1, IMAGE_HEIGHT, IMAGE_WIDTH, 1)
    assert selected.images[(0, 0, *CENTER_PIXEL, 0)] == pytest.approx(0.5702)
    assert selected.output_paths == (tmp_path / "rtimage_0_cam0.tiff",)
    with Image.open(selected.output_paths[0]) as image:
        assert np.asarray(image)[CENTER_PIXEL] == 145
    assert moving_mesh.timestep_count == 2
    assert stationary_mesh.timestep_count == 1
