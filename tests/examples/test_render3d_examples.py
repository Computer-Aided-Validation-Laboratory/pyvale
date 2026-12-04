# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 The Computer Aided Validation Team
# ==============================================================================

"""Smoke tests for the documented 3D render gallery examples."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from pyvale import render

_BLENDER_REQUIRED = pytest.mark.skipif(
    not render.blender_available(),
    reason="The optional Blender backend is unavailable.",
)
_FEEBEE_BLENDER_MARKS = (pytest.mark.blender, _BLENDER_REQUIRED)

_RILEY_EXAMPLES = (
    pytest.param(
        "render3d/ex1a_riley_quickstart.py",
        "pyvale-output/render3d_ex1a_riley_quickstart/"
        "cam0_frame0_field0.bmp",
    ),
    pytest.param(
        "render3d/ex1b_riley_procedural_quickstart.py",
        "pyvale-output/render3d_ex1b_riley_procedural_quickstart/"
        "cam0_frame0_field0.bmp",
    ),
    pytest.param(
        "render3d/ex1c_riley_shaderpipe_quickstart.py",
        "pyvale-output/render3d_ex1c_riley_shaderpipe_quickstart/"
        "modulated/cam0_frame0_field0.bmp",
    ),
    pytest.param(
        "render3d/ex1d_riley_dic_from_exodus.py",
        "pyvale-output/render3d_ex1d_riley_dic_from_exodus/"
        "cam0_frame0_field0.bmp",
    ),
    pytest.param(
        "render3d/ex1e_riley_stereocal.py",
        "pyvale-output/render3d_ex1e_riley_stereocal/"
        "cam0_frame0_field0.bmp",
    ),
    pytest.param(
        "render3d/ex1f_riley_diciruq.py",
        "pyvale-output/render3d_ex1f_riley_diciruq/"
        "cam1_frame0_field0.tiff",
    ),
    pytest.param(
        "render3d/ex1g_riley_cameramodels.py",
        "pyvale-output/render3d_ex1g_riley_cameramodels/"
        "cam2_frame0_field0.bmp",
    ),
)

_BLENDER_EXAMPLES = (
    pytest.param(
        "render3d/ex2a_blender_scene.py",
        "pyvale-output/render3d_ex2a_blender_scene/images/"
        "blenderimage_0.tiff",
    ),
    pytest.param(
        "render3d/ex2b_blender_deformation.py",
        "pyvale-output/render3d_ex2b_blender_deformation/images/"
        "blenderimage_0.tiff",
    ),
    pytest.param(
        "render3d/ex2c_blender_stereo.py",
        "pyvale-output/render3d_ex2c_blender_stereo/images/"
        "blenderimage_0_1.tiff",
    ),
    pytest.param(
        "render3d/ex2d_blender_calibration.py",
        "pyvale-output/render3d_ex2d_blender_calibration/calibration/"
        "calibration.yaml",
    ),
    pytest.param(
        "render3d/ex2e_blender_stereo_deformation.py",
        "pyvale-output/render3d_ex2e_blender_stereo_deformation/images/"
        "blenderimage_0_1.tiff",
    ),
    pytest.param(
        "render3d/ex2f_blender_calibration_target.py",
        "pyvale-output/render3d_ex2f_blender_calibration_target/"
        "calimages/blendercal_1_1.tiff",
    ),
)

_FEEBEE_EXAMPLES = (
    pytest.param(
        "render3d/ex3a_feebee_basic_scene.py",
        ("rtimage_0_cam0.bmp",),
        marks=pytest.mark.data,
    ),
    pytest.param(
        "render3d/ex3b_feebee_element_types.py",
        ("rtimage_0_cam0.bmp",),
        marks=pytest.mark.data,
    ),
    pytest.param(
        "render3d/ex3c_feebee_texturing_and_samplers.py",
        ("rtimage_0_cam0.bmp",),
        marks=(*_FEEBEE_BLENDER_MARKS, pytest.mark.data),
    ),
    pytest.param(
        "render3d/ex3d_feebee_positioning_and_mixed_scene.py",
        ("rtimage_0_cam0.bmp",),
        marks=(*_FEEBEE_BLENDER_MARKS, pytest.mark.data),
    ),
    pytest.param(
        "render3d/ex3e_feebee_materials_and_shading.py",
        ("rtimage_0_cam0.bmp",),
        marks=pytest.mark.data,
    ),
    pytest.param(
        "render3d/ex3f_feebee_nested_refraction.py",
        ("rtimage_0_cam0.bmp",),
        marks=(*_FEEBEE_BLENDER_MARKS, pytest.mark.data, pytest.mark.example_slow),
    ),
    pytest.param(
        "render3d/ex3g_feebee_dynamic_deformation.py",
        (
            "rtimage_0_cam0.tiff",
            "rtimage_1_cam0.tiff",
            "rtimage_2_cam0.tiff",
            "rtimage_3_cam0.tiff",
        ),
        marks=(*_FEEBEE_BLENDER_MARKS, pytest.mark.data),
    ),
    pytest.param(
        "render3d/ex3h_feebee_output_formats_and_cameras.py",
        (
            "stereo_tiff8/rtimage_0_cam0.tiff",
            "stereo_tiff8/rtimage_0_cam1.tiff",
            "thin_lens_dof/rtimage_0_cam0.bmp",
        ),
        marks=(*_FEEBEE_BLENDER_MARKS, pytest.mark.data),
    ),
    pytest.param(
        "render3d/ex3i_feebee_quadratic_bunny.py",
        (
            "speckled_bunny_automatic/rtimage_0_cam0.bmp",
            "speckled_bunny/rtimage_0_cam0.bmp",
            "flying_bunnies/rtimage_0_cam0.bmp",
        ),
        marks=_FEEBEE_BLENDER_MARKS,
    ),
)


@pytest.mark.example
@pytest.mark.parametrize(("example", "output"), _RILEY_EXAMPLES)
def test_render3d_example(
    run_example: Callable[..., Path],
    example: str,
    output: str,
) -> None:
    """Each non-Blender 3D render gallery example runs and writes its result."""
    run_example(example, (output,), timeout=300.0)


@pytest.mark.example
@pytest.mark.blender
@_BLENDER_REQUIRED
@pytest.mark.parametrize(("example", "output"), _BLENDER_EXAMPLES)
def test_blender_render3d_example(
    run_example: Callable[..., Path],
    example: str,
    output: str,
) -> None:
    """Run each Blender gallery example when the optional backend is present."""
    work_dir = run_example(example, (output,), timeout=300.0)

    if example.endswith("ex2f_blender_calibration_target.py"):
        images = tuple(
            (
                work_dir
                / "pyvale-output"
                / "render3d_ex2f_blender_calibration_target"
                / "calimages"
            ).glob("*.tiff")
        )
        assert len(images) == 10


@pytest.mark.example
@pytest.mark.parametrize(("example", "outputs"), _FEEBEE_EXAMPLES)
def test_feebee_render3d_example(
    run_example: Callable[..., Path],
    example: str,
    outputs: tuple[str, ...],
) -> None:
    """Run each Feebee gallery example and check its rendered files."""
    output_root = Path("pyvale-output") / "render3d" / Path(example).stem
    run_example(example, tuple((output_root / output).as_posix() for output in outputs))
