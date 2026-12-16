# ============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 Sceptical Rabbit (Lloyd Fletcher)
# ============================================================================
"""Contract tests for the Feebee renderer."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pyvale import render


def make_camera() -> render.Camera:
    """Create a small valid perspective camera."""
    return render.Camera(
        pixels_num=np.array((16, 16)),
        pixels_size=np.array((0.1, 0.1)),
        pos_world=np.array((0.0, 0.0, 2.0)),
        rot_world=Rotation.identity(),
        roi_cent_world=np.zeros(3),
        focal_length=1.0,
    )


def make_mesh(shader: object) -> render.Mesh3D:
    """Create a valid front-facing triangular render mesh."""
    return render.Mesh3D(
        render.EElemType.TRI3,
        np.array(((-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (0.0, 1.0, 0.0))),
        np.array(((0, 1, 2),)),
        shader,
    )


def test_feebee_renders_validated_scene_to_memory() -> None:
    """The public renderer returns a common, in-memory image stack."""
    material = render.FeebeeMaterial(render.EFeebeeMaterialType.UNLIT)
    shader = render.FeebeeColourShader(np.ones((1, 1, 3)), material)
    scene = render.Scene3D([make_mesh(shader)], [make_camera()])

    config = render.FeebeeConfig(max_depth=1)
    result = render.Feebee(config, omp_thread_count=1).render(scene)

    assert result.images is not None
    assert result.images.shape == (1, 1, 16, 16, 1)
    assert result.images.dtype == np.float64
    assert result.images[0, 0, 8, 8, 0] == pytest.approx(1.0)
    assert result.output_paths == ()


def test_feebee_renders_quadratic_textured_mesh() -> None:
    """Convert nodal UVs and floating-point texture values for a TRI6 mesh."""
    material = render.FeebeeMaterial(render.EFeebeeMaterialType.UNLIT)
    corners = np.array(((-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (0.0, 1.0, 0.0)))
    mids = (corners + corners[[1, 2, 0]]) * 0.5
    coords = np.concatenate((corners, mids))
    uvs = (coords[:, :2] + 1.0) * 0.5
    shader = render.FeebeeTextureShader(uvs, np.full((4, 4), 0.25), material)
    mesh = render.Mesh3D(render.EElemType.TRI6, coords, np.arange(6)[None, :], shader)
    scene = render.Scene3D([mesh], [make_camera()])

    result = render.Feebee(omp_thread_count=1).render(scene)

    assert result.images is not None
    assert result.images[0, 0, 8, 8, 0] == pytest.approx(0.25)


def test_feebee_renders_colour_animation_without_geometry_motion() -> None:
    """Replicate static geometry when face colours define the frame count."""
    material = render.FeebeeMaterial(render.EFeebeeMaterialType.UNLIT)
    colours = np.broadcast_to(np.array((0.25, 0.75))[:, None, None], (2, 1, 3))
    mesh = make_mesh(render.FeebeeColourShader(colours, material))
    scene = render.Scene3D([mesh], [make_camera()])

    result = render.Feebee(omp_thread_count=1).render(scene)

    assert result.images is not None
    assert result.images.shape == (2, 1, 16, 16, 1)
    np.testing.assert_allclose(result.images[:, 0, 8, 8, 0], (0.25, 0.75))


def test_feebee_projects_rolled_thin_lens_camera() -> None:
    """Respect non-square pixels and an offset principal point at the focus plane."""
    camera = make_camera()
    camera.rot_world = Rotation.from_euler("z", 90, degrees=True)
    camera.pixels_size = np.array((0.1, 0.05))
    camera.c0 = 6.5
    camera.c1 = 7.5
    camera.fstop = 2.0
    material = render.FeebeeMaterial(render.EFeebeeMaterialType.UNLIT)
    mesh = make_mesh(render.FeebeeColourShader(np.ones((1, 1, 3)), material))
    mesh.coords *= (0.2, 0.3, 1.0)
    mesh.coords += (0.4, 0.8, 0.0)

    config = render.FeebeeConfig(background_colour=np.zeros(3))
    result = render.Feebee(config, omp_thread_count=1).render(
        render.Scene3D([mesh], [camera]),
    )

    assert result.images is not None
    assert result.images[0, 0, 11, 10, 0] == pytest.approx(1.0)
    assert result.images[0, 0, 7, 6, 0] == 0.0


def test_feebee_aggregates_unsupported_scene_features() -> None:
    """Feebee rejects invalid material and explicit lights before rendering."""
    material = render.FeebeeMaterial(
        material_type=render.EFeebeeMaterialType.REFRACTIVE,
    )
    shader = render.FeebeeColourShader(np.ones((1, 1, 3)), material)
    light = render.Light(
        render.ELightType.POINT,
        np.zeros(3),
        np.array((0.0, 0.0, -1.0)),
        1.0,
    )

    with pytest.raises(render.RenderInputError) as exception:
        render.Feebee().verify_input(
            render.Scene3D(
                (make_mesh(shader),),
                (make_camera(),),
                (light,),
            )
        )

    assert {issue.code for issue in exception.value.issues} == {
        "UNSUPPORTED",
        "VALUE",
    }


def test_feebee_checks_higher_order_connectivity() -> None:
    """Feebee detects topology data that disagrees with its element type."""
    mesh = make_mesh(render.FeebeeColourShader(np.ones((1, 1, 3))))
    mesh.element_type = render.EElemType.QUAD9

    with pytest.raises(render.RenderInputError, match="9 nodes"):
        render.Feebee().verify_input(render.Scene3D([mesh], [make_camera()]))


def test_feebee_config_rejects_negative_print_level() -> None:
    """Informational output cannot be configured below silent mode."""
    assert render.FeebeeConfig().print_level == 1
    shader = render.FeebeeColourShader(np.ones((1, 1, 3)))
    config = render.FeebeeConfig(print_level=-1)

    with pytest.raises(render.RenderInputError, match="print_level"):
        render.Feebee(config).verify_input(
            render.Scene3D([make_mesh(shader)], [make_camera()]),
        )


def test_feebee_texture_shader_accepts_nodal_uvs() -> None:
    """Feebee accepts its backend-owned texture shader representation."""
    shader = render.FeebeeTextureShader(
        np.array(((0.0, 0.0), (1.0, 0.0), (0.5, 1.0))),
        np.ones((4, 4)),
    )

    render.Feebee().verify_input(
        render.Scene3D(
            (make_mesh(shader),),
            (make_camera(),),
        )
    )


def test_feebee_uses_a_static_colour_field_with_an_animated_mesh() -> None:
    """A single colour frame remains valid for every displacement frame."""
    mesh = make_mesh(render.FeebeeColourShader(np.ones((1, 1, 3))))
    mesh.displacements = np.zeros((2, 3, 3))

    render.Feebee().verify_input(render.Scene3D([mesh], [make_camera()]))


def test_feebee_reports_non_numeric_material_data_cleanly() -> None:
    """A malformed material is a validation issue rather than a type error."""
    material = render.FeebeeMaterial(
        material_type=render.EFeebeeMaterialType.REFRACTIVE,
        refractive_index="invalid",  # type: ignore[arg-type]
    )
    shader = render.FeebeeColourShader(np.ones((1, 1, 3)), material)

    with pytest.raises(render.RenderInputError, match="refractive_index"):
        render.Feebee().verify_input(
            render.Scene3D(
                (make_mesh(shader),),
                (make_camera(),),
            )
        )
