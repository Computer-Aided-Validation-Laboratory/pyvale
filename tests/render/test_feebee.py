# ============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 Sceptical Rabbit (Lloyd Fletcher)
# ============================================================================
"""Contract tests for the Feebee renderer."""

import numpy as np
import pyvista as pv
import pytest
from scipy.spatial.transform import Rotation

from pyvale import render
from pyvale.feebee.rtcamera import Camera as NativeCamera
from pyvale.feebee.rtmesh import (
    MeshType,
    RTMesh,
    SurfType,
    get_anchor_point,
    make_axis_rotation,
)
from pyvale.feebee.rtoutputformat import BitDepth, ChannelCount, ImageFormat, OutputFormat
from pyvale.feebee.rtpresets import MaterialPresets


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


def make_native_mesh() -> RTMesh:
    """Create a single triangular native mesh for surface API tests."""
    return RTMesh(
        node_coords=np.array(((-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (0.0, 1.0, 0.0))),
        connectivity=np.array(((0, 1, 2),)),
        node_count=3,
        element_count=1,
    )


def test_feebee_camera_from_view_matches_native_camera() -> None:
    """The render entry point builds the same native Feebee camera."""
    camera = render.feebee_camera_from_view(
        image_size=(640, 360),
        vertical_fov_deg=24.0,
        position=(0.0, 0.0, 0.0),
        target=(0.0, 0.0, -1.0),
    )
    expected = NativeCamera(
        image_width=640,
        image_height=360,
        camera_center=np.array([0.0, 0.0, 0.0]),
        point_camera_target=np.array([0.0, 0.0, -1.0]),
        angle_vertical_view=24.0,
    )

    assert camera.image_width == expected.image_width
    assert camera.image_height == expected.image_height
    np.testing.assert_allclose(camera.camera_center, expected.camera_center)
    np.testing.assert_allclose(camera.point_camera_target, expected.point_camera_target)
    np.testing.assert_allclose(camera.pixel_00_center, expected.pixel_00_center)
    np.testing.assert_allclose(camera.matrix_pixel_spacing, expected.matrix_pixel_spacing)


def test_feebee_camera_from_view_rejects_coincident_points() -> None:
    """A zero-length view direction is reported clearly."""
    with pytest.raises(ValueError, match="coincident"):
        render.feebee_camera_from_view(
            image_size=(16, 16),
            vertical_fov_deg=45.0,
            position=(0.0, 0.0, 0.0),
            target=(0.0, 0.0, 0.0),
        )


def test_feebee_mesh_accepts_pyvista_grid_without_writing_file(
    tmp_path,
) -> None:
    """In-memory PyVista meshes match the saved-file conversion path."""
    grid = (
        pv.Sphere(radius=0.5, theta_resolution=8, phi_resolution=8)
        .triangulate()
        .cast_to_unstructured_grid()
    )
    grid.clear_data()
    options = {
        "target_size": 0.18,
        "size_axis": "Y",
        "world_position": np.array([0.0, -0.15, -1.45]),
        "anchor": "CENTER",
    }

    mesh = render.feebee_mesh(grid, **options)
    assert list(tmp_path.iterdir()) == []
    assert isinstance(mesh, RTMesh)

    sphere_path = tmp_path / "sphere.vtk"
    grid.save(sphere_path)
    expected = render.feebee_mesh(sphere_path, **options)
    assert isinstance(expected, RTMesh)
    np.testing.assert_allclose(mesh.node_coords, expected.node_coords)
    np.testing.assert_array_equal(mesh.connectivity, expected.connectivity)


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


def test_feebee_string_options_are_normalised() -> None:
    """Basic examples can pass user-friendly strings instead of enums."""
    material = render.FeebeeMaterial(material_type="UNLIT")
    shader = render.FeebeeColourShader(np.ones((1, 1, 3)), material)
    config = render.FeebeeConfig(
        shading="flat",
        texture_sampler="BSPLINE",
    )

    assert material.material_type is render.EFeebeeMaterialType.UNLIT
    assert config.shading is render.EFeebeeShading.FLAT
    assert config.texture_sampler is render.EFeebeeTextureSampler.BSPLINE
    render.Feebee(config).verify_input(
        render.Scene3D([make_mesh(shader)], [make_camera()]),
    )


def test_image_format_accepts_strings_and_integer_bit_depth() -> None:
    """ImageFormat normalises convenience inputs and rejects unsupported depths."""
    image_format = ImageFormat(
        output_format="BMP_24BIT",
        bit_depth=8,
        channel_count="RGB",
        grayscale=False,
    )

    assert image_format.output_format is OutputFormat.IMG_BMP_24BIT
    assert image_format.bit_depth is BitDepth.BIT_8
    assert image_format.channel_count is ChannelCount.RGB

    with pytest.raises(ValueError):
        BitDepth(32)
    with pytest.raises(ValueError):
        BitDepth("32")
    with pytest.raises(ValueError, match="BitDepth"):
        ImageFormat(output_format="TIFF_16BIT", bit_depth=32)


def test_feebee_output_keyword_options_build_validated_format() -> None:
    """Feebee accepts output options directly without an ImageFormat object."""
    shader = render.FeebeeColourShader(np.ones((1, 1, 3)))
    renderer = render.Feebee(
        file_format="tiff",
        bit_depth=16,
        channel_count="RGB",
        grayscale=False,
    )

    assert renderer.image_format is not None
    assert renderer.image_format.output_format is OutputFormat.IMG_TIFF_16BIT
    assert renderer.image_format.bit_depth is BitDepth.BIT_16
    assert renderer.image_format.channel_count is ChannelCount.RGB
    assert renderer.image_format.grayscale is False
    renderer.verify_input(
        render.Scene3D([make_mesh(shader)], [make_camera()]),
    )


@pytest.mark.parametrize(
    ("options", "expected"),
    (
        (
            {"file_format": "bmp", "channel_count": "MONO"},
            OutputFormat.IMG_BMP_8BIT,
        ),
        (
            {"file_format": "bmp", "channel_count": "RGB"},
            OutputFormat.IMG_BMP_24BIT,
        ),
        (
            {"file_format": "ppm", "channel_count": "RGB"},
            OutputFormat.IMG_PPM,
        ),
        (
            {"bit_depth": 16},
            OutputFormat.IMG_TIFF_16BIT,
        ),
    ),
)
def test_feebee_output_keyword_options_select_container(
    options: dict[str, object], expected: OutputFormat,
) -> None:
    """Simple container names map to the matching Feebee output variant."""
    renderer = render.Feebee(**options)  # type: ignore[arg-type]
    assert renderer.image_format is not None
    assert renderer.image_format.output_format is expected


def test_feebee_output_options_reject_conflicting_image_format() -> None:
    """Advanced and convenience output APIs must not be mixed."""
    with pytest.raises(ValueError, match="either image_format"):
        render.Feebee(image_format=ImageFormat(), bit_depth=8)


def test_feebee_output_options_reject_32_bit_depth() -> None:
    """The convenience API keeps the existing 32-bit rejection."""
    with pytest.raises(ValueError, match="BitDepth"):
        render.Feebee(file_format="tiff", bit_depth=32)


def test_material_presets_carry_default_transport_types() -> None:
    """Named presets know how they should be rendered by default."""
    assert (
        MaterialPresets.COPPER.material_type
        is render.EFeebeeMaterialType.SPECULAR
    )
    assert (
        MaterialPresets.GLASS_BOROSILICATE.material_type
        is render.EFeebeeMaterialType.REFRACTIVE
    )
    assert (
        MaterialPresets.CONCRETE.material_type
        is render.EFeebeeMaterialType.DIFFUSE
    )


def test_rtmesh_set_material_uses_preset_defaults() -> None:
    """set_material reads the transport model and colour from the preset."""
    mesh = make_native_mesh()

    mesh.set_material(MaterialPresets.COPPER)

    assert mesh.material_type is render.EFeebeeMaterialType.SPECULAR
    assert isinstance(mesh.shader, render.FeebeeColourShader)
    assert (
        mesh.shader.material.material_type
        is render.EFeebeeMaterialType.SPECULAR
    )
    np.testing.assert_allclose(
        mesh.shader.material.colour,
        MaterialPresets.COPPER.colour,
    )
    np.testing.assert_allclose(
        mesh.shader.colours,
        np.full((1, 1, 3), MaterialPresets.COPPER.colour),
    )


def test_rtmesh_set_material_overrides_without_mutating_preset() -> None:
    """Call-time overrides apply to a copy of the shared preset."""
    mesh = make_native_mesh()

    mesh.set_material(
        MaterialPresets.GLASS_BOROSILICATE,
        priority=1,
        reference_thickness=0.22,
    )

    assert mesh.material_type is render.EFeebeeMaterialType.REFRACTIVE
    assert mesh.priority == 1
    assert isinstance(mesh.shader, render.FeebeeColourShader)
    assert mesh.shader.material is not MaterialPresets.GLASS_BOROSILICATE
    assert mesh.shader.material.priority == 1
    assert MaterialPresets.GLASS_BOROSILICATE.priority == 0
    np.testing.assert_allclose(
        mesh.shader.colours[0, 0],
        -np.log(MaterialPresets.GLASS_BOROSILICATE.colour) / 0.22,
    )


def test_rtmesh_set_material_accepts_transport_override() -> None:
    """An explicit transport model overrides the preset default."""
    mesh = make_native_mesh()

    mesh.set_material(MaterialPresets.COPPER, material_type="DIFFUSE")

    assert mesh.material_type is render.EFeebeeMaterialType.DIFFUSE
    assert isinstance(mesh.shader, render.FeebeeColourShader)
    assert mesh.shader.material.material_type is render.EFeebeeMaterialType.DIFFUSE
    assert (
        MaterialPresets.COPPER.material_type
        is render.EFeebeeMaterialType.SPECULAR
    )


def test_rtmesh_set_colour_applies_face_colours() -> None:
    """set_colour configures the native colour shader without SurfType."""
    mesh = make_native_mesh()
    colour = np.array([0.25, 0.5, 0.75])

    mesh.set_colour(colour, material_type="UNLIT")

    assert mesh.surface_type is SurfType.FIELD_COLOR
    assert isinstance(mesh.shader, render.FeebeeColourShader)
    np.testing.assert_allclose(
        mesh.shader.colours,
        np.full((1, 1, 3), colour),
    )


def test_rtmesh_set_colour_rejects_colour_and_material() -> None:
    """A direct colour and a material colour must not be ambiguous."""
    mesh = make_native_mesh()
    material = render.FeebeeMaterial(render.EFeebeeMaterialType.DIFFUSE)

    with pytest.raises(ValueError, match="either colour or material"):
        mesh.set_colour(np.ones(3), material=material)


def test_rtmesh_set_texture_installs_uvs_after_switching_from_colour() -> None:
    """set_texture keeps supplied UVs when replacing a colour surface."""
    mesh = make_native_mesh()
    texture = np.full((4, 4), 0.4)
    uvs = np.array(((0.0, 0.0), (1.0, 0.0), (0.5, 1.0)))

    mesh.set_colour(np.ones(3), material_type="UNLIT")
    mesh.set_texture(texture, uvs=uvs, material_type="UNLIT")

    assert mesh.surface_type is SurfType.TEXTURE
    assert isinstance(mesh.shader, render.FeebeeTextureShader)
    np.testing.assert_allclose(mesh.shader.texture, texture)
    assert mesh.shader.uvs.shape == (1, 3, 2)


def test_rtmesh_set_texture_keeps_image_when_material_has_colour() -> None:
    """A material supplies shading but must not replace the texture image."""
    mesh = make_native_mesh()
    texture = np.full((4, 4), 0.6)
    uvs = np.array(((0.0, 0.0), (1.0, 0.0), (0.5, 1.0)))

    mesh.set_texture(
        texture,
        uvs=uvs,
        material=render.FeebeeMaterial(render.EFeebeeMaterialType.DIFFUSE),
    )

    assert isinstance(mesh.shader, render.FeebeeTextureShader)
    np.testing.assert_allclose(mesh.shader.texture, texture)


def test_rtmesh_string_options_are_normalised() -> None:
    """Mesh option strings are converted to the enums used by the backend."""
    mesh = RTMesh()
    mesh.set_surface(
        surface_type="FIELD_COLOR",
        surface_fill=np.ones(3),
        material_type="unlit",
        mesh_type="SOLID",
    )

    assert mesh.surface_type is SurfType.FIELD_COLOR
    assert mesh.material_type is render.EFeebeeMaterialType.UNLIT
    assert mesh.mesh_type is MeshType.SOLID

    aabb = {
        "min_corner": np.zeros(3),
        "max_corner": np.ones(3),
        "center": np.full(3, 0.5),
    }
    np.testing.assert_array_equal(
        get_anchor_point(aabb, "BASE"),
        np.array([0.5, 0.0, 0.5]),
    )
    rotation = make_axis_rotation("Z", 90.0)
    np.testing.assert_allclose(
        rotation.apply(np.array([1.0, 0.0, 0.0])),
        np.array([0.0, 1.0, 0.0]),
        atol=1.0e-12,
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
