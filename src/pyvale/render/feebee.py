# ============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 Sceptical Rabbit (Lloyd Fletcher)
# ============================================================================
"""Feebee ray tracer scene definitions and renderer adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import riley
from scipy.spatial.transform import Rotation

from .camera import Camera, EDistortionModel, EPSFType
from .capabilities import RenderCapabilities
from .errors import ValidationIssue
from .imagetools import image_grayscale
from .mesh import EElemType, Mesh3D
from .renderer3d import IRenderer3D
from .result import RenderResult
from .scene import Scene3D
from .verifyinput import raise_if_issues, verify_scene_3d


if TYPE_CHECKING:
    import meshio
    import pyvista as pv

    from pyvale.feebee import Scene
    from pyvale.feebee.rtcamera import Camera as NativeCamera
    from pyvale.feebee.rtmesh import AnchorLike, AxisLike, RTMesh
    from pyvale.feebee.rtoutputformat import (
        BitDepth,
        BitDepthLike,
        ChannelCount,
        ChannelCountLike,
        FeebeeFileFormatLike,
        ImageFormat,
        OutputFormat,
    )


class _CaseInsensitiveStrEnum(str, Enum):
    """String enum that also accepts case-insensitive enum names."""

    @classmethod
    def _missing_(cls, value):
        if not isinstance(value, str):
            return None
        token = value.strip().replace("-", "_").replace(" ", "_").upper()
        for member in cls:
            value_token = str(member.value).replace("-", "_").replace(" ", "_").upper()
            if token in (member.name.upper(), value_token):
                return member
        return None


class EFeebeeMaterialType(_CaseInsensitiveStrEnum):
    """Light transport models supplied by Feebee.

    ``UNLIT`` returns the shader colour without lighting. ``DIFFUSE``,
    ``SPECULAR``, and ``REFRACTIVE`` use Feebee's ray tracing material paths.
    Strings such as ``"UNLIT"`` and ``"unlit"`` are accepted.
    """

    DIFFUSE = "diffuse"
    SPECULAR = "specular"
    REFRACTIVE = "refractive"
    UNLIT = "unlit"


class EFeebeeShading(_CaseInsensitiveStrEnum):
    """Normal interpolation methods supported by Feebee.

    ``FLAT`` uses geometric normals. ``BLENDED`` uses the element specific
    normal interpolation used by the original ray tracer. ``ANGLE_AVERAGED``
    uses angle averaged node normals for every supported surface topology.
    Strings are matched case-insensitively against enum names and values.
    """

    FLAT = "flat"
    BLENDED = "blended"
    ANGLE_AVERAGED = "angle_averaged"


class EFeebeeTextureSampler(_CaseInsensitiveStrEnum):
    """Texture filters supported by Feebee's texture shader."""

    NEAREST_NEIGHBOUR = "nearest_neighbour"
    LANCZOS_2 = "lanczos_2"
    LANCZOS_3 = "lanczos_3"
    CATMULL_ROM = "catmull_rom"
    MITCHELL_NETRAVALI = "mitchell_netravali"
    BSPLINE = "bspline"
    QUINTIC_SPLINE = "quintic_spline"


FeebeeMaterialTypeLike = Literal[
    "DIFFUSE", "SPECULAR", "REFRACTIVE", "UNLIT",
] | EFeebeeMaterialType

FeebeeShadingLike = Literal[
    "FLAT", "BLENDED", "ANGLE_AVERAGED",
] | EFeebeeShading

FeebeeTextureSamplerLike = Literal[
    "NEAREST_NEIGHBOUR", "LANCZOS_2", "LANCZOS_3", "CATMULL_ROM",
    "MITCHELL_NETRAVALI", "BSPLINE", "QUINTIC_SPLINE",
] | EFeebeeTextureSampler


@dataclass(slots=True)
class FeebeeMaterial:
    """Material properties for one Feebee mesh shader.

    Parameters
    ----------
    material_type : FeebeeMaterialTypeLike, optional
        Ray transport model for the mesh. Accepts an ``EFeebeeMaterialType``
        enum or a case-insensitive name such as ``"UNLIT"``. Defaults to
        ``EFeebeeMaterialType.DIFFUSE``.
    colour : np.ndarray, optional
        RGB multiplier or refractive tint array with shape ``(3,)`` and dtype
        ``float64``. Values are linear and non negative; values exceeding 1.0
        are permitted. Defaults to ``np.ones(3)``.
    refractive_index : float or None, optional
        Material refractive index. Required for refractive materials.
    priority : int, optional
        Nesting priority used to resolve overlapping refractive volumes.
        Defaults to 0.
    is_shell : bool, optional
        Whether the mesh represents a shell rather than a closed solid.
        Defaults to ``False``.
    thickness : float, optional
        Physical shell thickness. Used only when ``is_shell`` is true.
        Defaults to 1.0.
    """

    material_type: FeebeeMaterialTypeLike = EFeebeeMaterialType.DIFFUSE
    colour: np.ndarray = field(
        default_factory=lambda: np.ones(3, dtype=np.float64),
    )
    refractive_index: float | None = None
    priority: int = 0
    is_shell: bool = False
    thickness: float = 1.0

    def __post_init__(self) -> None:
        """Normalise option strings and store colours as a float array."""
        self.material_type = EFeebeeMaterialType(self.material_type)
        self.colour = np.ascontiguousarray(self.colour, dtype=np.float64)


@dataclass(slots=True)
class FeebeeColourShader:
    """Face colour shader with a Feebee material.

    Parameters
    ----------
    colours : np.ndarray
        RGB face colours array with shape
        ``(num_frames, num_elements, 3)`` and dtype ``float64``. A single
        frame can be used for a static mesh.
    material : FeebeeMaterial, optional
        Light transport properties applied to the face colours.
    """

    colours: np.ndarray
    material: FeebeeMaterial = field(default_factory=FeebeeMaterial)

    def __post_init__(self) -> None:
        """Store contiguous double precision face colour data."""
        self.colours = np.ascontiguousarray(self.colours, dtype=np.float64)


@dataclass(slots=True)
class FeebeeTextureShader:
    """Texture shader with nodal UV coordinates and a Feebee material.

    Parameters
    ----------
    uvs : np.ndarray
        Nodal UV coordinate array with shape ``(num_nodes, 2)`` and dtype
        ``float64`` in the normalized range ``[0.0, 1.0]``.
    texture : np.ndarray
        Greyscale or RGB texture image array with shape ``(height, width)``
        or ``(height, width, 3)``.
    material : FeebeeMaterial, optional
        Light transport properties applied to sampled texture values.
    """

    uvs: np.ndarray
    texture: np.ndarray
    material: FeebeeMaterial = field(default_factory=FeebeeMaterial)

    def __post_init__(self) -> None:
        """Store contiguous texture coordinate and image arrays."""
        self.uvs = np.ascontiguousarray(self.uvs)
        self.texture = np.ascontiguousarray(self.texture)


@dataclass(slots=True)
class FeebeeConfig:
    """Global options for a Feebee render request.

    Parameters
    ----------
    background_colour : np.ndarray, optional
        Linear RGB scene background array with shape ``(3,)`` and dtype
        ``float64``. Defaults to ``(0.7, 0.7, 0.7)``.
    scene_refractive_index : float, optional
        Refractive index of the medium that fills the scene. Defaults to
        1.0003.
    antialiasing_samples : int, optional
        Maximum number of samples evaluated for every pixel. Defaults to 1.
    min_samples : int, optional
        Minimum number of samples before adaptive early exit. Defaults to 1.
    adaptive_error_threshold : float, optional
        Luminance standard-error threshold for adaptive early exit. A value
        less than or equal to 0 disables adaptive sampling. Defaults to 0.0.
    shading : FeebeeShadingLike, optional
        Surface normal interpolation method. Accepts an ``EFeebeeShading``
        enum or a case-insensitive name such as ``"FLAT"``. Defaults to
        ``EFeebeeShading.FLAT``.
    texture_sampler : FeebeeTextureSamplerLike, optional
        Filter used by texture shaders. Accepts an ``EFeebeeTextureSampler``
        enum or a case-insensitive name. Defaults to
        ``EFeebeeTextureSampler.NEAREST_NEIGHBOUR``.
    max_depth : int or None, optional
        Maximum secondary ray depth. ``None`` requests Feebee's automatic
        depth selection.
    min_refractive_depth : int or None, optional
        Minimum deterministic depth before refractive paths may terminate.
    output_dir : pathlib.Path or None, optional
        Directory in which Feebee will write rendered image files.
    print_level : int, optional
        Informational terminal output level. ``0`` suppresses progress output;
        values greater than zero print render progress. Defaults to 1.
    """

    background_colour: np.ndarray = field(
        default_factory=lambda: np.full(3, 0.7, dtype=np.float64),
    )
    scene_refractive_index: float = 1.0003
    antialiasing_samples: int = 1
    min_samples: int = 1
    adaptive_error_threshold: float = 0.0
    shading: FeebeeShadingLike = EFeebeeShading.FLAT
    texture_sampler: FeebeeTextureSamplerLike = (
        EFeebeeTextureSampler.NEAREST_NEIGHBOUR
    )
    max_depth: int | None = None
    min_refractive_depth: int | None = None
    output_dir: Path | None = None
    print_level: int = 1

    def __post_init__(self) -> None:
        """Normalise option strings, colour and output directory."""
        self.shading = EFeebeeShading(self.shading)
        self.texture_sampler = EFeebeeTextureSampler(self.texture_sampler)
        self.background_colour = np.ascontiguousarray(
            self.background_colour,
            dtype=np.float64,
        )
        if self.output_dir is not None:
            self.output_dir = Path(self.output_dir)


def feebee_camera_from_view(
    image_size: tuple[int, int] | np.ndarray,
    vertical_fov_deg: float,
    position: np.ndarray | tuple[float, float, float],
    target: np.ndarray | tuple[float, float, float],
    *,
    up: np.ndarray | tuple[float, float, float] | None = None,
    focal_length: float = 0.0,
    angle_cone_deg: float = 0.0,
) -> NativeCamera:
    """Create a native Feebee camera from a view specification.

    Parameters
    ----------
    image_size : tuple or np.ndarray
        Image dimensions in pixels as ``(width, height)``.
    vertical_fov_deg : float
        Vertical field of view in degrees.
    position : np.ndarray or tuple
        Camera position in world coordinates.
    target : np.ndarray or tuple
        World-space point at which the camera looks.
    up : np.ndarray or tuple, optional
        Preferred world-space up direction. Defaults to ``(0, 1, 0)``.
    focal_length : float, optional
        Focus distance in world units. ``0`` uses the distance to ``target``.
    angle_cone_deg : float, optional
        Aperture cone angle in degrees for depth-of-field blur. ``0`` disables
        blur.

    Returns
    -------
    pyvale.feebee.rtcamera.Camera
        Native Feebee camera suitable for ``Scene3D`` and ``SceneVisualiser``.
    """
    from pyvale.feebee.rtcamera import Camera as NativeCamera

    width, height = int(image_size[0]), int(image_size[1])
    if width <= 0 or height <= 0:
        raise ValueError("Feebee image size must have positive width and height.")
    if not 0.0 < float(vertical_fov_deg) < 180.0:
        raise ValueError("Feebee vertical field of view must be between 0 and 180 degrees.")
    if focal_length < 0.0 or angle_cone_deg < 0.0:
        raise ValueError("Feebee focal length and cone angle must be non-negative.")

    position_world = np.asarray(position, dtype=np.float64)
    target_world = np.asarray(target, dtype=np.float64)
    if position_world.shape != (3,) or target_world.shape != (3,):
        raise ValueError("Feebee camera position and target must be 3-vectors.")
    if np.linalg.norm(target_world - position_world) < 1.0e-12:
        raise ValueError("Feebee camera position and look-at target are coincident.")

    camera = NativeCamera(
        image_width=width,
        image_height=height,
        camera_center=position_world,
        point_camera_target=target_world,
        angle_vertical_view=float(vertical_fov_deg),
        focal_length=float(focal_length),
        angle_cone=float(angle_cone_deg),
    )
    if up is not None:
        up_world = np.asarray(up, dtype=np.float64)
        if up_world.shape != (3,):
            raise ValueError("Feebee camera up direction must be a 3-vector.")
        camera.vector_view_up = up_world
        camera.create_basis_matrices()
    return camera


def feebee_mesh(
    source: Path | meshio.Mesh | pv.UnstructuredGrid | pv.PolyData,
    *,
    world_position: np.ndarray | None = None,
    world_rotation: Rotation | None = None,
    target_size: float | None = None,
    size_axis: AxisLike | None = None,
    anchor: AnchorLike = "CENTER",
    rotation_axis: AxisLike | np.ndarray | None = None,
    rotation_angle_deg: float = 0.0,
    rotation_pivot: np.ndarray | None = None,
) -> RTMesh | list[RTMesh]:
    """Convert a mesh file or in-memory mesh into native Feebee meshes.

    This is the ``pyvale.render`` entry point for ``any_mesh_to_rtmesh``.
    In-memory PyVista and meshio meshes avoid writing intermediate files.
    """
    from pyvale.feebee.rtmesh import any_mesh_to_rtmesh

    return any_mesh_to_rtmesh(
        source,
        world_position=world_position,
        world_rotation=world_rotation,
        target_size=target_size,
        size_axis=size_axis,
        anchor=anchor,
        rotation_axis=rotation_axis,
        rotation_angle_deg=rotation_angle_deg,
        rotation_pivot=rotation_pivot,
    )


def _container_output_format(
    container: str,
    depth: BitDepth | None,
    channels: ChannelCount | None,
    grayscale: bool | None,
) -> OutputFormat:
    """Choose a concrete Feebee output format from a container name."""
    from pyvale.feebee.rtoutputformat import (
        BitDepth,
        ChannelCount,
        OutputFormat,
    )

    if container == "bmp":
        mono = channels is ChannelCount.MONO or (
            channels is None and grayscale is True
        )
        return (
            OutputFormat.IMG_BMP_8BIT if mono else OutputFormat.IMG_BMP_24BIT
        )
    if container == "tiff":
        use_16_bit = depth is not None and depth != BitDepth.BIT_8
        return (
            OutputFormat.IMG_TIFF_16BIT if use_16_bit
            else OutputFormat.IMG_TIFF_8BIT
        )
    return OutputFormat.IMG_PPM


def _resolve_image_format(
    file_format: FeebeeFileFormatLike | None,
    bit_depth: BitDepthLike | None,
    channel_count: ChannelCountLike | None,
    grayscale: bool | None,
) -> ImageFormat:
    """Build a validated ``ImageFormat`` from Feebee's convenience options."""
    from pyvale.feebee.rtoutputformat import (
        BitDepth,
        ChannelCount,
        ImageFormat,
        OutputFormat,
    )

    if grayscale is not None and not isinstance(grayscale, bool):
        raise TypeError("grayscale must be a bool.")

    depth = None if bit_depth is None else BitDepth(bit_depth)
    channels = None if channel_count is None else ChannelCount(channel_count)

    container: str | None = None
    output_format: OutputFormat | None = None
    if file_format is not None:
        if isinstance(file_format, str):
            token = file_format.strip().replace("-", "_").replace(" ", "_").lower()
            if token in {"bmp", "ppm", "tiff"}:
                container = token
            else:
                output_format = OutputFormat(file_format)
        else:
            output_format = OutputFormat(file_format)

    if output_format is None:
        if container is None:
            container = (
                "tiff" if depth is not None and depth != BitDepth.BIT_8
                else "bmp"
            )
        output_format = _container_output_format(
            container, depth, channels, grayscale,
        )

    if channels is None:
        if output_format in (OutputFormat.IMG_BMP_24BIT, OutputFormat.IMG_PPM):
            channels = ChannelCount.RGB
        elif grayscale is not None:
            channels = ChannelCount.MONO if grayscale else ChannelCount.RGB
        else:
            channels = ChannelCount.MONO
    if grayscale is None:
        grayscale = channels != ChannelCount.RGB
    if depth is None:
        depth = BitDepth.BIT_8

    return ImageFormat(output_format, depth, channels, grayscale)


class Feebee(IRenderer3D):
    """Prepare and render common PyVale scenes with Feebee ray tracer.

    Cameras in a batch share an image size and monochrome or RGB format.
    Common and native Feebee meshes and cameras can share a scene. Images
    are returned as float64 values. An output directory in
    ``FeebeeConfig`` also enables saving rendered images. The advanced
    ``image_format`` argument is Feebee's native output specification, not
    ``riley.ImageFormat``; prefer the convenience options below for basic use.

    Parameters
    ----------
    config : FeebeeConfig, optional
        Scene-wide ray tracing and output options.
    omp_thread_count : int or None, optional
        OpenMP threads for this renderer. ``None`` uses the runtime default.
    image_format : ImageFormat or None, optional
        Advanced native output-format object. Mutually exclusive with the
        convenience options below. By default, Feebee uses mono or RGB BMP
        inferred from the cameras.
    file_format : FeebeeFileFormatLike or None, optional
        Output container: ``"bmp"``, ``"ppm"``, ``"tiff"``, or a full Feebee
        output-format name/enum such as ``"IMG_BMP_24BIT"``.
    bit_depth : BitDepthLike or None, optional
        Effective source bits per channel. Supports 8, 10, 12 and 16; 32-bit
        output is not implemented.
    channel_count : ChannelCountLike or None, optional
        ``"MONO"``/``1`` or ``"RGB"``/``3``.
    grayscale : bool or None, optional
        Whether returned images and saved files are greyscale. Inferred from
        ``channel_count`` when omitted.
    frame_index : int or None, optional
        Zero-based index of a single frame to render.
    frame_count : int or None, optional
        Number of initial frames to render. The default renders all frames.
    """

    capabilities = RenderCapabilities(
        element_types=frozenset(EElemType),
        supports_lights=False,
        supports_camera_distortion=False,
        supports_psf=False,
    )

    def __init__(
        self,
        config: FeebeeConfig | None = None,
        *,
        omp_thread_count: int | None = None,
        image_format: ImageFormat | None = None,
        file_format: FeebeeFileFormatLike | None = None,
        bit_depth: BitDepthLike | None = None,
        channel_count: ChannelCountLike | None = None,
        grayscale: bool | None = None,
        frame_index: int | None = None,
        frame_count: int | None = None,
    ) -> None:
        """Create a Feebee renderer with global render options."""
        convenience_options = (file_format, bit_depth, channel_count, grayscale)
        if image_format is not None and any(
            option is not None for option in convenience_options
        ):
            raise ValueError(
                "Pass either image_format or file_format/bit_depth/"
                "channel_count/grayscale, not both.",
            )

        self.config = FeebeeConfig() if config is None else config
        self.omp_thread_count = omp_thread_count
        if any(option is not None for option in convenience_options):
            self.image_format = _resolve_image_format(
                file_format, bit_depth, channel_count, grayscale,
            )
        else:
            self.image_format = image_format
        self.frame_index = frame_index
        self.frame_count = frame_count

    def verify_input(
        self,
        scene: Scene3D,
    ) -> None:
        """Validate a Feebee scene without expanding geometry or rendering.

        Parameters
        ----------
        scene : Scene3D
            Scene containing common meshes with a
            :class:`FeebeeColourShader` or :class:`FeebeeTextureShader`.

        Raises
        ------
        RenderInputError
            If inputs are unsupported or invalid.
        """
        from pyvale.feebee.rtmesh import RTMesh
        from pyvale.feebee.rtoutputformat import ImageFormat

        if not isinstance(scene, Scene3D):
            raise TypeError("Feebee requires a Scene3D.")

        meshes = tuple(
            mesh for mesh in scene.meshes if isinstance(mesh, Mesh3D)
        )
        cameras = tuple(
            camera for camera in scene.cameras if isinstance(camera, Camera)
        )
        issues = [
            issue for issue in verify_scene_3d(meshes, cameras, scene.lights)
            if issue.code != "EMPTY"
        ]
        for name, objects in (("meshes", scene.meshes), ("cameras", scene.cameras)):
            if not objects:
                issues.append(ValidationIssue(name, "EMPTY", f"Expected {name}."))
        issues.extend(_verify_cameras(scene))
        if self.image_format is not None and not isinstance(
            self.image_format, ImageFormat,
        ):
            issues.append(ValidationIssue(
                "image_format", "TYPE", "Expected a Feebee ImageFormat.",
            ))
        if self.omp_thread_count is not None and (
            not isinstance(self.omp_thread_count, int) or self.omp_thread_count <= 0
        ):
            issues.append(ValidationIssue(
                "omp_thread_count", "VALUE", "Expected a positive integer.",
            ))
        if isinstance(self.config, FeebeeConfig):
            issues.extend(_verify_config(self.config))
        else:
            issues.append(
                ValidationIssue(
                    "config",
                    "TYPE",
                    "Expected render.FeebeeConfig.",
                )
            )

        if scene.lights:
            issues.append(
                ValidationIssue(
                    "lights",
                    "UNSUPPORTED",
                    "Feebee does not support explicit lights yet.",
                ),
            )

        common_frame_count: int | None = None
        available_frames = 0
        for mesh_index, mesh in enumerate(scene.meshes):
            path = f"meshes[{mesh_index}]"
            if isinstance(mesh, RTMesh):
                issues.extend(_verify_native_mesh(mesh, path))
                if isinstance(mesh.timestep_count, int):
                    available_frames = max(available_frames, mesh.timestep_count)
                continue
            if not isinstance(mesh, Mesh3D):
                issues.append(
                    ValidationIssue(
                        f"scene.meshes[{mesh_index}]",
                        "TYPE",
                        "Expected render.Mesh3D or a native Feebee RTMesh.",
                    )
                )
                continue
            issues.extend(_verify_mesh(mesh, path))

            mesh_frame_count = _mesh_frame_count(mesh)
            available_frames = max(available_frames, mesh_frame_count)
            if mesh_frame_count <= 1:
                continue
            if common_frame_count is None:
                common_frame_count = mesh_frame_count
            elif common_frame_count != mesh_frame_count:
                issues.append(
                    ValidationIssue(
                        path,
                        "FRAME_COUNT",
                        "All animated mesh data must have the same frame "
                        "count.",
                    ),
                )

        if self.frame_index is not None and self.frame_count is not None:
            issues.append(ValidationIssue(
                "frame_index", "VALUE", "Specify either frame_index or frame_count.",
            ))
        for name, value, lower, upper in (
            ("frame_index", self.frame_index, 0, available_frames - 1),
            ("frame_count", self.frame_count, 1, available_frames),
        ):
            if value is not None and (
                not isinstance(value, int) or not lower <= value <= upper
            ):
                issues.append(ValidationIssue(
                    name, "VALUE", f"Expected an integer in [{lower}, {upper}].",
                ))
        raise_if_issues(tuple(issues))

    def _render(self, scene: Scene3D) -> RenderResult:
        """Render the validated scene and return its images and optional files."""
        from pyvale.feebee import Scene, render_scene
        from pyvale.feebee.rtcamera import Camera as NativeCamera
        from pyvale.feebee.rtmesh import RTMesh
        from pyvale.feebee.rtoutputformat import (
            ChannelCount, ImageFormat, OutputFormat, RenderType,
        )

        native_scene = Scene()
        for mesh in scene.meshes:
            native_mesh = (
                mesh if isinstance(mesh, RTMesh)
                else _to_feebee_mesh(cast(Mesh3D, mesh))
            )
            native_scene.add_rtmesh(native_mesh)
        for camera in scene.cameras:
            if isinstance(camera, NativeCamera):
                native_scene.add_camera(camera)
            else:
                _add_feebee_camera(native_scene, cast(Camera, camera))

        first_camera = cast(Camera | NativeCamera, scene.cameras[0])
        width, height = _camera_size(first_camera)
        image_format = self.image_format
        if image_format is None:
            grayscale = all(
                camera.render_format != riley.RenderFormat.rgb
                for camera in scene.cameras if isinstance(camera, Camera)
            )
            image_format = ImageFormat(
                output_format=(
                    OutputFormat.IMG_BMP_8BIT
                    if grayscale else OutputFormat.IMG_BMP_24BIT
                ),
                channel_count=ChannelCount.MONO if grayscale else ChannelCount.RGB,
                grayscale=grayscale,
            )
        output_dir = self.config.output_dir
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
        render_type = (
            RenderType.DYNAMIC if self.frame_index is None else RenderType.STATIC
        )
        images = render_scene(
            height, width, native_scene, self.config,
            render_type=render_type,
            frames_to_render=(
                self.frame_count if self.frame_index is None else self.frame_index
            ),
            image_format=image_format,
            omp_thread_count=self.omp_thread_count,
            return_images=True,
        )
        output_paths = ()
        if output_dir is not None:
            extension = image_format.file_extension()
            output_paths = tuple(
                output_dir / f"rtimage_{frame}_cam{index}{extension}"
                for frame in range(native_scene.timestep_count)
                for index in range(len(scene.cameras))
            )
            for output_path in output_paths:
                if not output_path.is_file():
                    raise OSError(f"Feebee did not create {output_path}.")
        return RenderResult(images=images, output_paths=output_paths)


def _add_feebee_camera(scene: Scene, camera: Camera) -> None:
    """Pack camera intrinsics and orientation in Feebee's world-space basis."""
    right, up, backward = camera.rot_world.as_matrix().T
    if camera.coord_sys == riley.CameraCoordSys.opencv:
        up = -up
        backward = -backward

    focus_distance = camera.focal_length
    defocus = np.zeros((2, 3))
    if camera.fstop is not None:
        focus_distance = float((camera.pos_world - camera.roi_cent_world) @ backward)
        radius = camera.focal_length / (2.0 * camera.fstop)
        defocus = np.stack((right, up)) * radius
    spacing = np.stack((right, -up)) * camera.pixels_size[:, None]
    spacing *= focus_distance / camera.focal_length

    scene.camera_center.append(np.ascontiguousarray(camera.pos_world))
    scene.pixel_00_center.append(
        camera.pos_world - backward * focus_distance
        + (0.5 - cast(float, camera.c0)) * spacing[0]
        + (0.5 - cast(float, camera.c1)) * spacing[1]
    )
    scene.matrix_pixel_spacing.append(spacing)
    scene.matrix_defocus_disc.append(defocus)


def _to_feebee_mesh(mesh: Mesh3D) -> RTMesh:
    """Convert common geometry, per-frame data and surface properties."""
    from pyvale.feebee.rtmesh import ElementNodeCount, MeshType, RTMesh, SurfType

    frame_count = _mesh_frame_count(mesh)
    coords = mesh.coords
    if mesh.displacements is not None:
        coords = coords + mesh.displacements
    coords = np.broadcast_to(coords, (frame_count, *mesh.coords.shape))
    shader = cast(FeebeeColourShader | FeebeeTextureShader, mesh.shader)
    material = shader.material
    surface = SurfType.FIELD_COLOR
    if isinstance(shader, FeebeeColourShader):
        colours = shader.colours * material.colour
        if material.material_type is EFeebeeMaterialType.REFRACTIVE:
            reference_length = (
                material.thickness if material.is_shell
                else np.linalg.norm(np.ptp(mesh.coords, axis=0))
            )
            colours = -np.log(np.clip(colours, np.finfo(float).tiny, 1.0))
            colours /= reference_length
        colours = np.broadcast_to(colours, (frame_count, len(mesh.connectivity), 3))
        shader = FeebeeColourShader(colours, material)
    else:
        surface = SurfType.TEXTURE
        texture = np.asarray(shader.texture, dtype=np.float64)
        if np.any(texture > 1.0):
            texture = texture / 255.0
        if texture.ndim == 2:
            texture = texture[:, :, None]
        texture = np.clip(image_grayscale(texture * material.colour), 0.0, 1.0)
        shader = FeebeeTextureShader(
            np.asarray(shader.uvs[mesh.connectivity], dtype=np.float64),
            texture,
            material,
        )

    return RTMesh(
        node_coords=mesh.coords,
        connectivity=mesh.connectivity,
        node_coords_over_time=coords,
        node_count=len(mesh.coords),
        element_count=len(mesh.connectivity),
        nodes_per_element=ElementNodeCount(mesh.connectivity.shape[1]),
        timestep_count=frame_count,
        surface_type=surface,
        shader=shader,
        material_type=material.material_type,
        refractive_index=(
            material.refractive_index
            if material.refractive_index is not None else 1.0003
        ),
        priority=material.priority,
        mesh_type=MeshType.SHELL if material.is_shell else MeshType.SOLID,
        thickness=material.thickness,
    )


def _verify_cameras(scene: Scene3D) -> tuple[ValidationIssue, ...]:
    """Check camera features and dimensions supported by the native batch."""
    from pyvale.feebee.rtcamera import Camera as NativeCamera

    issues: list[ValidationIssue] = []
    size: tuple[int, ...] | None = None
    render_format: riley.RenderFormat | None = None
    for index, camera in enumerate(scene.cameras):
        path = f"cameras[{index}]"
        if not isinstance(camera, (Camera, NativeCamera)):
            issues.append(ValidationIssue(
                path, "TYPE", "Expected render.Camera or a native Feebee camera.",
            ))
            continue
        camera_size = _camera_size(camera)
        if size is None:
            size = camera_size
        if camera_size != size:
            issues.append(ValidationIssue(
                path, "UNSUPPORTED", "Feebee cameras must share an image size.",
            ))
        if isinstance(camera, NativeCamera):
            for name, shape in (
                ("camera_center", (3,)),
                ("pixel_00_center", (3,)),
                ("matrix_pixel_spacing", (2, 3)),
                ("matrix_defocus_disc", (2, 3)),
            ):
                array = getattr(camera, name)
                if array.shape != shape or not _is_finite_array(array):
                    issues.append(ValidationIssue(
                        f"{path}.{name}", "VALUE", f"Expected finite shape {shape}.",
                    ))
            if any(dimension <= 0 for dimension in camera_size):
                issues.append(ValidationIssue(
                    path, "VALUE", "Camera image dimensions must be positive.",
                ))
            continue
        if render_format is None:
            render_format = camera.render_format
        elif camera.render_format != render_format:
            issues.append(ValidationIssue(
                path, "UNSUPPORTED", "Feebee cameras must share a render format.",
            ))
        if camera.render_format not in (
            riley.RenderFormat.mono, riley.RenderFormat.rgb,
        ):
            issues.append(ValidationIssue(
                path + ".render_format", "UNSUPPORTED", "Expected mono or RGB.",
            ))
        for name, unsupported in (
            ("distortion", camera.distortion_model != EDistortionModel.NONE
             or camera.distortion_poly is not None),
            ("psf_type", camera.psf_type != EPSFType.PIXEL_BOX),
            ("output_files", camera.output_files is not None),
            ("background_value", camera.background_value != 0.0),
            ("subsample", camera.subsample != 1),
        ):
            if unsupported:
                issues.append(ValidationIssue(
                    f"{path}.{name}", "UNSUPPORTED",
                    "This per-camera option is unavailable in Feebee.",
                ))
        if (
            not np.isfinite(camera.pixels_size).all()
            or not _is_positive_finite(camera.focal_length)
            or camera.c0 is None or camera.c1 is None
            or not np.isfinite((camera.c0, camera.c1)).all()
        ):
            issues.append(ValidationIssue(
                path, "VALUE", "Camera intrinsics must be finite.",
            ))
        if (
            not isinstance(camera.rot_world, Rotation)
            or camera.rot_world.as_quat().shape != (4,)
            or camera.coord_sys not in (riley.CameraCoordSys.opengl,
                                        riley.CameraCoordSys.opencv)
        ):
            issues.append(ValidationIssue(
                path + ".rot_world", "VALUE", "Expected one supported camera pose.",
            ))
        elif camera.fstop is not None:
            direction = camera.rot_world.apply((0.0, 0.0, 1.0))
            if camera.coord_sys == riley.CameraCoordSys.opengl:
                direction = -direction
            if (
                not _is_positive_finite(camera.fstop)
                or camera.pos_world.shape != (3,)
                or camera.roi_cent_world.shape != (3,)
                or not _is_positive_finite(
                    (camera.roi_cent_world - camera.pos_world) @ direction
                )
            ):
                issues.append(ValidationIssue(
                    path + ".fstop", "VALUE",
                    "Expected a positive f-number and a focus point in front.",
                ))
    return tuple(issues)


def _camera_size(camera: Camera | NativeCamera) -> tuple[int, ...]:
    """Return the batch dimensions in width, height order."""
    if isinstance(camera, Camera):
        return tuple(map(int, camera.pixels_num.flat))
    return camera.image_width, camera.image_height


def _verify_native_mesh(mesh: RTMesh, path: str) -> tuple[ValidationIssue, ...]:
    """Check prepared native buffers before passing them to the ray tracer."""
    from pyvale.feebee.rtmesh import SurfType

    issues: list[ValidationIssue] = []
    frames = mesh.timestep_count
    coords = mesh.node_coords_over_time
    if (
        not isinstance(frames, int) or frames < 1
        or not isinstance(coords, np.ndarray)
        or coords.shape != (frames, mesh.node_count, 3)
        or mesh.node_count < 1
    ):
        issues.append(ValidationIssue(
            path + ".node_coords_over_time", "SHAPE",
            "Expected prepared coordinates for each mesh frame.",
        ))
    connectivity = mesh.connectivity
    if (
        mesh.nodes_per_element not in (3, 4, 6, 8, 9)
        or not isinstance(connectivity, np.ndarray)
        or connectivity.shape != (mesh.element_count, mesh.nodes_per_element)
        or not np.issubdtype(connectivity.dtype, np.integer)
        or mesh.element_count < 1
        or np.any(connectivity < 0) or np.any(connectivity >= mesh.node_count)
    ):
        issues.append(ValidationIssue(
            path + ".connectivity", "VALUE", "Expected valid surface connectivity.",
        ))
    shader = mesh.shader
    if mesh.surface_type == SurfType.FIELD_COLOR and isinstance(
        shader, FeebeeColourShader,
    ):
        compatible = shader.colours.shape == (frames, mesh.element_count, 3)
    elif mesh.surface_type == SurfType.TEXTURE and isinstance(
        shader, FeebeeTextureShader,
    ):
        compatible = (
            shader.uvs.shape == (mesh.element_count, mesh.nodes_per_element, 2)
            and shader.texture.ndim == 2 and shader.texture.size > 0
        )
    else:
        compatible = False
    if not compatible or not isinstance(mesh.material_type, EFeebeeMaterialType):
        issues.append(ValidationIssue(
            path + ".shader", "VALUE", "Expected a prepared Feebee surface shader.",
        ))
    return tuple(issues)


def _verify_config(config: FeebeeConfig) -> tuple[ValidationIssue, ...]:
    """Return cheap validation issues for global Feebee options."""
    if not isinstance(config, FeebeeConfig):
        return (
            ValidationIssue("config", "TYPE", "Expected render.FeebeeConfig."),
        )

    issues: list[ValidationIssue] = []
    if (
        config.background_colour.shape != (3,)
        or not np.isfinite(config.background_colour).all()
        or np.any(config.background_colour < 0.0)
    ):
        issues.append(
            ValidationIssue(
                "config.background_colour",
                "VALUE",
                "Expected three finite, non-negative RGB values.",
            ),
        )
    if not _is_positive_finite(config.scene_refractive_index):
        issues.append(
            ValidationIssue(
                "config.scene_refractive_index",
                "VALUE",
                "Expected a positive finite refractive index.",
            ),
        )
    if (
        not isinstance(config.antialiasing_samples, int)
        or config.antialiasing_samples <= 0
    ):
        issues.append(
            ValidationIssue(
                "config.antialiasing_samples",
                "VALUE",
                "Expected a positive sample count.",
            ),
        )
    if not isinstance(config.shading, EFeebeeShading):
        issues.append(
            ValidationIssue(
                "config.shading", "TYPE", "Expected EFeebeeShading."
            ),
        )
    if not isinstance(config.texture_sampler, EFeebeeTextureSampler):
        issues.append(
            ValidationIssue(
                "config.texture_sampler",
                "TYPE",
                "Expected EFeebeeTextureSampler.",
            ),
        )
    if not isinstance(config.print_level, int) or config.print_level < 0:
        issues.append(
            ValidationIssue(
                "config.print_level",
                "VALUE",
                "Expected a non-negative integer.",
            ),
        )
    issues.extend(_verify_depths(config.max_depth, config.min_refractive_depth))
    return tuple(issues)


def _verify_depths(
    max_depth: int | None,
    min_refractive_depth: int | None,
) -> tuple[ValidationIssue, ...]:
    """Validate ray depth options used by the original ray tracer."""
    issues: list[ValidationIssue] = []
    for path, value, minimum in (
        ("config.max_depth", max_depth, 1),
        ("config.min_refractive_depth", min_refractive_depth, 0),
    ):
        if value is not None and (
            not isinstance(value, int) or value < minimum
        ):
            issues.append(
                ValidationIssue(
                    path, "VALUE", f"Expected an integer >= {minimum}."
                ),
            )
    if (
        isinstance(max_depth, int)
        and isinstance(min_refractive_depth, int)
        and max_depth < min_refractive_depth
    ):
        issues.append(
            ValidationIssue(
                "config.max_depth",
                "VALUE",
                "Maximum depth must be at least the refractive depth.",
            ),
        )
    return tuple(issues)


def _verify_mesh(mesh: Mesh3D, path: str) -> tuple[ValidationIssue, ...]:
    """Return Feebee specific validation issues for one mesh."""
    issues: list[ValidationIssue] = []
    nodes_per_element = {
        EElemType.TRI3: 3,
        EElemType.TRI6: 6,
        EElemType.QUAD4: 4,
        EElemType.QUAD8: 8,
        EElemType.QUAD9: 9,
    }
    expected_nodes = nodes_per_element.get(mesh.element_type)
    if expected_nodes is None:
        issues.append(
            ValidationIssue(
                path + ".element_type",
                "UNSUPPORTED",
                "Unsupported Feebee element type.",
            ),
        )
    elif (
        mesh.connectivity.ndim == 2
        and mesh.connectivity.shape[1] != expected_nodes
    ):
        issues.append(
            ValidationIssue(
                path + ".connectivity",
                "SHAPE",
                f"Expected {expected_nodes} nodes per "
                f"{mesh.element_type.value} element.",
            ),
        )

    shader = mesh.shader
    if not isinstance(shader, (FeebeeColourShader, FeebeeTextureShader)):
        issues.append(
            ValidationIssue(
                path + ".shader",
                "OWNERSHIP",
                "Expected a render.feebee shader.",
            ),
        )
        return tuple(issues)

    issues.extend(_verify_material(shader.material, path + ".shader.material"))
    if mesh.displacements is not None and (
        mesh.displacements.ndim != 3 or mesh.displacements.shape[0] == 0
    ):
        issues.append(ValidationIssue(
            path + ".displacements", "SHAPE", "Expected at least one frame.",
        ))
    if isinstance(shader, FeebeeColourShader):
        element_count = len(mesh.connectivity) if mesh.connectivity.ndim else 0
        if (
            shader.colours.ndim != 3
            or shader.colours.shape[0] == 0
            or shader.colours.shape[1:] != (element_count, 3)
            or not _is_finite_array(shader.colours)
            or np.any(shader.colours < 0.0)
        ):
            issues.append(
                ValidationIssue(
                    path + ".shader.colours",
                    "SHAPE",
                    "Expected finite non-negative shape (frames, elements, 3).",
                ),
            )
        if (
            mesh.displacements is not None
            and mesh.displacements.ndim == 3
            and mesh.displacements.shape[0] > 1
            and shader.colours.ndim == 3
            and shader.colours.shape[0] not in (1, mesh.displacements.shape[0])
        ):
            issues.append(
                ValidationIssue(
                    path + ".shader.colours",
                    "FRAME_COUNT",
                    "Expected one colour frame or one per displacement frame.",
                ),
            )
    else:
        node_count = len(mesh.coords) if mesh.coords.ndim else 0
        if shader.uvs.shape != (node_count, 2):
            issues.append(
                ValidationIssue(
                    path + ".shader.uvs",
                    "SHAPE",
                    "Expected shape (nodes, 2).",
                ),
            )
        elif not np.isfinite(shader.uvs).all():
            issues.append(
                ValidationIssue(
                    path + ".shader.uvs",
                    "FINITE",
                    "Texture coordinates must be finite.",
                ),
            )
        if (
            shader.texture.ndim not in (2, 3)
            or shader.texture.size == 0
            or (shader.texture.ndim == 3 and shader.texture.shape[2] != 3)
            or shader.texture.dtype.kind not in "biuf"
            or not _is_finite_array(shader.texture)
            or np.any(shader.texture < 0)
        ):
            issues.append(
                ValidationIssue(
                    path + ".shader.texture",
                    "SHAPE",
                    "Expected a finite greyscale or RGB texture image.",
                ),
            )
        if (
            isinstance(shader.material, FeebeeMaterial)
            and shader.material.material_type is EFeebeeMaterialType.REFRACTIVE
        ):
            issues.append(ValidationIssue(
                path + ".shader.material", "UNSUPPORTED",
                "Feebee refractive surfaces require a colour shader.",
            ))
    return tuple(issues)


def _verify_material(
    material: FeebeeMaterial,
    path: str,
) -> tuple[ValidationIssue, ...]:
    """Return validation issues for Feebee material properties."""
    if not isinstance(material, FeebeeMaterial):
        return (ValidationIssue(path, "TYPE", "Expected FeebeeMaterial."),)
    issues: list[ValidationIssue] = []
    if not isinstance(material.material_type, EFeebeeMaterialType):
        issues.append(
            ValidationIssue(
                path + ".material_type",
                "TYPE",
                "Expected EFeebeeMaterialType.",
            ),
        )
    if (
        material.colour.shape != (3,)
        or not _is_finite_array(material.colour)
        or np.any(material.colour < 0.0)
    ):
        issues.append(
            ValidationIssue(
                path + ".colour",
                "VALUE",
                "Expected three finite, non-negative RGB values.",
            ),
        )
    if material.material_type is EFeebeeMaterialType.REFRACTIVE and (
        material.refractive_index is None
        or not _is_positive_finite(material.refractive_index)
    ):
        issues.append(
            ValidationIssue(
                path + ".refractive_index",
                "VALUE",
                "Refractive materials require a positive finite index.",
            ),
        )
    if not isinstance(material.priority, int) or material.priority < 0:
        issues.append(
            ValidationIssue(
                path + ".priority", "VALUE", "Expected a non-negative integer.",
            ),
        )
    if material.is_shell and (not _is_positive_finite(material.thickness)):
        issues.append(
            ValidationIssue(
                path + ".thickness",
                "VALUE",
                "Shell materials require a positive finite thickness.",
            ),
        )
    return tuple(issues)


def _is_finite_array(values: np.ndarray) -> bool:
    """Return whether an array can represent only finite numeric values."""
    try:
        return bool(np.isfinite(values).all())
    except TypeError:
        return False


def _is_positive_finite(value: float | np.number) -> bool:
    """Return whether a scalar is finite and strictly positive."""
    try:
        return bool(np.isfinite(value) and value > 0.0)
    except TypeError:
        return False


def _mesh_frame_count(mesh: Mesh3D) -> int:
    """Return the longest geometry or colour sequence for a mesh."""
    displacement_frames = (
        mesh.displacements.shape[0]
        if mesh.displacements is not None and mesh.displacements.ndim == 3 else 1
    )
    colour_frames = (
        mesh.shader.colours.shape[0]
        if isinstance(mesh.shader, FeebeeColourShader)
        and mesh.shader.colours.ndim == 3 else 1
    )
    return max(displacement_frames, colour_frames)


__all__ = [
    "EFeebeeMaterialType",
    "EFeebeeShading",
    "EFeebeeTextureSampler",
    "Feebee",
    "FeebeeColourShader",
    "FeebeeConfig",
    "FeebeeMaterial",
    "FeebeeTextureShader",
    "feebee_camera_from_view",
    "feebee_mesh",
]
