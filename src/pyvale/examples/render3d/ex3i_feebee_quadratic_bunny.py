# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Quadratic bunny: one speckled bunny and six flying bunnies showcasing 
various materials
---------------------------------------------------------------

This example uses the Gmsh 2 mesh from ``pyvale.data`` of the simplified
Stanford bunny.
Its boundary is made entirely of quadratic ``TRI6`` elements. The example
extracts that boundary to a VTK file in the output directory before rendering.

1. **Speckled bunny**: compare Blender's automatic UV projection with a
   minimum-stretch unwrap using manually selected seams on TRI6 element edges.
2. **Flying bunnies**: six upright bunnies at various depths, rotations
   and sizes, showcasing a speckled surface, specular copper and tungsten,
   refractive honey, and unlit cyan and pink bunnies.
"""

from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import meshio
import numpy as np
from scipy.spatial.transform import Rotation

import pyvale.data as dataset
from pyvale.render import (
    EFeebeeMaterialType,
    EFeebeeShading,
    EFeebeeTextureSampler,
    Feebee,
    FeebeeConfig,
    Scene3D,
    image_grayscale,
    image_load,
)
from pyvale.feebee.rtblender import BlenderUnwrapper, UnwrapAlgo
from pyvale.feebee.rtcamera import Camera
from pyvale.feebee.rtmesh import (
    Anchor,
    Axis,
    RTMesh,
    SurfType,
    any_mesh_to_rtmesh,
)
from pyvale.feebee.rtoutputformat import (
    BitDepth,
    ChannelCount,
    ImageFormat,
    OutputFormat,
)
from pyvale.feebee.rtpresets import MaterialPresets

# %%
# Gmsh mesh from pyvale.data, output directories and surface extraction
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# ``dataset.bunny_msh_path()`` supplies the original Gmsh 2 file. It contains
# both a tetra10 volume and its tri6 boundary. ``any_mesh_to_rtmesh`` could
# read the ``.msh`` file directly, but it would write a ``temp.vtk`` file next
# to the packaged mesh on every call. Extracting the quadratic surface
# explicitly makes the VTK reusable for all of the bunnies below. 
# The bunny's "up" direction is +Z in the source file, whereas the Feebee uses +Y as up, 
# hence the -90 degree tip about X below.

bunny_gmsh_path = dataset.bunny_msh_path()
if not bunny_gmsh_path.is_file():
    raise FileNotFoundError(
        f"Gmsh bunny mesh not found at {bunny_gmsh_path}. "
        "It should be packaged with pyvale.data."
    )

base_out = Path.cwd() / "pyvale-output" / "render3d" / "ex3i_feebee_quadratic_bunny"
speckle_dir = base_out / "speckled_bunny"
automatic_dir = base_out / "speckled_bunny_automatic"
flight_dir = base_out / "flying_bunnies"
base_out.mkdir(parents=True, exist_ok=True)
speckle_dir.mkdir(parents=True, exist_ok=True)
flight_dir.mkdir(parents=True, exist_ok=True)
SHOW_SCENE_VISUALISER = False  # Set to True to preview the 3D scenes interactively
SELECT_SEAMS_INTERACTIVELY = False  # Set to True to draw your own UV seams


def extract_quadratic_surface_vtk(gmsh_path: Path, vtk_path: Path) -> Path:
    """Write the ``TRI6`` boundary of the Gmsh bunny to a surface-only VTK."""
    gmsh_mesh = meshio.read(gmsh_path, file_format="gmsh")
    surface_cells = gmsh_mesh.get_cells_type("triangle6")
    if surface_cells.size == 0:
        raise ValueError(f"No TRI6 boundary found in {gmsh_path}.")

    used_nodes, local_connectivity = np.unique(surface_cells, return_inverse=True)
    surface_mesh = meshio.Mesh(
        points=gmsh_mesh.points[used_nodes],
        cells=[("triangle6", local_connectivity.reshape(surface_cells.shape))],
    )
    surface_mesh.write(vtk_path, file_format="vtk")
    return vtk_path


bunny_vtk_path = extract_quadratic_surface_vtk(
    bunny_gmsh_path, base_out / "bunny_tri6.vtk"
)

upright = Rotation.from_euler("x", -90.0, degrees=True)


def load_upright_bunny(position,
                       height,
                       yaw_deg=0.0,
                       roll_deg=0.0):
    """Load a fresh ``TRI6`` bunny, stand it up and place it in the world.

    ``height`` is measured along the source +Z axis, which becomes world +Y
    after the upright rotation. ``yaw_deg`` spins the bunny about its own
    vertical axis; ``roll_deg`` tilts the upright bunny in the camera view
    (about world +Z).
    """
    spin = Rotation.from_euler("z", yaw_deg, degrees=True)
    roll = Rotation.from_euler("z", roll_deg, degrees=True)
    rotation = roll * upright * spin

    return any_mesh_to_rtmesh(
        bunny_vtk_path,
        target_size=height,
        size_axis=Axis.Z,
        world_position=np.asarray(position, dtype=np.float64),
        world_rotation=rotation,
        anchor=Anchor.CENTER,
    )


# %%
# Part 1: one speckle-textured quadratic bunny
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Blender unwraps a linear subdivision of the quadratic surface. Smart
# projection can cut across the interior of a TRI6 element, even though the
# renderer needs one continuous UV mapping per element. The manual seams below
# follow complete TRI6 edges, including the midside nodes, so all four
# subtriangles of each element stay together in the UV layout.

# These paths use corner IDs from the extracted bunny surface.
# Together they separate the underside, the two sides of the body, and the
# upper ear region. Each path may share its endpoints with adjacent paths.
SEAM_CORNER_PATHS = (
    # Two halves of the rim around the flat underside.
    (14, 13, 26, 25, 24, 27, 12, 11, 5, 6, 7, 8, 9, 10, 23, 22, 36, 35,
     34, 33, 32, 28, 29, 30, 31, 37),
    (14, 637, 635, 0, 1, 2, 3, 4, 21, 16, 17, 18, 19, 20, 37),
    # Rear and front cuts from the underside to the ear region.
    (14, 559, 558, 285, 286, 287, 289, 713, 722, 721, 355, 742, 751, 750,
     723, 364, 704, 130, 129, 185, 184, 238, 139, 498, 499, 685),
    (37, 698, 79, 323, 740, 731, 103, 358, 154, 359, 161, 92, 182, 187,
     382, 671, 71, 72, 328, 88, 97),
    # Around the crown and between the ear charts.
    (97, 98, 99, 107, 112, 108, 113, 114, 348, 349, 350, 418, 415, 767,
     769, 774, 568, 569, 570, 571, 565, 392, 386, 395, 379, 143, 144, 159,
     158, 501, 500, 685),
    (97, 690, 672, 676, 677, 245, 687, 694, 692, 682, 691, 480, 257, 258,
     679, 685),
    (97, 686, 169, 681, 178, 388, 427, 190, 196, 446, 445, 216, 217, 261,
     575, 685),
)


def select_bunny_seams(bunny: RTMesh) -> list[list[int]]:
    """Expand each corner path through the midside nodes for Blender."""
    midside_nodes: dict[tuple[int, int], int] = {}
    for element_nodes in bunny.connectivity:
        corner_a, corner_b, corner_c, mid_ab, mid_bc, mid_ca = map(int, element_nodes)
        midside_nodes[min(corner_a, corner_b), max(corner_a, corner_b)] = mid_ab
        midside_nodes[min(corner_b, corner_c), max(corner_b, corner_c)] = mid_bc
        midside_nodes[min(corner_c, corner_a), max(corner_c, corner_a)] = mid_ca

    # Seam vertex IDs refer to Blender's triangulated surface. Invert the
    # mapping from triangulated vertex IDs to the original surface node IDs.
    surface_vertex_ids = np.argsort(bunny.tri_node_mapping)
    paths: list[list[int]] = []
    for corner_path in SEAM_CORNER_PATHS:
        path = [corner_path[0]]
        for start, end in pairwise(corner_path):
            path.extend((midside_nodes[min(start, end), max(start, end)], end))
        paths.append(surface_vertex_ids[path].tolist())
    return paths

image_width = 640
image_height = 400
speckle_img = image_grayscale(image_load(dataset.dic_pattern_5mpx_path()))

speckle_camera = Camera(
    image_width=image_width,
    image_height=image_height,
    camera_center=np.array([0.0, 0.0, 0.0]),
    point_camera_target=np.array([0.0, 0.0, -1.0]),
    angle_vertical_view=30.0,
)
mono_bmp = ImageFormat(
    output_format=OutputFormat.IMG_BMP_8BIT,
    bit_depth=BitDepth.BIT_8,
    channel_count=ChannelCount.MONO,
    grayscale=True,
)

speckle_config = FeebeeConfig(
    antialiasing_samples=12,
    output_dir=speckle_dir,
    texture_sampler=EFeebeeTextureSampler.BSPLINE,
    shading=EFeebeeShading.BLENDED,
    background_colour=np.array([0.70, 0.72, 0.75]),
)

# To try your own seams selection, enable ``SELECT_SEAMS_INTERACTIVELY``. Press ``e`` in
# the selector, click vertices along a seam, press ``s`` to save each path,
# then press ``q`` to apply the paths and render. For TRI6 meshes, trace each
# edge through its midside node to keep the cut on the element boundary.

unwrapper = BlenderUnwrapper()
for use_manual_seams, output_dir in ((False, automatic_dir), (True, speckle_dir)):
    speckle_bunny = load_upright_bunny(
        position=np.array([0.0, 0.0, -1.5]),
        height=0.60,
    )
    if use_manual_seams:
        if SELECT_SEAMS_INTERACTIVELY:
            from pyvale.feebee.rtmeshvisuals import SeamSelector

            SeamSelector(speckle_bunny, speckle_camera).run()
        if not speckle_bunny.seams:
            speckle_bunny.seams = select_bunny_seams(speckle_bunny)
        unwrapper.add_rtmesh(speckle_bunny)
        unwrapper.unwrap(algorithm=UnwrapAlgo.SLIM, iterations=75)
        manual_uvs = speckle_bunny.uvs
    else:
        unwrapper.add_rtmesh(speckle_bunny)
        unwrapper.smart_unwrap()

    speckle_bunny.set_surface(
        surface_type=SurfType.TEXTURE,
        surface_fill=speckle_img,
        material_type=EFeebeeMaterialType.DIFFUSE,
    )
    if use_manual_seams and SHOW_SCENE_VISUALISER:
        from pyvale.feebee.rtmeshvisuals import SceneVisualiser

        SceneVisualiser([speckle_bunny], speckle_camera)

    speckle_scene = Scene3D(meshes=[speckle_bunny], cameras=[speckle_camera])
    speckle_renderer = Feebee(
        replace(speckle_config, output_dir=output_dir),
        image_format=mono_bmp,
        frame_index=0,
    )
    speckle_renderer.render(speckle_scene)

# %%
# Part 2: six bunnies flying in space
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Six copies of the same quadratic bunny mesh are placed at various depths,
# positions, sizes, and rotations.
# Together they show all four material models: an unlit speckled surface,
# specular copper and tungsten, a refractive honey solid, and unlit cyan and
# pink bunnies with solid colours. The speckled copy reuses the manual UVs
# from Part 1 because its TRI6 connectivity stays the same after placement.


camera_z = 0.2
vertical_fov = 36.0
flight_camera = Camera(
    image_width=image_width,
    image_height=image_height,
    camera_center=np.array([0.0, 0.0, camera_z]),
    point_camera_target=np.array([0.0, 0.0, -1.8]),
    angle_vertical_view=vertical_fov,
)

bunnies = [
    # position, height, yaw (deg), roll (deg), material
    (
        np.array([-0.711505,  -0.014922, -2.211369]),
        0.359449,  35.293303,   8.756683, "speckled",
    ),
    (
        np.array([-0.361233, -0.152324, -2.189348]),
        0.317703, 148.401906,  27.804966, "copper",
    ),
    (
        np.array([-1.056622,  0.389676, -2.459571]),
        0.470683, 168.639220,  19.297998, "honey",
    ),
    (
        np.array([0.0, -0.099413, -1.815651]),
        0.345571, -58.994751, -19.235497, "cyan",
    ),
    (
        np.array([0.36, -0.159688, -1.828653]),
        0.427178, -118.102767, -13.988360, "tungsten",
    ),
    (
        np.array([ 0.819269, -0.376213, -2.029652]),
        0.319755,  17.809696,  26.148741, "pink",
    ),
]

flight_meshes = []
for position, height, yaw, roll, material_name in bunnies:
    bunny = load_upright_bunny(
        position=position,
        height=height,
        yaw_deg=yaw,
        roll_deg=roll,
    )

    if material_name == "speckled":
        bunny.set_custom_uvs(manual_uvs)
        bunny.set_surface(
            surface_type=SurfType.TEXTURE,
            surface_fill=speckle_img,
            material_type=EFeebeeMaterialType.UNLIT,
        )
    elif material_name == "copper":
        bunny.set_surface(
            surface_type=SurfType.FIELD_COLOR,
            material_type=EFeebeeMaterialType.SPECULAR,
            material=MaterialPresets.COPPER,
        )
    elif material_name == "honey":
        bunny.set_surface(
            surface_type=SurfType.FIELD_COLOR,
            material_type=EFeebeeMaterialType.REFRACTIVE,
            material=MaterialPresets.HONEY_LIQUID,
            reference_thickness=0.5,
        )
    elif material_name == "cyan":
        bunny.set_surface(
            surface_type=SurfType.FIELD_COLOR,
            surface_fill=np.array([0.20, 0.85, 0.95]),
            material_type=EFeebeeMaterialType.UNLIT,
        )
    elif material_name == "tungsten":
        bunny.set_surface(
            surface_type=SurfType.FIELD_COLOR,
            material_type=EFeebeeMaterialType.SPECULAR,
            material=MaterialPresets.TUNGSTEN,
        )
    elif material_name == "pink":
        bunny.set_surface(
            surface_type=SurfType.FIELD_COLOR,
            surface_fill=np.array([0.895, 0.44, 0.755]),
            material_type=EFeebeeMaterialType.UNLIT,
        )
    else:
        raise ValueError(f"Unknown bunny material {material_name!r}.")

    flight_meshes.append(bunny)

if SHOW_SCENE_VISUALISER:
    from pyvale.feebee.rtmeshvisuals import SceneVisualiser

    SceneVisualiser(flight_meshes, flight_camera)

rgb_bmp = ImageFormat(
    output_format=OutputFormat.IMG_BMP_24BIT,
    bit_depth=BitDepth.BIT_8,
    channel_count=ChannelCount.RGB,
    grayscale=False,
)

flight_config = FeebeeConfig(
    antialiasing_samples=16,
    output_dir=flight_dir,
    texture_sampler=EFeebeeTextureSampler.BSPLINE,
    shading=EFeebeeShading.BLENDED,
    background_colour=np.array([0.48, 0.52, 0.60]),
)
flight_scene = Scene3D(meshes=flight_meshes, cameras=[flight_camera])
flight_renderer = Feebee(
    flight_config, image_format=rgb_bmp, frame_index=0,
)
flight_renderer.render(flight_scene)

# %%
# The same bunny with automatic projection (left) and manually placed seams
# with minimum-stretch unwrapping (right). The second figure shows the flying bunnies.
#
# .. image:: /_static/render3d_ex3i_feebee_quadratic_bunny_speckled.png
#    :alt: Automatic and manual UV unwraps on the same speckled bunny
#    :width: 848px
#    :align: center
#
# .. image:: /_static/render3d_ex3i_feebee_quadratic_bunny_flying.png
#    :alt: Six flying quadratic bunnies rendered with Feebee
#    :width: 640px
#    :align: center
