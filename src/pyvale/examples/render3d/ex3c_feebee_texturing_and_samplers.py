# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
UV unwrapping, speckle texturing, and texture samplers
------------------------------------------------------

This example shows how to apply a greyscale speckle pattern to linear and
higher-order meshes using ``BlenderUnwrapper`` and how to choose between the 
built-in texture interpolation filters (``EFeebeeTextureSampler``).

Available ``EFeebeeTextureSampler`` options:
    ``NEAREST_NEIGHBOUR``, ``LANCZOS_2``, ``LANCZOS_3``, ``CATMULL_ROM``,
    ``MITCHELL_NETRAVALI``, ``BSPLINE``, and ``QUINTIC_SPLINE``.
"""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

import pyvale.data as dataset
from pyvale.data import EElemTest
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
from pyvale.feebee.rtblender import BlenderUnwrapper
from pyvale.feebee.rtcamera import Camera
from pyvale.feebee.rtmesh import (
    Anchor,
    Axis,
    SurfType,
    simdata_to_rtmesh,
)
from pyvale.feebee.rtoutputformat import (
    BitDepth,
    ChannelCount,
    ImageFormat,
    OutputFormat,
)

# %%
# Output directory and texture loading
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Load the 5 MPix DIC speckle pattern bundled with ``pyvale.data`` as a 2D
# greyscale NumPy array.

out_dir = Path.cwd() / "pyvale-output" / "render3d" / "ex3c_feebee_texturing_and_samplers"
out_dir.mkdir(parents=True, exist_ok=True)
SHOW_SCENE_VISUALISER = False  # Set to True to preview the 3D scene interactively

speckle_img = image_grayscale(image_load(dataset.dic_pattern_5mpx_path()))

# %%
# Building a scene with mixed element types (TRI3 and QUAD8)
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# We place a 3D plate with a hole (``TRI3``) alongside a rotated ``HEX20`` cube
# (skinned to ``QUAD8``).

image_width = 640
image_height = 360

camera = Camera(
    image_width=image_width,
    image_height=image_height,
    camera_center=np.array([0.0, 0.0, 0.0]),
    point_camera_target=np.array([0.0, 0.0, -1.0]),
    angle_vertical_view=20.0,
)

plate_mesh = simdata_to_rtmesh(
    dataset.render_mechanical_3d_path(),
    target_size=0.38,
    size_axis=Axis.Y,
    world_position=np.array([-0.22, 0.0, -1.5]),
    anchor=Anchor.CENTER,
)

cube_mesh = simdata_to_rtmesh(
    dataset.element_case_output_path(EElemTest.HEX20),
    target_size=0.28,
    size_axis=Axis.Y,
    world_position=np.array([0.24, 0.0, -1.6]),
    anchor=Anchor.CENTER,
    world_rotation=Rotation.from_euler("xy", [25.0, -30.0], degrees=True),
)

# %%
# UV unwrapping and applying the speckle texture
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# ``BlenderUnwrapper.smart_unwrap()`` automatically generates UV coordinates
# without requiring manual seam selection (for manual seams, see
# ``SeamSelector`` in ``pyvale.feebee.rtmeshvisuals``).
# Manual seam selection is useful for the sphere, for example.

unwrapper = BlenderUnwrapper()

unwrapper.add_rtmesh(plate_mesh)
unwrapper.smart_unwrap()
plate_mesh.set_surface(
    surface_type=SurfType.TEXTURE,
    surface_fill=speckle_img,
    material_type=EFeebeeMaterialType.DIFFUSE,
)

unwrapper.add_rtmesh(cube_mesh)
unwrapper.smart_unwrap()
cube_mesh.set_surface(
    surface_type=SurfType.TEXTURE,
    surface_fill=speckle_img,
    material_type=EFeebeeMaterialType.DIFFUSE,
)

if SHOW_SCENE_VISUALISER:
    from pyvale.feebee.rtmeshvisuals import SceneVisualiser

    SceneVisualiser([plate_mesh, cube_mesh], camera)

# %%
# Rendering with high-order texture interpolation
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# ``EFeebeeTextureSampler.BSPLINE`` provides smooth sub-pixel interpolation suitable
# for synthetic DIC image generation.

image_format = ImageFormat(
    output_format=OutputFormat.IMG_BMP_8BIT,
    bit_depth=BitDepth.BIT_8,
    channel_count=ChannelCount.MONO,
    grayscale=True,
)

config = FeebeeConfig(
    antialiasing_samples=8,
    output_dir=out_dir,
    texture_sampler=EFeebeeTextureSampler.BSPLINE,
    shading=EFeebeeShading.BLENDED,
)
scene = Scene3D(meshes=[plate_mesh, cube_mesh], cameras=[camera])
renderer = Feebee(
    config, image_format=image_format, frame_index=0,
)
renderer.render(scene)

# %%
# The rendered speckle textures are shown below.
#
# .. image:: /_static/render3d_ex3c_feebee_texturing_and_samplers.png
#    :alt: Feebee render of speckle pattern textures using B-spline sampling
#    :width: 640px
#    :align: center
