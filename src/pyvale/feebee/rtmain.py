# ================================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ================================================================================

import numpy as np

from pyvale.feebee.rtscene import Scene
from pyvale.feebee.rtoutputformat import (
    BitDepth,
    ChannelCount,
    ImageFormat,
    OutputFormat,
    RenderType,
)
from pyvale.feebee.rtfeebee import (
    material_type_to_int,
    shading_to_int,
    texture_sampler_to_int,
)
from pyvale.feebee.rtmesh import SurfType, MeshType

from pyvale.render.feebee import EFeebeeMaterialType, EFeebeeShading, FeebeeConfig

from pyvale.feebee.rtmaincpp import cpp_render_scene # Import C++ backend

# ================================================================================
# CHECKERS
# ================================================================================

def check_uniform_surfaces(scene: Scene):
    """
    Checks if all meshes in the passed scene have the same surface type.

    Parameters:
    -----------
    scene: Scene
        The scene to check.

    Returns:
    --------
    bool
        True if all meshes have the same surface type, False otherwise.
    """
    surfaces_detected = set(scene.surface_types) # Remove duplicates
    # RTMesh can't be added without surface type, so omit checking if all of them have it
    return len(surfaces_detected) == 1 # True if all surface types are the same

def check_uniform_elements(scene: Scene):
    """
    Checks if all meshes in the passed scene have the same element type.

    Parameters:
    -----------
    scene: Scene
        The scene to check.

    Returns:
    --------
    bool
        True if all meshes have the same element type, False otherwise.
    """
    elements_detected = set(scene.nodes_per_element) # Remove duplicates
    return len(elements_detected) == 1 # True if all element types are the same

def set_depths(
    scene: Scene,
    max_depth: int | None,
    min_refractive_depth: int | None,
    print_level: int,
) -> tuple[int, int]:
    """
    Checks and sets the maximum depth for secondary rays.

    Parameters:
    -----------
    scene: Scene
        The scene to set the maximum depth for.
    max_depth: int | None
        The maximum depth for secondary rays.
    min_refractive_depth: int | None
         Minimum depth for refractive materials to track rays deterministically.
    print_level: int
        Informational output level; zero suppresses progress messages.

    Returns:
    --------
    tuple[int, int]
        The maximum depth and minimum refractive depth for secondary rays.
    
    Raises:
    -------
    ValueError:
        If the depth is less than 1 or greater than 2147483647 or the maximum depth is less than the minimum refractive depth.

    """
    dielectric_count = scene.materials.count(
        material_type_to_int(EFeebeeMaterialType.REFRACTIVE)
    )
    solid_count = scene.mesh_object_types.count(MeshType.SOLID) # Solids can have thick walls, so they will need more bounces
    requested_max_depth = max_depth
    requested_min_depth = min_refractive_depth
    if max_depth is not None and min_refractive_depth is not None: # Check user-defined values
        # Max depth
        if max_depth < 1 or min_refractive_depth < 0:
            raise ValueError("Maximum depth cannot be less than 1.")
        if max_depth >= 2147483646 or min_refractive_depth >= 2147483646:
            raise ValueError("Maximum depth cannot be greater than 2147483646 as it will overflow the integer.")
        if max_depth > 500 or min_refractive_depth > 500: # Warn but do not throw an error, maybe it is a legitimate use (although unlikely)
            if print_level > 0:
                print(f"Depth exceeds 500 - this is very high. Proceed at your own risk.")
        # If there are dielectrics and they're not shells
        if min_refractive_depth < 4 and dielectric_count > 0 and (dielectric_count - solid_count) > 0:
            if print_level > 0:
                print("WARNING: Setting minimum refractive depth below 4 will likely lead to incorrect renders and missing reflections.")
    else:
        min_refr_depth_base = 4 # This is our default starting refractive value, regardless of the case
        nested_dielectric_count = len(set(scene.mesh_priorities))
        if max_depth is None:
            # Refractive materials => We need more depth
            if dielectric_count > 0:
                # More than 3 different priority (nestedness) values => Likely highely nested scenario => Need more depth
                if nested_dielectric_count > 3:
                    max_depth = 50
                    min_refractive_depth = min_refr_depth_base + 2 * nested_dielectric_count # add 2 bounces (in&out) for each dielectric
                # No high nestedness - we should be fine with less
                else:
                    max_depth = 30
            # If scene only contains specular and/or diffuse materials, we usually can get away with way less
            else:
                max_depth = 15
            if print_level > 0:
                print(f"Maximum depth not set. Automatically set value to {max_depth}.")
        if min_refractive_depth is None:
            if material_type_to_int(EFeebeeMaterialType.REFRACTIVE) in scene.materials:
                # More than 3 different priority (nestedness) values => Likely highely nested scenario => Need more depth
                if nested_dielectric_count >= 3:
                    max_depth = 50
                    # Add 2 bounces (in&out) for each nested dielectric beyond priorities 0 and 1
                    min_refractive_depth = min_refr_depth_base + 2 * (nested_dielectric_count - 2) 
                # No high nestedness - we should be fine with less... usually
                else:
                    if dielectric_count > 2 and solid_count > 2: # More than 2 dielectrics and solids
                        max_depth = 50
                    # Check if any of them are nested
                        if nested_dielectric_count > 1: # At least 2 are nested (priority 0 (default) and 1)
                            min_refractive_depth = min_refr_depth_base + 2 * (nested_dielectric_count  - 1)
                    else:
                        max_depth = 30
                        min_refractive_depth = min_refr_depth_base
            # If scene only contains specular and/or diffuse materials, we usually can get away with way less
            else:
                min_refractive_depth = min_refr_depth_base
            if print_level > 0:
                print(f"Minimum refractive depth not set. Automatically set value to {min_refractive_depth}.")
            
    if requested_max_depth is not None:
        max_depth = requested_max_depth
    if requested_min_depth is not None:
        min_refractive_depth = requested_min_depth
        if requested_max_depth is None:
            max_depth = max(max_depth, requested_min_depth)
    else:
        min_refractive_depth = min(
            max_depth, 4 if min_refractive_depth is None else min_refractive_depth,
        )

    if max_depth < min_refractive_depth:
        raise ValueError("Maximum depth cannot be less than the minimum refractive depth.")
    
    return max_depth, min_refractive_depth

# ================================================================================
# MAIN DISPATCHER
# ================================================================================

def render_scene(image_height: int,
                 image_width: int,
                 scene: Scene,
                 config: FeebeeConfig,
                 render_type: RenderType = RenderType.DYNAMIC,
                 frames_to_render: int | None = None,
                 image_format: ImageFormat | None = None,
                 omp_thread_count: int | None = None,
                 *,
                 return_images: bool = False) -> np.ndarray | None:
    """
    Performs checks and dispatches the scene to the C++ rendering backend.

    Parameters:
    -----------
    image_height: int
        The height of the output image in pixels.
    image_width: int
        The width of the output image in pixels.
    scene: Scene
        The scene to render.
    config: FeebeeConfig
        Global Feebee render options: sample count, shading, texture sampling,
        ray depths, background colour, scene refractive index and output
        directory.
    render_type: RenderType
        The type of rendering to perform. Can be either DYNAMIC or STATIC.
    frames_to_render: int | None
        Dynamic renders: The number of frames to render. Defaults to the maximum timesteps there is available data for; if some meshes lack data for all timeframes, it is pre-filled with last known values.
        Static renders: Index of the single frame to render; defaults to the first one otherwise. Nb4 this could maybe be a tuple to specify the range instead?
    image_format: ImageFormat | None
        The format of the output image. Defaults to an 8-bit single-channel BMP image (grayscale by default).
    omp_thread_count: int | None
        Optional. Allows the user to set the number of cores used by OpenMP to parallelise the renderer.

    return_images : bool
        Return floating-point images and allow in-memory-only output.

    Raises:
    -------
    ValueError:
        If no meshes are in the scene or the requested number of timesteps exceeds the available data.

    Returns:
    --------
    np.ndarray or None
        Requested images in (frame, camera, height, width, channel) order.
        Files are saved when an output directory is provided.
    """
    if config.output_dir is None and not return_images:
        raise ValueError("FeebeeConfig.output_dir must be set before rendering.")
    if image_height <= 0 or image_width <= 0:
        raise ValueError("Feebee image dimensions must be positive.")
    if config.antialiasing_samples <= 0:
        raise ValueError("FeebeeConfig.antialiasing_samples must be positive.")
    if config.min_samples <= 0:
        raise ValueError("FeebeeConfig.min_samples must be positive.")
    if config.min_samples > config.antialiasing_samples:
        raise ValueError("FeebeeConfig.min_samples cannot exceed antialiasing_samples.")
    if not np.isfinite(config.adaptive_error_threshold) or config.adaptive_error_threshold < 0.0:
        raise ValueError("FeebeeConfig.adaptive_error_threshold must be a finite, non-negative value.")
    print_level = config.print_level
    if not isinstance(print_level, int) or print_level < 0:
        raise ValueError("FeebeeConfig.print_level must be a non-negative integer.")

    # 1. Assign default values depending on the render type if target frame count was not specified
    if frames_to_render is None:
        if render_type == RenderType.STATIC:
            frames_to_render = 0
        elif render_type == RenderType.DYNAMIC:
            frames_to_render = scene.timestep_count

     # 2. Check if there are meshes in the scene and if there are, check their surfaces and element types
    if scene.mesh_count == 0:
        raise ValueError("No meshes in scene.")
    if len(scene.camera_center) == 0:
        raise ValueError("No cameras in scene.")
    #else: # For potential dispatch to different versions of the renderer - it might or might not be implemented
    #    uniform_surfaces = check_uniform_surfaces(scene)
    #    uniform_elements = check_uniform_elements(scene)

    # 3. Sanity check for the values
    if render_type == RenderType.DYNAMIC:
        scene._fill_empty_timesteps() # VERY important to avoid segfaults if there is missing timestep data for some meshes in the scene

    if frames_to_render <= scene.timestep_count:
        scene._clip_scene(frames_to_render, render_type)
        #max_displacement_per_step_array = find_max_displacements(scene, render_type) # Data for deciding if to update/rebuild TLAS/BLAS. Currently WIP and doesn't get passed
    else:
        raise ValueError(f"Number of requested frames ({frames_to_render}) exceeds the number of timesteps with availabile data ({scene.timestep_count}).")

    # 4. Texture sampling always uses a backend integer code, even for solid surfaces
    texture_sampler_code = texture_sampler_to_int(config.texture_sampler)
    if SurfType.TEXTURE in scene.surface_types:
        if print_level > 0:
            print(f"Texture sampler: {config.texture_sampler.value}.")

    # 5. Build the refractive index list with the scene RI at the end so the renderer needs fewer arguments while mesh indexing stays consistent
    refractive_indices = [*scene.refractive_indices, config.scene_refractive_index]

    # 6. Shading type
    shading = config.shading
    if print_level > 0:
        if shading == EFeebeeShading.FLAT:
            print("Flat shading selected. Geometric normals will be used for all elements.")
        elif shading == EFeebeeShading.BLENDED:
            print("Blended shading selected. Angle-averaged node normals will be used for TRI3, and Jacobians for QUAD4, QUAD8, QUAD9, and TRI6.")
        elif shading == EFeebeeShading.ANGLE_AVERAGED:
            print("Angle-averaged shading selected. Angle-averaged node normals will be used for all elements.")
    shading_code = shading_to_int(shading)
    
    # 7. Image format setting
    # Set default
    if image_format is None:
        image_format = ImageFormat(OutputFormat.IMG_BMP_8BIT, BitDepth.BIT_8, ChannelCount.MONO, True)
        if print_level > 0:
            print(f"Output format not selected. Automatically set to {image_format.output_format}.")
    # No checks - these are performed at creation of ImageFormat, which is immutable afterwards
    grayscale = image_format.grayscale

    if SurfType.TEXTURE in scene.surface_types and not grayscale:
        # This will not break the renderer, so just display an information
        if print_level > 0:
            print("Please note that colorful textures are currently not supported and they will still be sampled in grayscale.")

    # Check and set max depth
    max_depth, min_refractive_depth = set_depths(
        scene,
        config.max_depth,
        config.min_refractive_depth,
        print_level,
    )

    if omp_thread_count is not None:
        if omp_thread_count <= 0:
            raise ValueError("The number of threads cannot be zero or negative.")
    else: # If none => set to 0 => renderer knows it means "use all available"
        omp_thread_count = 0
    
    # Select appropriate rendering function based on these booleans to minimize branching in backend rendered if possible
    # Not sure if we will need to implement this yet - BVH builder is still fast with conditional checks (and we run it once per frame), and branching based on element/surface type was moved out of the hot loops
    #if uniform_surfaces and uniform_elements:
       # Best case - everything is the same
    #    pass
    #elif uniform_surfaces and not uniform_elements:
        # One surface type, but different element types
    #    pass
    #elif not uniform_surfaces and uniform_elements:
        # One element type, but different surface types
    #    pass
    #else:
        # Worst case: mixture of different surface and element types
    #    pass

    images = None
    if return_images:
        channels = 1 if grayscale else 3
        images = np.empty(
            (scene.timestep_count, len(scene.camera_center),
             image_height, image_width, channels),
            dtype=np.float64,
        )
    if config.output_dir is not None:
        if print_level > 0:
            print(f"The output will be written to: {config.output_dir}")
    
    cpp_render_scene(image_height,
                     image_width,
                     config.antialiasing_samples,
                     config.min_samples,
                     float(config.adaptive_error_threshold),
                     config.output_dir,
                     scene.timestep_count,
                     scene.camera_center,
                     scene.pixel_00_center,
                     scene.matrix_pixel_spacing,
                     scene.matrix_defocus_disc,
                     scene.coords_expanded,
                     scene.normals_expanded,
                     scene.face_colors,
                     scene.uvs,
                     scene.textures,
                     scene.surface_types,
                     scene.materials,
                     refractive_indices,
                     scene.mesh_priorities,
                     scene.mesh_object_types,
                     scene.mesh_thickness,
                     config.background_colour,
                     texture_sampler_code,
                     shading_code,
                     max_depth,
                     min_refractive_depth,
                     grayscale,
                     image_format.output_format,
                     image_format.bit_depth,
                     image_format.channel_count,
                     omp_thread_count,
                     print_level,
                     images)
    return images
