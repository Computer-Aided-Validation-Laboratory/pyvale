// ================================================================================
// pyvale: the python validation engine
// License: MIT
// Copyright (C) 2025 The Computer Aided Validation Team
// ================================================================================

// nanobind header files
#include <nanobind/nanobind.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/filesystem.h>

// raytracer header files
#include "rtmain.h"

namespace nb = nanobind;

NB_MODULE(rtmaincpp, a) {
    a.def("cpp_render_scene", &render_scene,
        nb::arg("image_height"), nb::arg("image_width"), nb::arg("number_of_samples"),
        nb::arg("output_directory").none(), nb::arg("timestep_count"),
        nb::arg("camera_centers"), nb::arg("pixel_00_centers"),
        nb::arg("matrix_pixel_spacings"), nb::arg("matrix_defocus_discs"),
        nb::arg("scene_coords_expanded"), nb::arg("scene_normals_expanded"),
        nb::arg("scene_face_colors"), nb::arg("scene_uvs"), nb::arg("scene_textures"),
        nb::arg("scene_surface_types"), nb::arg("materials"),
        nb::arg("scene_refractive_indices"), nb::arg("scene_mesh_priorities"),
        nb::arg("scene_mesh_object_types"), nb::arg("scene_mesh_thickness"),
        nb::arg("background_color"), nb::arg("texture_sampler"),
        nb::arg("shading_type"), nb::arg("max_depth"), nb::arg("min_refractive_depth"),
        nb::arg("grayscale_flag"), nb::arg("output_format"), nb::arg("bit_depth"),
        nb::arg("channel_count"), nb::arg("omp_thread_count"),
        nb::arg("images").none().noconvert() = nb::none(),
        "Render scene using ray tracing.");
}
// Output_directory=None enables memory-only rendering, and images=None creates a file-only call.
// Only those two arguments needed special handling with None.
// but Nanobind requires an annotation for every parameter once any of them is annotated.