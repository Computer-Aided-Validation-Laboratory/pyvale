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
#include <nanobind/stl/optional.h>

#include <initializer_list>
#include <limits>
#include <stdexcept>

// raytracer header files
#include "feebee.h"
#include "rteigentypes.h"

namespace nb = nanobind;

using InputArray = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using ImageArray = nb::ndarray<double, nb::c_contig, nb::ndim<5>, nb::device::cpu>;
using CameraMatrix = Eigen::Matrix<double, 2, 3, Eigen::RowMajor>;

template<class Array>
static bool has_shape(const Array& array, std::initializer_list<size_t> dimensions)
{
    if (array.ndim() != dimensions.size()) return false;
    size_t axis = 0;
    for (const size_t dimension : dimensions) {
        if (array.shape(axis++) != dimension) return false;
    }
    return true;
}

static void render_scene(int image_height, int image_width, int number_of_samples,
    int min_samples, double adaptive_error_threshold,
    const std::optional<std::filesystem::path>& output_directory, int timestep_count,
    const std::vector<nb::DRef<EiVector3d>>& camera_centers,
    const std::vector<nb::DRef<EiVector3d>>& pixel_00_centers,
    const std::vector<nb::DRef<CameraMatrix>>& matrix_pixel_spacings,
    const std::vector<nb::DRef<CameraMatrix>>& matrix_defocus_discs,
    const std::vector<InputArray>& scene_coords_expanded,
    const std::vector<InputArray>& scene_normals_expanded,
    const std::vector<InputArray>& scene_face_colors,
    const std::vector<InputArray>& scene_uvs,
    const std::vector<InputArray>& scene_textures,
    const std::vector<int>& scene_surface_types,
    const std::vector<int>& materials,
    const std::vector<double>& scene_refractive_indices,
    const std::vector<int>& scene_mesh_priorities,
    const std::vector<int>& scene_mesh_object_types,
    const std::vector<double>& scene_mesh_thickness,
    const nb::DRef<EiVector3d>& background_color, int texture_sampler,
    int shading_type, int max_depth, int min_refractive_depth, bool grayscale_flag,
    int output_format, int bit_depth, int channel_count, int omp_thread_count,
    int print_level, const std::optional<ImageArray>& images)
{
    const size_t camera_count = camera_centers.size();
    if (pixel_00_centers.size() != camera_count || matrix_pixel_spacings.size() != camera_count ||
        matrix_defocus_discs.size() != camera_count) {
        throw nb::value_error("Inconsistent Feebee camera arrays.");
    }
    const size_t mesh_count = scene_coords_expanded.size();
    for (const size_t count : {scene_normals_expanded.size(), scene_face_colors.size(),
            scene_uvs.size(), scene_textures.size(), scene_surface_types.size(), materials.size(),
            scene_mesh_priorities.size(), scene_mesh_object_types.size(), scene_mesh_thickness.size()}) {
        if (count != mesh_count) throw nb::value_error("Inconsistent Feebee mesh arrays.");
    }
    if (scene_refractive_indices.size() != mesh_count + 1) {
        throw nb::value_error("Expected a refractive index for each mesh and for the scene.");
    }

    std::vector<FeebeeCamera> cameras(camera_count);
    for (size_t i = 0; i < camera_count; ++i) {
        FeebeeCamera& camera = cameras[i];
        Eigen::Map<EiVector3d>(camera.center) = camera_centers[i];
        Eigen::Map<EiVector3d>(camera.pixel_00_center) = pixel_00_centers[i];
        Eigen::Map<CameraMatrix>(camera.pixel_spacing) = matrix_pixel_spacings[i];
        Eigen::Map<CameraMatrix>(camera.defocus_disc) = matrix_defocus_discs[i];
    }

    const size_t frames = static_cast<size_t>(timestep_count);
    std::vector<FeebeeMesh> meshes(mesh_count);
    for (size_t i = 0; i < mesh_count; ++i) {
        const auto& coordinates = scene_coords_expanded[i];
        if (coordinates.ndim() != 4 || coordinates.shape(0) != frames || coordinates.shape(3) != 3 ||
            coordinates.shape(2) > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw nb::value_error("Incorrect Feebee mesh coordinate array shape.");
        }
        const size_t elements = coordinates.shape(1);
        const size_t nodes = coordinates.shape(2);
        const auto& normals = scene_normals_expanded[i];
        if (!has_shape(normals, {frames, elements, nodes, 3})) {
            throw nb::value_error("Incorrect Feebee mesh normal array shape.");
        }

        FeebeeMesh& mesh = meshes[i];
        mesh.element_count = elements;
        mesh.nodes_per_element = static_cast<int32_t>(nodes);
        mesh.surface_type = scene_surface_types[i];
        mesh.material = materials[i];
        mesh.refractive_index = scene_refractive_indices[i];
        mesh.priority = scene_mesh_priorities[i];
        mesh.object_type = scene_mesh_object_types[i];
        mesh.thickness = scene_mesh_thickness[i];
        mesh.coordinates = {coordinates.data(), coordinates.size()};
        mesh.normals = {normals.data(), normals.size()};
        if (mesh.surface_type == FEEBEE_TEXTURE) {
            const auto& uvs = scene_uvs[i];
            const auto& texture = scene_textures[i];
            if (!has_shape(uvs, {elements, nodes, 2}) || texture.ndim() != 2 ||
                texture.shape(0) > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
                texture.shape(1) > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                throw nb::value_error("Incorrect Feebee texture or UV array shape.");
            }
            mesh.uvs = {uvs.data(), uvs.size()};
            mesh.texture = {texture.data(), texture.size()};
            mesh.texture_height = static_cast<int32_t>(texture.shape(0));
            mesh.texture_width = static_cast<int32_t>(texture.shape(1));
        } else if (mesh.surface_type == FEEBEE_SOLID_COLOR) {
            const auto& colors = scene_face_colors[i];
            if (!has_shape(colors, {frames, elements, 3})) {
                throw nb::value_error("Incorrect Feebee face color array shape.");
            }
            mesh.colors = {colors.data(), colors.size()};
        }
    }

    const FeebeeScene scene{meshes.data(), mesh_count, cameras.data(), camera_count,
                            timestep_count, scene_refractive_indices.back()};
    FeebeeConfig config{image_height, image_width, number_of_samples, min_samples, shading_type,
                        texture_sampler, max_depth, min_refractive_depth, omp_thread_count, 1,
                        adaptive_error_threshold, {}, print_level};
    Eigen::Map<EiVector3d>(config.background_color) = background_color;

    const size_t channels = grayscale_flag ? 1 : 3;
    if (images && !has_shape(*images, {frames, camera_count, static_cast<size_t>(image_height),
                                      static_cast<size_t>(image_width), channels})) {
        throw nb::value_error("Incorrect Feebee output array shape.");
    }
    const auto directory = output_directory ? output_directory->u8string() : std::u8string{};
    const FeebeeOutput output{images ? images->data() : nullptr, images ? images->size() : 0,
                              output_directory ? reinterpret_cast<const char*>(directory.c_str()) : nullptr,
                              grayscale_flag, output_format, bit_depth, channel_count};
    switch (feebee_render(&scene, &config, &output)) {
        case FEEBEE_OK: return;
        case FEEBEE_INTERRUPTED:
            if (!images) return; // File-only callers keep the frames already written.
            PyErr_SetNone(PyExc_KeyboardInterrupt);
            throw nb::python_error();
        case FEEBEE_INVALID_ARGUMENT: throw nb::value_error(feebee_last_error());
        default: throw std::runtime_error(feebee_last_error());
    }
}

NB_MODULE(rtmaincpp, a) {
    a.def("cpp_render_scene", &render_scene,
        nb::arg("image_height"), nb::arg("image_width"), nb::arg("number_of_samples"),
        nb::arg("min_samples"), nb::arg("adaptive_error_threshold"),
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
        nb::arg("print_level"), nb::arg("images").none().noconvert() = nb::none(),
        "Render scene using ray tracing.");
}
// Output_directory=None enables memory-only rendering, and images=None creates a file-only call.
// Only those two arguments needed special handling with None.
// but Nanobind requires an annotation for every parameter once any of them is annotated.