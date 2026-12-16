// ================================================================================
// pyvale: the python validation engine
// License: MIT
// Copyright (C) 2025 The Computer Aided Validation Team
// ================================================================================

// PyVale Feebee render entry point, MIT license.
#include "feebee.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>

#include "rtcolorsampling.h"
#include "rtrender.h"
#include "rtsignal.h"

static std::mutex render_mutex;
static thread_local char render_error[512];

static size_t checked_product(std::initializer_list<size_t> dimensions)
{
    size_t count = 1;
    for (const size_t dimension : dimensions) {
        if (dimension != 0 && count > std::numeric_limits<size_t>::max() / dimension) {
            throw std::invalid_argument("Feebee array size exceeds the supported range.");
        }
        count *= dimension;
    }
    return count;
}

static void check_array(const FeebeeArray& array, size_t required)
{
    if (!array.data || array.count < required) {
        throw std::invalid_argument("Feebee mesh array is missing or too small.");
    }
}

static void check_mesh(const FeebeeMesh& mesh, size_t frames)
{
    switch (mesh.nodes_per_element) {
        case FEEBEE_TRI3: case FEEBEE_QUAD4: case FEEBEE_TRI6:
        case FEEBEE_QUAD8: case FEEBEE_QUAD9: break;
        default: throw std::invalid_argument("Unsupported Feebee element type.");
    }
    const auto nodes = static_cast<size_t>(mesh.nodes_per_element);
    const size_t coordinates = checked_product({frames, mesh.element_count, nodes, 3});
    // BVH indexing uses signed int offsets into the geometry.
    if (mesh.element_count == 0 || coordinates > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Feebee mesh size exceeds the supported range or is zero.");
    }
    check_array(mesh.coordinates, coordinates);
    check_array(mesh.normals, coordinates);
    if (mesh.material < FEEBEE_DIFFUSE || mesh.material > FEEBEE_UNLIT ||
        (mesh.object_type != FEEBEE_SOLID && mesh.object_type != FEEBEE_SHELL) ||
        mesh.priority < 0 ||
        (mesh.material == FEEBEE_REFRACTIVE &&
         (!std::isfinite(mesh.refractive_index) || mesh.refractive_index <= 0.0))) {
        throw std::invalid_argument("Invalid Feebee mesh material.");
    }
    if (mesh.surface_type == FEEBEE_SOLID_COLOR) {
        check_array(mesh.colors, checked_product({frames, mesh.element_count, 3}));
    } else if (mesh.surface_type == FEEBEE_TEXTURE) {
        if (mesh.texture_height <= 0 || mesh.texture_width <= 0) {
            throw std::invalid_argument("Invalid Feebee texture size.");
        }
        const size_t texture_size = checked_product({static_cast<size_t>(mesh.texture_height),
                                                     static_cast<size_t>(mesh.texture_width)});
        if (texture_size > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("Feebee texture size exceeds the supported range.");
        }
        check_array(mesh.uvs, checked_product({mesh.element_count, nodes, 2}));
        check_array(mesh.texture, texture_size);
    } else {
        throw std::invalid_argument("Unsupported Feebee surface type.");
    }
}

static void check_file_output(const FeebeeOutput& output)
{
    if (output.format < FEEBEE_PPM || output.format > FEEBEE_BMP_24 ||
        (output.channel_count != FEEBEE_MONO && output.channel_count != FEEBEE_RGB) ||
        (output.format == FEEBEE_BMP_8 &&
         (output.channel_count != FEEBEE_MONO || !output.grayscale)) ||
        ((output.format == FEEBEE_PPM || output.format == FEEBEE_BMP_24) &&
         output.channel_count != FEEBEE_RGB) ||
        (output.bit_depth != 8 &&
         (output.format != FEEBEE_TIFF_16 ||
          (output.bit_depth != 10 && output.bit_depth != 12 && output.bit_depth != 16)))) {
        throw std::invalid_argument("Invalid Feebee file output format.");
    }
}

static int32_t render_scene(const FeebeeScene& scene, const FeebeeConfig& config,
                            const FeebeeOutput& output)
{
    if (!scene.meshes || scene.mesh_count == 0 ||
        scene.mesh_count > static_cast<size_t>(std::numeric_limits<int>::max() / 2) ||
        !scene.cameras || scene.camera_count == 0 || scene.frame_count <= 0 ||
        !std::isfinite(scene.refractive_index) || scene.refractive_index <= 0.0) {
        throw std::invalid_argument("Invalid Feebee scene.");
    }
    if (config.image_height <= 0 || config.image_width <= 0 || config.samples <= 0 ||
        config.min_samples <= 0 || config.min_samples > config.samples ||
        !std::isfinite(config.adaptive_error_threshold) || config.adaptive_error_threshold < 0.0 ||
        config.shading < FEEBEE_FLAT || config.shading > FEEBEE_ANGLE_AVERAGED ||
        config.texture_sampler < FEEBEE_NEAREST || config.texture_sampler > FEEBEE_QUINTIC_SPLINE ||
        config.max_depth < 1 || config.max_depth >= std::numeric_limits<int>::max() - 1 ||
        config.min_refractive_depth < 0 ||
        config.min_refractive_depth >= std::numeric_limits<int>::max() - 1 || config.thread_count < 0 ||
        (config.handle_sigint != 0 && config.handle_sigint != 1) || config.print_level < 0) {
        throw std::invalid_argument("Invalid Feebee render configuration.");
    }
    if ((!output.pixels && !output.directory) ||
        (output.grayscale != 0 && output.grayscale != 1)) {
        throw std::invalid_argument("Feebee requires an image buffer or output directory.");
    }

    const size_t height = config.image_height;
    const size_t width = config.image_width;
    const size_t frames = scene.frame_count;
    const size_t image_size = checked_product({height, width, output.grayscale ? size_t{1} : size_t{3}});
    if (output.pixels && output.pixel_count < checked_product({frames, scene.camera_count, image_size})) {
        throw std::invalid_argument("Feebee output image buffer is too small.");
    }
    for (size_t i = 0; i < scene.mesh_count; ++i) {
        check_mesh(scene.meshes[i], frames);
    }

    std::filesystem::path directory;
    if (output.directory) {
        check_file_output(output);
        const std::string_view utf8(output.directory);
        directory = std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
        if (!std::filesystem::is_directory(directory)) {
            throw std::invalid_argument("Feebee output directory does not exist.");
        }
        // The file writers use signed integers for row sizes and offsets.
        if (checked_product({height, width, 8}) > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("Feebee file image size exceeds the supported range.");
        }
    }

    std::lock_guard lock(render_mutex);
    stop_request = false;
    using SignalHandler = void (*)(int);
    struct RestoreRuntimeSettings {
        SignalHandler handler;
        int threads;
        ~RestoreRuntimeSettings() {
            if (handler != SIG_ERR) std::signal(SIGINT, handler);
            if (threads > 0) omp_set_num_threads(threads);
        }
    } restore_settings{
        config.handle_sigint ? std::signal(SIGINT, signalHandler) : SIG_ERR,
        config.thread_count > 0 ? omp_get_max_threads() : 0};
    if (config.thread_count > 0) omp_set_num_threads(config.thread_count);

    texsampler::set(TextureSampler(config.texture_sampler));
    const auto bit_depth = output.directory ? BitDepth(output.bit_depth) : BitDepth::BIT_8;
    const auto format = output.directory ? OutputFormat(output.format) : OutputFormat::BMP_8BIT;
    if (output.directory) {
        outputwriter::set_depth(bit_depth);
        outputwriter::set(format, ChannelCount(output.channel_count));
    }
    outputwriter::set_print_level(config.print_level);
    renderer::set_depth(config.max_depth);
    renderer::set_background(Eigen::Map<const EiVector3d>(config.background_color));
    renderer::set_print_level(config.print_level);
    materials::set_scene_ri(static_cast<double>(scene.refractive_index));
    materials::set_dielectric_rr_depth(config.min_refractive_depth);

    using CameraMatrix = Eigen::Matrix<double, 2, 3, Eigen::RowMajor>;
    for (int frame = 0; frame < scene.frame_count && !stop_request; ++frame) {
        const TLAS acceleration = build_acceleration_structures(
            scene, config.shading, frame, config.print_level);
        for (size_t camera_idx = 0; camera_idx < scene.camera_count && !stop_request; ++camera_idx) {
            const FeebeeCamera& camera = scene.cameras[camera_idx];
            const Eigen::Map<const EiVector3d> center(camera.center);
            const Eigen::Map<const EiVector3d> pixel_00(camera.pixel_00_center);
            const Eigen::Map<const CameraMatrix> spacing(camera.pixel_spacing);
            const Eigen::Map<const CameraMatrix> defocus(camera.defocus_disc);
            const auto model = defocus.squaredNorm() > 0.0 ? CameraType::THIN_LENS : CameraType::PINHOLE;
            renderer::set_rendering_function(output.grayscale, bit_depth, format, model);
            std::filesystem::path filename;
            if (output.directory) {
                filename = directory / ("rtimage_" + std::to_string(frame) + "_cam" +
                                        std::to_string(camera_idx));
            }
            double* pixels = output.pixels
                ? output.pixels + (frame * scene.camera_count + camera_idx) * image_size
                : nullptr;
            if (config.print_level > 0) {
                std::cout << "Rendering frame " << frame + 1 << "/" << scene.frame_count << std::endl;
            }
            renderer::render_image(center, pixel_00, spacing, defocus, acceleration,
                                   config.image_height, config.image_width, config.samples,
                                   config.min_samples, config.adaptive_error_threshold,
                                   output.directory ? &filename : nullptr, pixels);
        }
    }

    if (stop_request) {
        std::snprintf(render_error, sizeof(render_error), "%s", "Feebee rendering interrupted.");
        return FEEBEE_INTERRUPTED;
    }
    return FEEBEE_OK;
}

int32_t feebee_render(const FeebeeScene* scene, const FeebeeConfig* config,
                     const FeebeeOutput* output)
{
    render_error[0] = '\0';
    try {
        if (!scene || !config || !output) {
            throw std::invalid_argument("Feebee requires scene, configuration, and output descriptors.");
        }
        return render_scene(*scene, *config, *output);
    } catch (const std::invalid_argument& error) {
        std::snprintf(render_error, sizeof(render_error), "%s", error.what());
        return FEEBEE_INVALID_ARGUMENT;
    } catch (const std::exception& error) {
        std::snprintf(render_error, sizeof(render_error), "%s", error.what());
    } catch (...) {
        std::snprintf(render_error, sizeof(render_error), "%s", "Unknown Feebee rendering error.");
    }
    return FEEBEE_RENDER_ERROR;
}

const char* feebee_last_error(void)
{
    return render_error;
}
