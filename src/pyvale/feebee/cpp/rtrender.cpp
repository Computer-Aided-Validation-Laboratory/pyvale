// ================================================================================
// pyvale: the python validation engine
// License: MIT
// Copyright (C) 2025 The Computer Aided Validation Team
// ================================================================================

// STD header files
#include <fstream>
#include <iostream>
#include <cmath>
#include <numbers>

// raytracer header files
#include "rtrender.h"
#include "rthitrecord.h"
#include "rtrayintersection.h"
#include "rtmaterials.h"

static constexpr double OFFSET_MAG = 1e7; // Secondary ray offset magnitude used to enlarge the base (machine epsilon, sitting at around 1e-16). To do: find the best value for that; current gets us to 1e-9

// ================================================================================
// Main loop for shooting rays and determining their colour
// ================================================================================

// Radiance with refractive materials - but we could make this into a separate option if refractive materials are present in the scene to avoid needing to branch into true/false hits if not necessary?
// This case would also have its own separate HitRecord, RayState structs since we could carry less data and fit more of those into cache lines
namespace renderer{ 

    // Set parameters with defaults
    int MAX_DEPTH = 2;
    EiVector3d background_color = EiVector3d::Zero();
    uint32_t max_code_range = 255u; // Defaults to maximum for 8-bit
    int32_t print_level = 0;
    RenderingFunction render_image = nullptr;

    EiVector3d return_ray_color_stack(const Ray& primary_ray,
        const TLAS& TLAS,
        const SobolSampler& sampler){ // [SOBOL] Per-path sampler for this pixel sample

        // Fast path for primary rays: avoid touching RayState or thread_local stack on miss / UNLIT
        HitRecord intersection_record;
        bool hit_anything = intersect_TLAS(primary_ray, TLAS, intersection_record);
        if (!hit_anything) {
            return renderer::background_color;
        }
        if (MAX_DEPTH > 0 && intersection_record.ray_material_ptr == &ray_unlit) {
            return intersection_record.face_color;
        }

        thread_local std::vector<RayState> stack;
        stack.clear();
        const std::size_t required_capacity = static_cast<std::size_t>(MAX_DEPTH) + 1u;
        if (stack.capacity() < required_capacity) {
            stack.reserve(required_capacity);
        }

        RayState current_state(primary_ray, sampler);
        EiVector3d total_color = EiVector3d::Zero();
        bool have_current = true;
        bool already_intersected = true;

        auto pop_next = [&]() {
            if (!stack.empty()) {
                current_state = stack.back();
                stack.pop_back();
            } else {
                have_current = false;
            }
        };

        while (have_current) {
            const Ray& current_ray = current_state.ray;

            if (!already_intersected) {
                intersection_record = HitRecord{};
                hit_anything = intersect_TLAS(current_ray, TLAS, intersection_record);
            } else {
                already_intersected = false;
            }

            // Determine volumetric absorption for the current ray segment
            if (current_state.interior_count > 0) {
                const EiVector3d absorption = interior_top_absorption(
                    &current_state.interior_list[0], current_state.interior_count
                );
                if (absorption.x() > 0.0 || absorption.y() > 0.0 || absorption.z() > 0.0) {
                    const double distance = hit_anything ? intersection_record.t : 1e30;
                    apply_absorption(current_state.accumulated_color, absorption, distance);
                }
            }

            // Handle escaping rays
            if (!hit_anything) {
                total_color += current_state.accumulated_color.cwiseProduct(renderer::background_color);
                pop_next();
                continue;
            }

            const auto ray_material_interaction_ptr = intersection_record.ray_material_ptr;

            // Adaptive offset to avoid self-intersection (shadow acne)
            const double adaptive_offset = std::numeric_limits<double>::epsilon() * OFFSET_MAG *
                std::max({1.0,
                std::fabs(intersection_record.point_intersection.x()),
                std::fabs(intersection_record.point_intersection.y()),
                std::fabs(intersection_record.point_intersection.z())});

            // False hit detection from Schmidt's nested dielectrics algorithm
            if (ray_material_interaction_ptr == &ray_refractive<ObjectType::SOLID>) {
                const int hit_idx = intersection_record.hit_blas_idx;
                const int hit_priority = intersection_record.hit_blas_priority;
                const double hit_ri = intersection_record.refractive_index;
                const EiVector3d hit_absorption = intersection_record.face_color;

                const int top_idx = interior_highest_priority_idx(
                    &current_state.interior_list[0], current_state.interior_count
                );
                const int top_priority = (top_idx < 0)
                    ? std::numeric_limits<int>::min()
                    : current_state.interior_list[top_idx].priority;

                if (current_state.interior_count > 0 && hit_priority < top_priority) {
                    // Mutate current_state in-place for Schmidt false-hit toggle
                    interior_toggle(
                        &current_state.interior_list[0],
                        current_state.interior_count,
                        hit_idx,
                        hit_priority,
                        hit_ri,
                        hit_absorption
                    );
                    current_state.ray.origin = intersection_record.point_intersection + adaptive_offset * current_ray.direction;
                    current_state.ray.t_min = SPAWNED_T_MIN_BASE * std::max(1.0, intersection_record.point_intersection.norm());
                    current_state.ray.t_max = std::numeric_limits<double>::infinity();
                    continue;
                }
            }

            const bool is_refractive = (ray_material_interaction_ptr == &ray_refractive<ObjectType::SOLID>
                                    || ray_material_interaction_ptr == &ray_refractive<ObjectType::SHELL>);

            // Explicit depth limit with ambient fallback
            if (current_state.depth >= MAX_DEPTH) {
                const EiVector3d ambient_fallback = renderer::background_color;
                total_color += current_state.accumulated_color.cwiseProduct(intersection_record.emission + ambient_fallback);
                pop_next();
                continue;
            }

            const EiVector3d albedo = intersection_record.face_color;
            if (current_state.depth > MAX_DEPTH / 2) {
                const EiVector3d rr_albedo = is_refractive ? EiVector3d(1.0, 1.0, 1.0) : albedo;
                const double p = std::clamp(rr_albedo.maxCoeff(), 0.1, 0.95);
                if (current_state.sampler.bounce_decision(current_state.depth) > p) {
                    total_color += current_state.accumulated_color.cwiseProduct(intersection_record.emission);
                    pop_next();
                    continue;
                }
            }

            // In-place continuation for single-ray bounces (diffuse / specular)
            if (ray_material_interaction_ptr == &ray_diffuse) {
                ray_diffuse_inplace(current_state, intersection_record, albedo, total_color, adaptive_offset);
                continue;
            }
            if (ray_material_interaction_ptr == &ray_specular) {
                ray_specular_inplace(current_state, intersection_record, albedo, total_color, adaptive_offset);
                continue;
            }

            // Terminal materials (unlit / undefined) or dual-ray refractive splits
            ray_material_interaction_ptr(current_state, intersection_record, albedo, stack, total_color, adaptive_offset);
            pop_next();
        }
        return total_color;
    } 

    void set_depth(const int max_depth){
        MAX_DEPTH = max_depth;
    }

    void set_background(const EiVector3d& color){
        background_color = color;
    }

    void set_print_level(const int32_t level){
        print_level = level;
    }

    void set_max_code_range(const BitDepth bit_depth){
        switch(bit_depth){
            case BitDepth::BIT_8:
                max_code_range = 255u; break;
            case BitDepth::BIT_10:
                max_code_range = 1023u; break;
            case BitDepth::BIT_12:
                max_code_range = 4095u; break;
            case BitDepth::BIT_16:
                max_code_range = 65535u; break;
            default:
                max_code_range = 65535u; break;
        }
    }

    // Selects the rendering function for the requested output format and camera model.
    // The camera model is set per camera so one scene can mix pinhole and thin-lens cameras.
    void set_rendering_function(const bool grayscale,
        const BitDepth bit_depth,
        const OutputFormat output_format,
        const CameraType camera_type){

        const bool is_16_bit = output_format == OutputFormat::TIFF_16BIT;
        const bool is_thin_lens = camera_type == CameraType::THIN_LENS;

        if (grayscale){
            if (is_thin_lens){
                if (is_16_bit){
                    render_image = &render_img<RenderColor::GRAYSCALE, BufferType::UINT_16, CameraType::THIN_LENS>;
                } else {
                    render_image = &render_img<RenderColor::GRAYSCALE, BufferType::UINT_8, CameraType::THIN_LENS>;
                }
            } else {
                if (is_16_bit){
                    render_image = &render_img<RenderColor::GRAYSCALE, BufferType::UINT_16, CameraType::PINHOLE>;
                } else {
                    render_image = &render_img<RenderColor::GRAYSCALE, BufferType::UINT_8, CameraType::PINHOLE>;
                }
            }
        }
        else { // Color
            if (is_thin_lens){
                if (is_16_bit){
                    render_image = &render_img<RenderColor::COLOR, BufferType::UINT_16, CameraType::THIN_LENS>;
                } else {
                    render_image = &render_img<RenderColor::COLOR, BufferType::UINT_8, CameraType::THIN_LENS>;
                }
            } else {
                if (is_16_bit){
                    render_image = &render_img<RenderColor::COLOR, BufferType::UINT_16, CameraType::PINHOLE>;
                } else {
                    render_image = &render_img<RenderColor::COLOR, BufferType::UINT_8, CameraType::PINHOLE>;
                }
            }
        }

        if (is_16_bit){
            set_max_code_range(bit_depth); // Needed for setting our desired bit depth; else don't bother
        }
    }

}

// ================================================================================
// Debug helper
// ================================================================================

void mock_ray_shoot(const EiVector3d& camera_center,
    const EiVector3d& pixel_00_center,
    const Eigen::Matrix<double, 2, 3, Eigen::StorageOptions::RowMajor>& matrix_pixel_spacing,
    const Eigen::Matrix<double, 2, 3, Eigen::StorageOptions::RowMajor>& matrix_defocus_disc,
    const TLAS& TLAS,
    const int image_height,
    const int image_width,
    const int number_of_samples,
    const std::filesystem::path output_filepath) {
    // Shoot a single mock ray to see what happens - helpful in debugging

    Ray mock_ray;
    //mock_ray.origin = EiVector3d(0.0, 0.0, 410.0); wedge tests
    //mock_ray.direction = EiVector3d(0.15963, -0.0311445, -0.986686);
    mock_ray.origin = EiVector3d(0.0, 0.0, 410.0); //normals tests
    mock_ray.direction = EiVector3d(0.0814686, 0.171913, -0.981738);
    EiVector3d pixel_color = EiVector3d::Zero();
    // [SOBOL] Mock shoot uses a fixed sampler (index 0, no scramble) for a single reproducible debug ray
    SobolSampler mock_sampler(0ULL, 0ULL);
    pixel_color += renderer::return_ray_color_stack(mock_ray, TLAS, mock_sampler);
    //[MT19937 - LEGACY]
    //pixel_color += renderer::return_ray_color_stack(mock_ray, TLAS);
    std::cerr << "Final color: " << pixel_color.x() << ", " << pixel_color.y() << ", " << pixel_color.z() << std::endl;
}