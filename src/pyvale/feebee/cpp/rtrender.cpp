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
        const SobolSampler& sampler){ // [SOBOL] Per-path sdampler for this pixel sample

        //std::vector<RayState> stack; // Not thread safe
        thread_local std::vector<RayState> stack; // Thread safe
        stack.clear(); // Ensure clean state before starting; keeps existing capacity.
        const std::size_t required_capacity = static_cast<std::size_t>(MAX_DEPTH) + 1u;
        if (stack.capacity() < required_capacity) {
            stack.reserve(required_capacity);
        }
         // [SOBOL] Seed the primary ray state with the per-path sampler so it is inherited by every spawned secondary ray (the sampler is copied on
        // each emplace_back; depth selects the dimensions)
        stack.emplace_back(primary_ray, sampler);
        // [MT19937 - LEGACY]] RayState stack
        //stack.emplace_back(primary_ray);
        EiVector3d total_color = EiVector3d::Zero(); // Starting ray colour

        // Iterate over rays until stack is empty or we terminate early (Russian roulette/hit MAX_DEPTH limit)
        while(!stack.empty()){
            RayState current_state = stack.back();
            stack.pop_back();
            const Ray& current_ray = current_state.ray;

            // Look for the intersection for this ray
            HitRecord intersection_record;
            const bool hit_anything = intersect_TLAS(current_ray, TLAS, intersection_record);

            // Determine volumetric absorption for the current ray segment
            EiVector3d absorption = EiVector3d::Zero(); // Set default absorption to 0.0 = clear medium
            // // Check if our ray has traversed any media that could attenuate the accumulated colour)
            if (current_state.interior_count > 0){ 
                absorption = interior_top_absorption(&current_state.interior_list[0], current_state.interior_count);
            }
            const bool has_absorption = absorption.x() > 0.0 || absorption.y() > 0.0 || absorption.z() > 0.0; // Save ourselves having to compute exponentials if there is no absorption

            // Apply Beer-Lambert absorption globally for the traversed path segment
            if (has_absorption) {
                const double distance = hit_anything ? intersection_record.t : 1e30; // 1e30 = escaped distance (apply a huge distance to account for light lost traveling out of the scene)
                // Otherwise, since we store t from the ray equation ray(t) = origin_vector + t * direction_vector
                // t = (intersection_record.point_intersection - current_ray.origin).norm() (this has been confirmed within the code, too)
                // => path_length = t
                apply_absorption(current_state.accumulated_color, absorption, distance);
            }

            // Handle escaping rays
            if (!hit_anything) {
                total_color += current_state.accumulated_color.cwiseProduct(renderer::background_color); // Background colour
                //total_color += current_state.accumulated_color.cwiseProduct(ray_blue_sky(current_ray)); // Sky colour
                continue; // Early termination - no bounces here anyway
            }


            // Assign material interaction function pointer
            const auto ray_material_interaction_ptr = intersection_record.ray_material_ptr;

            // Adaptive offset to avoid self-intersection (shadow acne)
            // Calculated here as we use it here (nested dielectrics) as well as in material interactions
            // std::max guards against 0/underflow near the world origin (and users CAN place objects at origin)
            const double adaptive_offset = std::numeric_limits<double>::epsilon() * OFFSET_MAG *
                std::max({1.0,
                std::fabs(intersection_record.point_intersection.x()),
                std::fabs(intersection_record.point_intersection.y()),
                std::fabs(intersection_record.point_intersection.z())});

            // False hit detection from Schmidt's nested dielectrics algorithm (if using function pointer approach)
            // Shells don't participate in nested dielectrics (we enter-exit in one go, so they don't toggle the interior list)
            if (ray_material_interaction_ptr == &ray_refractive<ObjectType::SOLID>) {
                int hit_idx = intersection_record.hit_blas_idx;
                int hit_priority = intersection_record.hit_blas_priority;
                double hit_ri = intersection_record.refractive_index;
                const EiVector3d hit_absorption = intersection_record.face_color; // Face color = absorption for refractive materials
                
                // Get and compare the max priority currently surrounding the ray (or min value of int, if the list is empty)
                int top_idx = interior_highest_priority_idx(&current_state.interior_list[0], current_state.interior_count);
                int top_priority = (top_idx < 0) ? std::numeric_limits<int>::min() : current_state.interior_list[top_idx].priority;
                
                // Check if it is a true hit
                if (current_state.interior_count > 0 && hit_priority < top_priority) {
                    // False hit: this boundary is inside a higher-priority medium
                    // Toggle the list (track that we crossed it) but do not shade
                    // Then re-cast the ray from hit point in the same direction by pushing a new RayState whose origin is the current hit point
                    //std::cerr << "Inside interior count check" << std::endl;
                    RayState next_state = current_state;
                    interior_toggle(&next_state.interior_list[0], next_state.interior_count, hit_idx, hit_priority, hit_ri, hit_absorption);
                    // Offset the ray minimnally to avoid self-intersecting - much like we do for all secondary rays
                    next_state.ray.origin = intersection_record.point_intersection + adaptive_offset * current_ray.direction;
                    next_state.ray.direction = current_ray.direction;
                    next_state.ray.t_min = SPAWNED_T_MIN_BASE * std::max(1.0, intersection_record.point_intersection.norm());
                    next_state.ray.t_max = std::numeric_limits<double>::infinity();
                    // DO NOT INCREMENT DEPTH - false hits are invisible according to the paper, so they do not affect the ray bounce count or energy
                    stack.push_back(next_state);
                    continue;
                }
            }

            const bool is_refractive = (intersection_record.ray_material_ptr == &ray_refractive<ObjectType::SOLID>
                                    || intersection_record.ray_material_ptr == &ray_refractive<ObjectType::SHELL>);
            
            
            // Explicit depth limit with ambient fallback
            if (current_state.depth >= MAX_DEPTH) {
                // Add a fallback ambient color to compensate for truncated energy 
                // Avoids the "plain black shadows" caused by zero light return
                //EiVector3d ambient_fallback = ray_blue_sky(current_ray) * 0.2; // Legacy if using sky colour gradient
                const EiVector3d ambient_fallback = renderer::background_color;
                //const EiVector3d ambient_fallback = renderer::background_color * 0.2; // this might work better for affecting the object colour less?
                total_color += current_state.accumulated_color.cwiseProduct(intersection_record.emission + ambient_fallback);
                continue; 
            }
            
            EiVector3d albedo = intersection_record.face_color;
            // Previous condition
            if (current_state.depth > MAX_DEPTH/2) { // Start early termination if we are at least halfway through the maximum allowed depth
                // Russian roulette early termination
                // For refractive materials, face_color is an absorption coefficient (sigma_a),
                // not a reflectance - using it as a survival probability causes strongly-tinted dielectrics to be terminated often
                // We use albedo = (1,1,1) for refractive materials so RR never fires against them here;
                // ray_refractive handles its own internal RR separately.
            
                // Clamp to prevent infinite loops (p=1.0) and division by zero (p=0.0)
                EiVector3d rr_albedo = is_refractive ? EiVector3d(1.0, 1.0, 1.0) : albedo;
                double p = std::clamp(rr_albedo.maxCoeff(), 0.1, 0.95);
                // [SOBOL] Path-survival decision uses this bounce's reserved decision dimension. This only fires for non-refractive
                // materials (refractive uses rr_albedo=(1,1,1) so it never terminates here and runs its own internal RR), so a given
                // bounce consumes the decision dimension for EITHER the Fresnel branch (reactive) OR path survival (diffuse/specular) - never
                // both - so there is no dimension collision
                if (current_state.sampler.bounce_decision(current_state.depth) > p){
                // [MT19937 - LEGACY] White-noise path-survival decision
                // if (random_double() > p){
                //if ((double)rand() / RAND_MAX > p){ // std rand() won't work if we multi-thread this (mutex lock) + has poor statistical distribution
                    total_color += current_state.accumulated_color.cwiseProduct(intersection_record.emission);
                    continue;
                }
                // Only rescale albedo for non-refractive materials; dielectrics pass albedo=attenuation=(1,1,1)
                // into ray_refractive regardless, so scaling face_color here would corrupt sigma_a
                // Note: Currently ray_refractive knows that it shouldn't use albedo, so we do not need this check
                // However, if you were to directly overwrite intersection_record.face_color and remove albedo from ray_material_interaction_ptr,
                // then yes, this check would be necessary
                //if (!(is_refractive)){
                //    albedo /= p;
                //}
            }

            // True hit: priority of hit object >= max priority in interior list OR the list is empty
            // Shade normally - FUNCTION POINTER VARIANT
            ray_material_interaction_ptr(current_state, intersection_record, albedo, stack, total_color, adaptive_offset);

            // SWITCH DISPATCH VARIANT
            // Requires updating rtbvh.cpp and .h, rthitrecord, rtrayintersection (intersect_BLAS) to store material & object_type data
            // During profiling in May 2026, this showed marginally fewer L1 instruction cache misses (0-0.01 percent point difference in all test runs), BUT the average runtime was 1.58% worse
            // This was not enough to rule out this approach definitely, so while the function pointer approach was retained as the default, this is kept commented out in case
            /*
            switch (intersection_record.material) {
                case UNLIT: {
                ray_unlit(current_state, intersection_record, albedo, stack, total_color);
                    break;
                }
                case DIFFUSE: { // Diffuse
                    ray_diffuse(current_state, intersection_record, albedo, stack, total_color);
                    break;
                }
                case SPECULAR: {// Specular (mirror)
                    ray_specular(current_state, intersection_record, albedo, stack, total_color);
                    break;
                }
                case REFRACTIVE: {// Refraction (dielectric)
                    // Check for false hit
                    int hit_idx = intersection_record.hit_blas_idx;
                    int hit_priority = intersection_record.hit_blas_priority;
                    double hit_ri = intersection_record.refractive_index;
                    // Get and compare the max priority currently surrounding the ray (or min value of int, if the list is empty)
                    int top_idx = interior_highest_priority_idx(&current_state.interior_list[0], current_state.interior_count);
                    int top_priority;

                    if (top_idx < 0){
                        top_priority = std::numeric_limits<int>::min();
                    }
                    else {
                        top_priority = current_state.interior_list[top_idx].priority;
                    }
                    
                    // Check if it is a true hit
                    if (!(current_state.interior_count == 0 || hit_priority >= top_priority)){
                        // False hit: priority of hit object < max priority in interior list (Schmidt's algorithm for nested volumes)
                        // => Do not shade; re-cast the ray from hit point in the same direction by pushing a new RayState whose origin is the current hit point
                        RayState next_state = current_state;
                        interior_toggle(&next_state.interior_list[0], next_state.interior_count, hit_idx, hit_priority, hit_ri, intersection_record.face_color);
                        // Offset the ray minimnally to avoid self-intersecting - much like we do for all secondary rays
                        const double offset = std::numeric_limits<double>::epsilon() * 10.0 *
                            std::max({std::fabs(intersection_record.point_intersection.x()),
                            std::fabs(intersection_record.point_intersection.y()),
                            std::fabs(intersection_record.point_intersection.z())});
                        next_state.ray.origin = intersection_record.point_intersection + offset * current_ray.direction;
                        next_state.ray.direction = current_ray.direction;
                        next_state.ray.t_min = current_ray.t_min;
                        next_state.ray.t_max = std::numeric_limits<double>::infinity();
                        // DO NOT INCREMENT DEPTH - false hits are invisible according to the paper, so they do not affect the ray bounce count or energy
                        stack.push_back(next_state);
                        continue;
                    }
                    if (intersection_record.object_type == ObjectType::SOLID){
                        ray_refractive<ObjectType::SOLID>(current_state, intersection_record, albedo, stack, total_color);
                    }
                    else{
                        ray_refractive<ObjectType::SHELL>(current_state, intersection_record, albedo, stack, total_color);
                    }
                    break;
                }
            }*/
            
        } // Stack while loop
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