// ================================================================================
// pyvale: the python validation engine
// License: MIT
// Copyright (C) 2025 The Computer Aided Validation Team
// ================================================================================


#ifndef DICUTIL_H
#define DICUTIL_H

// STD library Header files
#include <vector>
#include <string>
#include <ostream>

// commoncpp header files

// program Header files


namespace util {

    enum class ECorrCrit {
        SSD,
        NSSD,
        ZNSSD
    };

    enum class EOptimizer {
        ICGN,
        FALM
    };

    enum class EShapeFunc {
        RIGID,
        AFFINE,
        QUAD
    };

    enum class EInterpRoutine {
        BSPLINE,
        HERMITE
    };

    enum class EScanMethod {
        MULTIWINDOW_RG,
        SINGLEWINDOW_RG,
        MULTIWINDOW,
        RASTER
    };

    enum class EStereoMode {
        SEPARATE,
        JOINT
    };

    enum class EIncrementalCond {
        IMAGE,
        ITER,
        COST
    };

    enum class EFFTPrecision {
        FLOAT32,
        FLOAT64
    };

    enum class EResidualMode {
        NONE,
        DIRECT,
        CORRECTED
    };

    // Custom hash from above
    struct PairHash {
        std::size_t operator()(const std::pair<int, int>& p) const {
            return std::hash<int>()(p.first) ^ (std::hash<int>()(p.second) << 1);
        }
    };



    struct Config {
        int ss_step;
        int ss_size;
        double partial_subset = 1.0;
        double partial_subset_multiwindow = 0.7;
        int max_iter;
        int px_hori;
        int px_vert;
        int num_def_img;
        int num_params;
        double precision;
        double threshold;
        int max_disp;
        int epi_search_distance;
        int epi_distance_threshold;
        std::vector<int> rg_seeds;
        ECorrCrit corr_crit;
        EOptimizer optimizer = EOptimizer::ICGN;
        EShapeFunc shape_func;
        EInterpRoutine interp_routine;
        EScanMethod scan_method;
        std::vector<std::string> basenames;
        std::vector<std::string> fullpaths;
        EFFTPrecision fft_precision;
        unsigned int debug_level;
        bool stereo;
        bool incremental;
        EIncrementalCond incremental_update_cond;
        double incremental_update_val;
        int multiwindow_overlap;
        std::vector<int> multiwindow_subset_size;
        std::vector<int> multiwindow_search_area;
        int image_filter_kernel = 0;
        double image_filter_sigma = 1.0;
        EResidualMode residual_mode = EResidualMode::NONE;
        EStereoMode stereo_mode = EStereoMode::SEPARATE;
    };


    /**
     * @brief Extracts a single image from a stacked image array and stores it in an `Image` object.
     * 
     * Takes a specific 2D image (identified by `image_number`) from a 3D image stack 
     * (`img_def_stack`) and stores its pixel values into the `vals` field of the provided 
     * `util::Image` structure.
     * 
     * @param img_def        Pointer to a `util::Image` object that will be populated with the extracted image data.
     * @param img_def_stack  Pointer to a flat array representing a stack of images stored sequentially 
     *                         (row-major order).
     * @param image_number     Index of the image to extract from the stack (0-based).
     */
    void extract_image(double *img_def_stack, 
                       int image_number,
                       int px_hori,
                       int px_vert);

    int next_pow2(int n);

    void gen_size_and_step_vector(std::vector<int> &ss_sizes, std::vector<int> &ss_steps, 
                                  const int ss_size, const int ss_step, const int max_disp);

}

#endif //DICUTIL
