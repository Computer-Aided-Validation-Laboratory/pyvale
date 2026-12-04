#ifndef DICMULTIWINDOW_RG_STEREO_H
#define DICMULTIWINDOW_RG_STEREO_H

// STD library Header files
#include <vector>

// commoncpp headers

// Eigen Header files
#include <Eigen/Dense>

// Program Header files
#include "./dicinterp.hpp"
#include "./dicutil.hpp"
#include "./dicresults.hpp"
#include "./dicmultiwindow_util.hpp"

void multiwindow_rg_stereo(const Interpolator &interp_ref_l,
                           const Interpolator &interp_def_l,
                           const Interpolator &interp_def_r,
                           MultiwindowPyramid &pyramid,
                           const util::Config &conf,
                           const int img_num_ref_l,
                           const int img_num_def_l,
                           const ResultArrays &results_ref_l,
                           ResultArrays &results_def_l,
                           ResultArrays &results_def_r,
                           const Eigen::Matrix3d &F);

#endif // DICMULTIWINDOW_RG_STEREO_H
