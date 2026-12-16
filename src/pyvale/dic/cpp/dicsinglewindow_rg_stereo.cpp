// ================================================================================
// pyvale: the python validation engine
// License: MIT
// Copyright (C) 2025 The Computer Aided Validation Team
// ================================================================================


// STD library Header files
#include <algorithm>
#include <atomic>
#include <optional>
#include <omp.h>

// commoncpp headers
#include "../../commoncpp/defines.hpp"
#include "../../commoncpp/progressbar.hpp"
#include "../../commoncpp/dicsignalhandler.hpp"


// Program Header files
#include "./dicinterp.hpp"
#include "./dicoptimizerfactory.hpp"
#include "./dicutil.hpp"
#include "./dicrg.hpp"
#include "./dicsubset.hpp"
#include "./dicresults.hpp"
#include "./dicfourier.hpp"
#include "./dicsinglewindow_rg_stereo.hpp"
#include "./stereoutil.hpp"


void singlewindow_rg_stereo(const Interpolator &interp_ref_l,
                           const Interpolator &interp_def_l,
                           const Interpolator &interp_def_r,
                           const SubsetGrid &ss_grid,
                           const util::Config &conf,
                           const int img_num_ref_l,
                           const int img_num_def_l,
                           const ResultArrays &results_ref_l,
                           ResultArrays &results_def_l,
                           ResultArrays &results_def_r,
                           const Eigen::Matrix3d &F){


    // subset information
    const int ss_size_x = ss_grid.size_x;
    const int ss_size_y = ss_grid.size_y;
    const int ss_step = ss_grid.step;

    const int window_size_x = std::max(2*conf.max_disp, ss_size_x);
    const int window_size_y = std::max(2*conf.max_disp, ss_size_y);

    auto get_initial_guess_stereo = [&](std::vector<double> &p, double cx, double cy, double offset_x, double offset_y, bool print) {
        const int epi_search_area_x = std::max(2*conf.epi_search_distance, ss_size_x);
        const int epi_search_area_y = 2*conf.epi_distance_threshold + ss_size_y;
        // The rectified FFT writes six affine parameters even for a rigid seed.
        std::vector<double> fft_params(6);
        stereo::get_rigid_translation_from_rectified_fft(fft_params, cx, cy, ss_size_x, ss_size_y,
                                                            epi_search_area_x, epi_search_area_y, F,
                                                            interp_ref_l, interp_def_r, offset_x, offset_y, print);
        std::fill(p.begin(), p.end(), 0.0);
        std::copy_n(fft_params.begin(), std::min(fft_params.size(), p.size()), p.begin());
    };


    // progress bar
    std::string bar_title = "Temporal/Stereo matching for \033[1;4m" + conf.basenames[img_num_ref_l] + "\033[0m and \033[1;4m" + conf.basenames[img_num_def_l] + "\033[0m:";
    ProgressBar pbar(bar_title, ss_grid.active_total);
    std::atomic<int> current_progress(0);

    // Claim subsets once and publish each pair of results after both writes finish.
    std::vector<std::atomic<int>> computed_mask(ss_grid.num);
    for (auto& val : computed_mask) val.store(0);
    std::vector<std::atomic<bool>> results_ready(ss_grid.num);
    for (auto &ready : results_ready) ready.store(false, std::memory_order_relaxed);

    rg::QueueGlobal queue(omp_get_max_threads());


    std::atomic<bool> error_flag(false);
    std::string error_message;

    # pragma omp parallel
    {

        int tid = omp_get_thread_num();

        // Initialize ref and def subsets
        Subset<double> ss_def(ss_size_x, ss_size_y);
        Subset<double> ss_ref(ss_size_x, ss_size_y);

        // Optimization parameters
        auto opt_temporal = make_optimizer(conf.optimizer, conf.shape_func, conf.corr_crit,
                                           conf.max_iter, conf.precision, conf.threshold, ss_size_x*ss_size_y);
        auto opt_stereo = make_optimizer(conf.optimizer, conf.shape_func, conf.corr_crit,
                                         conf.max_iter, conf.precision, conf.threshold, ss_size_x*ss_size_y);

        opt_temporal->max_iter = 200;
        opt_stereo->max_iter = 200;

        // Allocate one FFT window per worker on first use.
        std::optional<FFTf> fft_float;
        std::optional<FFT> fft_double;

        auto get_initial_guess_temporal = [&](std::vector<double> &p, double cx, double cy) {
            double max_val = 0.0;
            if (conf.fft_precision == util::EFFTPrecision::FLOAT32) {
                if (!fft_float) fft_float.emplace(window_size_x, window_size_y);
                get_single_window_fftcc_peak_centre(*fft_float, p, max_val, cx, cy, 0, 0,
                                                    ss_size_x, ss_size_y, window_size_x, window_size_y,
                                                    interp_ref_l, interp_def_l, false);
            } else {
                if (!fft_double) fft_double.emplace(window_size_x, window_size_y);
                get_single_window_fftcc_peak_centre(*fft_double, p, max_val, cx, cy, 0, 0,
                                                    ss_size_x, ss_size_y, window_size_x, window_size_y,
                                                    interp_ref_l, interp_def_l, false);
            }
        };

        // ---------------------------------------------------------------------------------------------------------------------------
        // PROCESS THE SEED SUBSET
        // ---------------------------------------------------------------------------------------------------------------------------
        if (tid == 0) {

            // num seeds
            int num_seeds = conf.rg_seeds.size() / 2;


            for (int s = 0; s < num_seeds; s++){


                // --------------------------------------------------------------------------------
                // SUBSET INITIALIZATION
                // --------------------------------------------------------------------------------
                int seed_x = conf.rg_seeds[2*s];
                int seed_y = conf.rg_seeds[2*s+1];

                // seed coordinates
                int grid_x = seed_x / ss_step;
                int grid_y = seed_y / ss_step;
                int idx = -1;
                if (seed_x >= 0 && seed_y >= 0 && grid_x < ss_grid.num_ss_x && grid_y < ss_grid.num_ss_y) {
                    idx = ss_grid.mask[grid_y * ss_grid.num_ss_x + grid_x];
                }

                // if a seed subset is no longer active then we've hit a problemo
                if (idx < 0 || !ss_grid.active_ss[idx]) {
                    error_message = "Seed subset (" + std::to_string(seed_x) + "," +
                                    std::to_string(seed_y) + ") is no longer active.";
                    error_flag.store(true);
                    break;
                }

                double cx = ss_grid.coords[2*idx];
                double cy = ss_grid.coords[2*idx+1];

                // Extract reference subset and solve for starting seed point
                ss_ref.fill_from_centre_coords(cx, cy, interp_ref_l);
                ss_ref.shift_to_local_coordinates(cx, cy);

                // --------------------------------------------------------------------------------
                // TEMPORAL MATCHING
                // --------------------------------------------------------------------------------
                get_initial_guess_temporal(opt_temporal->p, cx, cy);

                OptResult seed_res = opt_temporal->solve(cx, cy, ss_ref, ss_def, interp_ref_l, interp_def_l, true);

                if (!rg::check_convergence(seed_x, seed_y, seed_res, error_message)) {
                    error_flag.store(true);
                    break;
                }


                // --------------------------------------------------------------------------------
                // STEREO MATCHING
                // --------------------------------------------------------------------------------
                get_initial_guess_stereo(opt_stereo->p, cx, cy, seed_res.u, seed_res.v, false);

                OptResult stereo_res = opt_stereo->solve(cx, cy, ss_ref, ss_def, interp_ref_l, interp_def_r, true);

                if (!rg::check_convergence(seed_x, seed_y, stereo_res, error_message)) {
                    error_flag.store(true);
                    break;
                }


                // --------------------------------------------------------------------------------
                // SORT RESULTS
                // --------------------------------------------------------------------------------
                // Both solves measure displacement from the current left reference centre.
                seed_res.u   += results_ref_l.u[idx];
                seed_res.v   += results_ref_l.v[idx];
                stereo_res.u += results_ref_l.u[idx];
                stereo_res.v += results_ref_l.v[idx];

                // append the results for the current subset to result vectors
                results_def_l.append(seed_res, idx);
                results_def_r.append(stereo_res, idx);
                results_ready[idx].store(true, std::memory_order_release);


                // ----------------------------------------------------------------------------
                // SORT QUEUE
                // ----------------------------------------------------------------------------
                computed_mask[idx].store(1);



                // loop over the neighbours for the initial seed point
                for (size_t n = 0; n < ss_grid.neigh[idx].size(); n++) {

                    if (stop_request) continue;

                    // ----------------------------------------------------------------------------
                    // SUBSET INITIALIZATION
                    // ----------------------------------------------------------------------------
                    int nidx = ss_grid.neigh[idx][n];

                    const double cx = ss_grid.coords[nidx*2];
                    const double cy = ss_grid.coords[nidx*2+1];

                    if (!ss_grid.active_ss[nidx]) {
                        error_message = "Direct neighbour (" + std::to_string(cx) + "," + std::to_string(cy) +
                                        ") of seed subset (" + std::to_string(seed_x) + "," + std::to_string(seed_y) +
                                        ") is no longer active. The seed subset failed to converge in a previous calculation";
                        error_flag.store(true);
                        break;
                    }

                    // fill the reference subset
                    ss_ref.fill_from_centre_coords(cx, cy, interp_ref_l);
                    ss_ref.shift_to_local_coordinates(cx, cy);

                    // ----------------------------------------------------------------------------
                    // TEMPORAL MATCHING
                    // ----------------------------------------------------------------------------
                    opt_temporal->copy_params_from_neigh(results_def_l.p, idx);

                    // perform optimization for seed point neighbours
                    OptResult nres = opt_temporal->solve(cx, cy, ss_ref, ss_def, interp_ref_l, interp_def_l, true);

                    if (!rg::check_convergence(seed_x, seed_y, nres, error_message, true)) {
                        error_flag.store(true);
                        break;
                    }

                    // ----------------------------------------------------------------------------
                    // STEREO MATCHING
                    // ----------------------------------------------------------------------------
                    opt_stereo->copy_params_from_neigh(results_def_r.p, idx);

                    OptResult stereo_res = opt_stereo->solve(cx, cy, ss_ref, ss_def, interp_ref_l, interp_def_r, true);

                    if (!rg::check_convergence(seed_x, seed_y, stereo_res, error_message, true)) {
                        error_flag.store(true);
                        break;
                    }

                    // ----------------------------------------------------------------------------
                    // SORT RESULTS
                    // ----------------------------------------------------------------------------
                    nres.u += results_ref_l.u[nidx];
                    nres.v += results_ref_l.v[nidx];
                    stereo_res.u += results_ref_l.u[nidx];
                    stereo_res.v += results_ref_l.v[nidx];

                    // append the results for the current subset to result vectors
                    results_def_l.append(nres, nidx);
                    results_def_r.append(stereo_res, nidx);
                    results_ready[nidx].store(true, std::memory_order_release);


                    // ----------------------------------------------------------------------------
                    // SORT QUEUE
                    // ----------------------------------------------------------------------------
                    computed_mask[nidx].store(1);

                    // Add points to queue
                    queue.push(0, {rg::Point(nidx,nres.cost)});

                    // update progress bar
                    if (g_debug_level>0){
                        int progress = current_progress.fetch_add(1);
                        if (omp_get_thread_num()==0) pbar.update(progress);
                    }
                }
                if (error_flag.load()) break;
            }
        }

        // ---------------------------------------------------------------------------------------------------------------------------
        // PROCESS ALL OTHER SUBSETS
        // ---------------------------------------------------------------------------------------------------------------------------
        #pragma omp barrier

        // TODO: reset seed location using the last computed point
        opt_temporal->max_iter = conf.max_iter;
        opt_stereo->max_iter = conf.max_iter;

        std::vector<rg::Point> temp_neigh;
        temp_neigh.reserve(4);

        rg::Point current(0, 0);

        while (!stop_request && !error_flag.load()) {

            if (!queue.pop(tid, current))
                break;

            temp_neigh.clear();

            // loop over neighbouring points
            for (size_t n = 0; n < ss_grid.neigh[current.idx].size(); n++) {


                // subset index of neighbour to the current point
                int nidx = ss_grid.neigh[current.idx][n];

                int expected = 0;
                expected = computed_mask[nidx].exchange(1);

                if (expected == 0) {

                    // ----------------------------------------------------------------------------
                    // SUBSET INITIALIZATION
                    // ----------------------------------------------------------------------------
                    double cx = ss_grid.coords[nidx*2];
                    double cy = ss_grid.coords[nidx*2+1];

                    OptResult nres(opt_temporal->num_params);
                    OptResult stereo_res(opt_stereo->num_params);

                    // if the subset is no longer active then skip
                    if (!ss_grid.active_ss[nidx]){
                        results_def_l.append(nres, nidx);
                        results_def_r.append(stereo_res, nidx);
                        results_ready[nidx].store(true, std::memory_order_release);
                        continue;
                    }

                    // fill the reference subset
                    ss_ref.fill_from_centre_coords(cx, cy, interp_ref_l);
                    ss_ref.shift_to_local_coordinates(cx, cy);

                    if (ss_ref.sum != 0) {
                        if (!opt_temporal->copy_params_from_neigh(
                                results_def_l.p, results_def_l.cost, results_def_l.valid_match,
                                results_ready, ss_grid, nidx, current.idx)) {
                            get_initial_guess_temporal(opt_temporal->p, cx, cy);
                        }
                        const double initial_u = opt_temporal->p[0];
                        const double initial_v = opt_temporal->p[1];
                        nres = opt_temporal->solve(cx, cy, ss_ref, ss_def, interp_ref_l, interp_def_l);

                        if (!opt_stereo->copy_params_from_neigh(
                                results_def_r.p, results_def_r.cost, results_def_r.valid_match,
                                results_ready, ss_grid, nidx, current.idx)) {
                            get_initial_guess_stereo(opt_stereo->p, cx, cy,
                                                     nres.valid_match ? nres.u : initial_u,
                                                     nres.valid_match ? nres.v : initial_v, false);
                        }
                        stereo_res = opt_stereo->solve(cx, cy, ss_ref, ss_def,
                                                       interp_ref_l, interp_def_r, true);
                    }

                    // ----------------------------------------------------------------------------
                    // SORT RESULTS
                    // ----------------------------------------------------------------------------
                    nres.u += results_ref_l.u[nidx];
                    nres.v += results_ref_l.v[nidx];
                    stereo_res.u += results_ref_l.u[nidx];
                    stereo_res.v += results_ref_l.v[nidx];

                    // append results
                    results_def_l.append(nres, nidx);
                    results_def_r.append(stereo_res, nidx);
                    results_ready[nidx].store(true, std::memory_order_release);

                    // ----------------------------------------------------------------------------
                    // SORT QUEUE
                    // ----------------------------------------------------------------------------
                    temp_neigh.emplace_back(nidx, nres.cost);

                    // update progress bar
                    if (g_debug_level>0){
                        int progress = current_progress.fetch_add(1);
                        if (omp_get_thread_num()==0) pbar.update(progress);
                    }
                }
            }
            queue.push(tid, temp_neigh);
        }
    }
    if (g_debug_level>0){
        pbar.finish();
    }

    raise_on_interrupt();

    if (error_flag.load()) {
        throw std::runtime_error(error_message);
    }
}
