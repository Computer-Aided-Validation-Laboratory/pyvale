# ================================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ================================================================================

from logging import debug
import numpy as np
from pathlib import Path
from typing import Literal

# pyvale
import pyvale.dic.diccpp as diccpp
import pyvale.calib.calibcpp as calibcpp
import pyvale.dic._dicchecks as dicchecks
import pyvale.common.util as common_util
from pyvale.calib.calibdataclass import Calib
from pyvale.dic.dicenum import ECorrCrit, EShape, EInterp, EScanMethod, EIncrementalMethod, EOptimizer, ELayout, EResidualMode, EStereoMode
import pyvale.commoncpp.commoncpp as commoncpp
from pyvale.dic.dicresults import from_in_memory


def _reference_pair_index(
    basenames0: list[str],
    fullpaths0: list[str],
    image_arrays0: list[np.ndarray] | None,
    basenames1: list[str],
    fullpaths1: list[str],
    image_arrays1: list[np.ndarray] | None,
) -> int | None:
    """Find the first deformed pair which is identical to the reference pair."""
    def _same_entry(
        ref_path: str,
        candidate_path: str,
        ref_array: np.ndarray | None,
        candidate_array: np.ndarray | None,
    ) -> bool:
        if ref_array is not None and candidate_array is not None:
            return np.array_equal(ref_array, candidate_array)
        if ref_path and candidate_path:
            return Path(ref_path).resolve() == Path(candidate_path).resolve()
        return False

    match0 = None
    match1 = None
    for i in range(1, len(basenames0)):
        ref_array0 = image_arrays0[0] if image_arrays0 is not None else None
        candidate_array0 = image_arrays0[i] if image_arrays0 is not None else None
        if _same_entry(fullpaths0[0], fullpaths0[i], ref_array0, candidate_array0):
            match0 = i
            break

    for i in range(1, len(basenames1)):
        ref_array1 = image_arrays1[0] if image_arrays1 is not None else None
        candidate_array1 = image_arrays1[i] if image_arrays1 is not None else None
        if _same_entry(fullpaths1[0], fullpaths1[i], ref_array1, candidate_array1):
            match1 = i
            break

    if (match0 is None) != (match1 is None):
        raise ValueError(
            "The reference image must either be present in both stereo "
            "deformed sequences or in neither sequence."
        )
    if match0 is not None and match0 != match1:
        raise ValueError(
            "The reference image pair occurs at different positions in the "
            "two stereo deformed sequences."
        )
    return match0


def calculate_3d(reference: list[np.ndarray] | list[str] | list[Path],
                 deformed:  list[np.ndarray] | list[str] | list[Path],
                 roi_mask: np.ndarray,
                 calibration: Calib,
                 seed: list[int] | list[np.int32] | list[tuple[int, int]] | np.ndarray,
                 subset_size: int = 21,
                 subset_step: int = 10,
                 correlation_criteria: Literal["ZNSSD", "NSSD", "SSD"] | ECorrCrit = ECorrCrit.ZNSSD,
                 shape_function: Literal["AFFINE", "QUAD", "RIGID"] | EShape = EShape.AFFINE,
                 optimizer: Literal["ICGN", "FALM"] | EOptimizer = EOptimizer.ICGN,
                 interpolation_routine: Literal["BSPLINE", "HERMITE"] | EInterp = EInterp.BSPLINE,
                 max_iterations: int=40,
                 precision: float=0.001,
                 threshold: float=0.9,
                 num_threads: int | None = None,
                 max_displacement: int=128,
                 epi_search_distance: int=100,
                 epi_distance_threshold: int=2,
                 method: Literal["MULTIWINDOW_RG", "SINGLEWINDOW_RG", "MULTIWINDOW", "RASTER"] | EScanMethod = EScanMethod.MULTIWINDOW_RG,
                 incremental_update: Literal["OFF", "IMAGE", "COST", "ITER"] | EIncrementalMethod = EIncrementalMethod.OFF,
                 incremental_update_value: float | int=1,
                 multiwindow_overlap: float=0.0,
                 multiwindow_subset_sizes: list[int] = [],
                 multiwindow_search_areas: list[int] = [],
                 fft_filter: bool=True,
                 fft_filter_threshold: float=3.0,
                 fft_filter_radius: int=3,
                 fft_filter_corr_power: float=2.0,
                 fft_save: bool=False,
                 fft_precision: Literal["F64","F32"]="F32",
                 output_results: bool = True,
                 output_residual: Literal["NONE", "DIRECT", "CORRECTED"] | EResidualMode = EResidualMode.NONE,
                 layout: Literal["COLUMN", "MATRIX"] | ELayout = ELayout.COLUMN,
                 output_basepath: Path | str = "./",
                 output_binary: bool=False,
                 output_prefix: str="dic_results_",
                 output_delimiter: str=",",
                 output_below_threshold: bool=False,
                 output_shape_params: bool=False,
                 output_precision: int = 8,
                 partial_subset: float=1.0,
                 partial_subset_multiwindow: float=0.7,
                 image_filter_kernel: int=5,
                 image_filter_sigma: float=1.0,
                 stereo_mode: Literal["SEPARATE", "JOINT"] | EStereoMode = EStereoMode.SEPARATE,
                 print_level: int=2):

    """
    Perform Stereo Digital Image Correlation (DIC) between a reference image and one or more deformed images.

    This function wraps a C++ DIC engine by preparing configuration parameters,
    performing input validation, and dispatching image data and settings. It supports
    pixel-level displacement and strain measurement over a defined region of interest (ROI).

    Parameters
    ----------
    reference : np.ndarray, str or pathlib.Path
        The reference image (2D array) or path to the image file.
    deformed : np.ndarray, str , pathlib.Path or list[pathlib.Path]
        The deformed image(s) (3D array for multiple images) or path/pattern to image files.
    roi_mask : np.ndarray
        A binary mask indicating the Region of Interest (ROI) for analysis (same size as image).
    seed : list[int], list[np.int32], list[tuple[int, int]] or np.ndarray
        Coordinates of the seed points for Reliability-Guided (RG) scanning. Accepts either
        the existing flat format ``[x0, y0, x1, y1, ...]`` or tuple format
        ``[(x0, y0), (x1, y1), ...]``. If the method is not RG, this will be ignored.
    subset_size : int, optional
        Size of the square subset window in pixels (default: 21). Must be odd
        except for the FFT-only ``"MULTIWINDOW"`` method, which also supports
        even sizes.
    subset_step : int, optional
        Step size between subset centers in pixels (default: 10).
    correlation_criteria : str, optional
        Metric for matching subsets: ``"ZNSSD"``, ``"NSSD"`` or ``"SSD"`` (default: ``"ZNSSD"``).
    shape_function : str, optional
        Deformation model: e.g., "AFFINE", "RIGID" (default: "AFFINE").
    interpolation_routine : str, optional
        Interpolation method used on image intensity. Options are ``"BSPLINE"`` and ``"HERMITE"``. 
        Implementation details can be found in our DIC theory documentation. (default: ``“BSPLINE”``).
    max_iterations : int, optional
        Maximum number of iterations allowed for subset optimization (default: 40).
    precision : float, optional
        Precision threshold for iterative optimization convergence (default: 0.001).
    threshold : float, optional
        Minimum correlation/cost coefficient value to be considered a matching subset (default: 0.9).
    num_threads : int, optional
        Number of threads to use for parallel computation (default: None, uses all available).
    max_displacement : int, optional
        Estimate for the Maximum displacement for images from the same camera in any 
        direction (in pixels) (default: 128).
    epi_search_distance : int, optional
        Estimate for the maximum distance along the epipolar line (in pixels) between an identical point in
        the left and right image (default: 100).
    epi_distance_threshold : int, optional
        Perpendicular tolerance around the epipolar line in pixels for the stereo FFT search. The FFT
        search height is ``2 * epi_distance_threshold + subset_size`` (default: 2).
        The final undistorted epipolar error must also be within this limit
        for triangulation.
    method : str, optional
        The core algorithmic method used to perform the DIC.

        Options include:

        * ``"MULTIWINDOW_RG"``: Multi-window Reliability-Guided DIC
          (best overall approach).

        * ``"SINGLEWINDOW_RG"``: Uses a single window for the rigid estimate
          for each subset. The size of the window is determined by the
          ``max_displacement`` parameter.

        * ``"MULTIWINDOW"``: Uses only the multi-window FFT strategy.

        * ``"RASTER"``: No FFT initialization. Performs a raster scan of
          the image.

    incremental_update : str or EIncrementalMethod, optional
        Condition for updating reference images. Use ``"OFF"`` to disable
        incremental reference updates. Options include:
        ``"IMAGE"`` to update every ``N`` images, ``"COST"`` to update when the average ZNCC cost
        value falls below a threshold, ``"ITER"`` to update when the average number
        of subset optimizer iterations exceeds a threshold. (default: ``"OFF"``).
    incremental_update_value : float, optional
        Value corresponding to ``incremental_update``. For example,
        if the condition is "IMAGE", this would be the number of images after
        which to update the reference. If the condition is ``"COST"``, this would be
        the cost threshold for updating. If the condition is ``"ITER"``, this would
        be the iteration threshold for updating. (default: 1).
    multiwindow_overlap : int, optional
        For multi-window methods, the percentage overlap between adjacent FFT windows 
        at each level (default: 50).
    multiwindow_template : list[int], optional
        List of template window sizes for the multi-window FFT approach. If
        None, defaults to powers of 2 with the largest window size determined by
        the next power of 2 above ``max_displacement`` (default: ``None``).
    multiwindow_search : list[int], optional
        List of search window sizes for the multi-window FFT approach. If None,
        defaults to the corresponding template window size (default: ``None``).
    fft_filter : bool, optional
        Enables outlier filtering for rigid FFT displacement estimates at each
        FFTCC window size. (default: ``False``)
    fft_filter_threshold : float, optional
        Rejection threshold for the FFT displacement outlier filter. Larger
        values are more tolerant, while smaller values reject more vectors.
        (default: ``3.0``)
    fft_filter_radius : int, optional
        Neighbourhood radius, in subset-grid steps, used by the FFT displacement
        outlier filter. (default: ``3``)
    fft_filter_corr_power : float, optional
        Exponent applied to correlation confidence when weighting neighbours in
        the FFT displacement outlier filter. (default: ``2.0``)
    fft_precision : str, optional
        Floating-point precision for FFT-only windowing buffers. Options are ``"F32"``
        for single precision and ``"F64"`` for double precision. (default: ``"F32"``).
    output_basepath : str or pathlib.Path, optional
        Directory path where output files will be written (default: ``"./"``).
    output_binary : bool, optional
        Whether to write output in binary format (default: False).
    output_prefix : str, optional
        Prefix for all output files (default: ``"dic_results_"``). results will be
        named with output_prefix + original filename. THe extension will be
        changed to ``".csv"`` or ``".dic2d"`` depending on whether outputting as a binary.
    output_delimiter : str, optional
        Delimiter used in text output files (default: ``","``).
    output_precision : int, optional
        Number of significant digits used when writing floating-point CSV output (default: ``8``).
    output_below_threshold : bool, optional
        If ``True``, subset results with cost values that did not exceed the cost threshold
        will still be present in output (default: ``False``).
    output_shape_params : bool, optional
        If True, all shape parameters will be saved in the output files (default: ``False``).
    partial_subset : float, optional
        Minimum fraction of subset pixels inside the ROI for the final window,
        between 0 and 1 inclusive (default: 1.0). Subsets must still fit entirely
        inside the image. Smaller values allow partial ROI coverage.
    partial_subset_multiwindow : float, optional
        Minimum ROI filling fraction for intermediate multiwindow levels,
        between 0 and 1 inclusive (default: 0.7).
    image_filter_kernel : int, optional
        Image Gaussian prefilter kernel size. Use 1 to disable filtering,
        or an odd value >= 3 to enable it (default: 5).
    image_filter_sigma : float, optional
        Standard deviation of the Gaussian image prefilter (default: 1.0).
    print_level:

    Returns
    -------
    Results
        The in-memory ``Results`` dataclass. When ``output_results`` is True,
        the normal DIC result files are also written to ``output_basepath``.

    output_residual : {"NONE", "DIRECT", "CORRECTED"}, optional
        ``"NONE"`` disables residual output. ``"DIRECT"`` writes the
        signed Eq. (7) residual ``f - g``. ``"CORRECTED"`` writes the
        signed illumination-corrected Eq. (8) residual using interpolated
        local brightness and contrast fields (default: ``"NONE"``).

    Raises
    ------
    ValueError
        If input checks fail (e.g., invalid image sizes, unsupported parameters).
    FileNotFoundError
        If provided file paths do not exist.
    """



    dicchecks._check_partial_subsets(partial_subset, partial_subset_multiwindow)

    dicchecks._check_image_filter(image_filter_kernel, image_filter_sigma)

    if (print_level>0):
        common_util.print_pyvale_banner()
        common_util.print_title("Initial Checks")

    # make sure ROI is in the correct format
    roi_c = np.ascontiguousarray(roi_mask)

    # do checks on vars in python land
    basenames0, fullpaths0, w0, h0, _, image_arrays0 = dicchecks._check_images(
        reference[0], deformed[0], roi_mask, print_level, camera_index=0
    )
    basenames1, fullpaths1, w1, h1, _, image_arrays1 = dicchecks._check_images(
        reference[1], deformed[1], roi_mask, print_level, camera_index=1
    )

    assert(w0 == w1)
    assert(h0 == h1)
    assert(len(basenames0) == len(basenames1))
    assert(len(fullpaths0) == len(fullpaths1))

    # The reference stereo pair is reconstructed once by the C++ engine and
    # written as the zero-displacement output frame. If it is also supplied as
    # the first member of the deformed sequence, remove that pair after the
    # normal image checks so it is not correlated a second time.
    reference_pair_idx = _reference_pair_index(
        basenames0, fullpaths0, image_arrays0,
        basenames1, fullpaths1, image_arrays1,
    )
    if reference_pair_idx is not None:
        del basenames0[reference_pair_idx]
        del fullpaths0[reference_pair_idx]
        del basenames1[reference_pair_idx]
        del fullpaths1[reference_pair_idx]
        if image_arrays0 is not None:
            del image_arrays0[reference_pair_idx]
        if image_arrays1 is not None:
            del image_arrays1[reference_pair_idx]

    basenames = basenames0 + basenames1
    fullpaths = fullpaths0 + fullpaths1
    image_arrays = None
    if image_arrays0 is not None or image_arrays1 is not None:
        if image_arrays0 is None or image_arrays1 is None:
            raise ValueError("Stereo DIC array inputs must be arrays for both cameras or paths for both cameras.")
        image_arrays = image_arrays0 + image_arrays1

    # string to enum
    method_enum = EScanMethod(method)
    stereo_mode_enum = EStereoMode(stereo_mode)
    if stereo_mode_enum == EStereoMode.JOINT and method_enum not in (
        EScanMethod.SINGLEWINDOW_RG,
        EScanMethod.MULTIWINDOW_RG,
    ):
        raise ValueError(
            'stereo_mode="JOINT" requires method="SINGLEWINDOW_RG" or "MULTIWINDOW_RG"'
        )
    shape_function_enum = EShape(shape_function)
    correlation_criteria_enum = ECorrCrit(correlation_criteria)
    optimizer_enum = EOptimizer(optimizer)
    interpolation_routine_enum = EInterp(interpolation_routine)
    incremental_update_enum = EIncrementalMethod(incremental_update)
    if isinstance(output_residual, bool):
        # Keep compatibility with the earlier boolean switch: True selects
        # the uncorrected Eq. (7) residual, False disables residual output.
        residual_mode_enum = EResidualMode.DIRECT if output_residual else EResidualMode.NONE
    else:
        residual_mode_enum = EResidualMode(output_residual)

    if incremental_update_enum != EIncrementalMethod.OFF:
        dicchecks._check_incremental_update_value(
            incremental_update_enum.value,
            incremental_update_value,
        )

    # checks on the config
    mw_overlap, mw_subset_size, mw_search_area  = dicchecks._multiwindow_init(subset_size,
                                                                 subset_step,
                                                                 w0, h1,
                                                                 max_displacement, 
                                                                 multiwindow_overlap, 
                                                                 multiwindow_subset_sizes, 
                                                                 multiwindow_search_areas)



    # checks on the config
    dicchecks._check_thresholds(threshold, precision)
    common_util.check_output_directory(str(output_basepath), output_prefix, print_level)
    dicchecks._check_subsets(subset_size, subset_step, method_enum.value)
    updated_seeds = dicchecks._check_and_update_rg_seed(seed, roi_mask, method_enum.value, w0, h0, subset_size, subset_step)
    num_params = dicchecks._check_shape_function(shape_function_enum)

    # Assign values to config struct for c++ land
    config = diccpp.Config()
    config.ss_step = subset_step
    config.ss_size = subset_size
    config.partial_subset = partial_subset
    config.partial_subset_multiwindow = partial_subset_multiwindow
    config.max_iter = max_iterations
    config.precision = precision
    config.threshold = threshold
    config.corr_crit = getattr(diccpp.CorrCrit, correlation_criteria_enum.name)
    config.shape_func = getattr(diccpp.ShapeFunc, shape_function_enum.name)
    config.optimizer = getattr(diccpp.Optimizer, optimizer_enum.name)
    config.interp_routine = getattr(diccpp.InterpRoutine, interpolation_routine_enum.name)
    config.shape_func = getattr(diccpp.ShapeFunc, shape_function_enum.name)
    config.scan_method = getattr(diccpp.ScanMethod, method_enum.name)
    config.stereo_mode = getattr(diccpp.StereoMode, stereo_mode_enum.name)
    config.incremental = incremental_update_enum != EIncrementalMethod.OFF
    config.incremental_update_cond = (
        getattr(diccpp.IncrementalCond, incremental_update_enum.name)
        if config.incremental
        else diccpp.IncrementalCond.IMAGE
    )
    config.incremental_update_val = incremental_update_value
    config.px_hori = w0
    config.px_vert = h0
    config.num_def_img = len(basenames0)-1 # subtract ref image
    config.num_params = num_params
    config.rg_seeds = updated_seeds
    config.basenames = basenames
    config.fullpaths = fullpaths
    config.debug_level = print_level
    config.image_filter_kernel = image_filter_kernel
    config.image_filter_sigma = image_filter_sigma
    config.residual_mode = getattr(diccpp.ResidualMode, residual_mode_enum.name)
    config.epi_search_distance = epi_search_distance
    config.epi_distance_threshold = epi_distance_threshold
    config.max_disp = max_displacement

    # sort precision to use for FFT windowing
    if fft_precision=="F32":
        config.fft_precision = diccpp.FFTPrecision.FLOAT32
    elif fft_precision=="F64":
        config.fft_precision = diccpp.FFTPrecision.FLOAT64
    else:
        raise ValueError("fft_precision must be one of: F64, F32")

    multiwindowconf = diccpp.MultiwindowConfig()
    multiwindowconf.overlap = mw_overlap
    multiwindowconf.subset_size = mw_subset_size
    multiwindowconf.search_area = mw_search_area
    multiwindowconf.fft_filter = fft_filter
    multiwindowconf.fft_filter_threshold = fft_filter_threshold
    multiwindowconf.fft_filter_radius = fft_filter_radius
    multiwindowconf.fft_filter_corr_power = fft_filter_corr_power
    multiwindowconf.fft_save = fft_save

    # assigning c++ struct vals for save config
    saveconf = commoncpp.SaveConfig()
    saveconf.basepath = str(output_basepath)
    saveconf.binary = output_binary
    saveconf.prefix = output_prefix
    saveconf.delimiter = output_delimiter
    saveconf.output_below_threshold = output_below_threshold
    saveconf.shape_params = output_shape_params
    saveconf.output_residual = residual_mode_enum != EResidualMode.NONE
    saveconf.output_results = output_results
    saveconf.precision = output_precision


    # Convert cam0
    cpp_cam0 = calibcpp.CamIntrinsics()
    cpp_cam0.fx = calibration.cam0.fx
    cpp_cam0.fy = calibration.cam0.fy
    cpp_cam0.fs = calibration.cam0.fs
    cpp_cam0.cx = calibration.cam0.cx
    cpp_cam0.cy = calibration.cam0.cy
    cpp_cam0.distortion = calibration.cam0.distortion.tolist()

    # Convert cam1
    cpp_cam1 = calibcpp.CamIntrinsics()
    cpp_cam1.fx = calibration.cam1.fx
    cpp_cam1.fy = calibration.cam1.fy
    cpp_cam1.fs = calibration.cam1.fs
    cpp_cam1.cx = calibration.cam1.cx
    cpp_cam1.cy = calibration.cam1.cy
    cpp_cam1.distortion = calibration.cam1.distortion.tolist()

    # Create C++ Calib object
    calib = calibcpp.Calib()
    calib.cam0 = cpp_cam0
    calib.cam1 = cpp_cam1
    calib.rotation = calibration.rotation
    calib.translation = calibration.translation


    config.stereo = True

    #set the number of OMP threads
    if num_threads is not None:
        commoncpp.set_num_threads(num_threads)

    dicchecks._print_config_summary(
        w0, h0, config.num_def_img, max_iterations, correlation_criteria,
        shape_function, interpolation_routine, fft_filter,
        fft_filter_threshold, fft_filter_radius, fft_filter_corr_power, method_enum.value,
        precision, threshold, max_displacement, subset_size, subset_step,
        num_threads, print_level, updated_seeds, epi_search_distance,
        config.epi_distance_threshold
    )

    # calling the c++ dic engine
    with diccpp.ostream_redirect(stdout=True, stderr=True):
        if image_arrays is None:
            results = diccpp.engine_results(roi_c, calib, config, multiwindowconf, saveconf)
        else:
            results = diccpp.engine_images_results(
                image_arrays, roi_c, calib, config, multiwindowconf, saveconf)

    # Stereo in-memory results include the reconstructed reference frame
    # followed by the left-camera deformed frames.
    return from_in_memory(results, layout=layout, filenames=basenames0)
