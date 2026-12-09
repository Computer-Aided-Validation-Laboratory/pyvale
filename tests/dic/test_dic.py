"""
================================================================================
example: thermocouples on a 2d plate

pyvale: the python validation engine
license: mit
copyright (c) 2024 the computer aided validation team
================================================================================
"""
from collections.abc import Generator
import glob
import os
from pathlib import Path
import shutil

os.environ["OMP_NUM_THREADS"] = "1"

from PIL import Image
import numpy as np
import pytest
import pyvale.dic as dic
import pyvale.data as dataset
import pyvale.calib as calib


TEST_DIR = Path(__file__).resolve().parent

ref0 = dataset.dic_plate_rigid_cam0_ref()
ref1 = dataset.dic_plate_rigid_cam1_ref()
def0 = dataset.dic_plate_rigid_cam0_def_small()
def1 = dataset.dic_plate_rigid_cam1_def_small()

ref0_hydro = dataset.dic_plate_with_hydro_cam0_ref()
def0_hydro = dataset.dic_plate_with_hydro_cam0_def()

def0_25px = dataset.dic_plate_rigid_cam0_def_25px()
def0_50px = dataset.dic_plate_rigid_cam0_def_50px()


calib_rigid = calib.loadtxt(dataset.dic_ex08_stereo_calibration())


def_large = [def0_25px, def0_50px]

roi_rigid = dic.RegionOfInterest(ref_image=ref0)
roi_hydro = dic.RegionOfInterest(ref_image=ref0_hydro)
roi_rigid.rect_boundary(left=400, right=400, bottom=650, top=650)
roi_hydro.rect_boundary(left=400, right=400, bottom=580, top=580)

plate_seed = [520, 770]
synthetic_seed = [50, 200]

# ------------------------------------------------------------------------------
# Images
# ------------------------------------------------------------------------------

ref_image = Image.open(ref0)

if isinstance(def0, list):
    files = sorted(def0)
else:
    files = sorted(def0.parent.glob(def0.name))

ref_arr = np.array(ref_image)

# First deformed image used for intensity scaling tests
def_image = Image.open(files[2]) # 0.8 px displacement
def_arr = np.array(def_image)

original_dtype = def_arr.dtype

scale = 0.5
offset = 50

def_arr_float = def_arr.astype(np.float32)

def_arr_scaled = (def_arr_float * scale).astype(original_dtype)
def_arr_scaled_offset = (def_arr_float * scale + offset).astype(original_dtype)

# ------------------------------------------------------------------------------
# Ground truth displacements
# ------------------------------------------------------------------------------
u = [0.0, 0.4, 0.8, 1.0]
RIGID_MM_PER_PX = 0.1


# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

def _clean_dir_contents(path: Path) -> None:
    if not path.is_dir():
        return
    for item in path.glob("*"):
        if item.is_file() or item.is_symlink():
            item.unlink(missing_ok=True)
        elif item.is_dir():
            shutil.rmtree(item, ignore_errors=True)


@pytest.fixture
def dic_temp_dir(tmp_path: Path) -> Generator[Path, None, None]:
    """Provide a clean temporary output directory before and after each test."""
    _clean_dir_contents(tmp_path)
    yield tmp_path
    _clean_dir_contents(tmp_path)


@pytest.fixture(params=["FALM", "ICGN"])
def optimizer(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture(autouse=True)
def clean_repo_dic_dir() -> Generator[None, None, None]:
    """Purge any stale CSV outputs in tests/dic before and after every test."""
    patterns = ("test_*.csv", "dic_results_*.csv", "test_fft_*.csv")
    for pattern in patterns:
        for f in TEST_DIR.glob(pattern):
            f.unlink(missing_ok=True)
    yield
    for pattern in patterns:
        for f in TEST_DIR.glob(pattern):
            f.unlink(missing_ok=True)


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

def validate_col(
    csv_file: str | Path,
    gt: float,
    col: int,
    rtol: float,
    atol: float,
) -> None:
    dic_data = np.loadtxt(csv_file, skiprows=1, delimiter=",")
    gt_u = np.full(dic_data.shape[0], gt)

    np.testing.assert_allclose(
        gt_u,
        dic_data[:, col],
        rtol=rtol,
        atol=atol,
        err_msg=f"Displacement mismatch for {gt} px",
    )


def validate(
    output_pattern: str | Path,
    gt: list[float],
    atol: float,
    rtol: float = 0.0,
    atol_stereo: float = 0.001,
    stereo: bool = False,
) -> None:
    output_files = sorted(glob.glob(str(output_pattern)))

    if stereo:
        # Stereo output include reconstructed ref img.
        output_files.sort(key=lambda file: ("ref_img" not in Path(file).name, file))

    assert len(output_files) == len(gt), (
        f"Expected {len(gt)} output files but found {len(output_files)}"
    )

    for gt_i, output_file in zip(gt, output_files):
        # check horizontal displacement PIXELS
        validate_col(output_file, gt_i, 2, rtol, atol)

        # check vertical displacement PIXELS
        validate_col(output_file, -1.0 * gt_i, 3, rtol, atol)

        if stereo:
            # check horizontal displacement MM
            validate_col(output_file, RIGID_MM_PER_PX * gt_i, 13, rtol, atol_stereo)

            # check vertical displacement MM
            validate_col(output_file, -RIGID_MM_PER_PX * gt_i, 14, rtol, atol_stereo)


def validate_hydro(
    output_pattern: str | Path,
    gt: list[float],
    atol: float,
    rtol: float = 0.0,
) -> None:
    output_files = sorted(glob.glob(str(output_pattern)))

    assert len(output_files) == len(gt), (
        f"Expected {len(gt)} output files but found {len(output_files)}"
    )

    for edge_disp, output_file in zip(gt, output_files):
        dic_data = np.loadtxt(output_file, skiprows=1, delimiter=",")

        x = dic_data[:, 0]
        y = dic_data[:, 1]
        u = dic_data[:, 2]
        v = dic_data[:, 3]

        # The 100 x 150 mm specimen spans 1000 x 1500 px in cam0.
        # Subset coordinates index pixel centres, hence the half-pixel offset.
        cx = calib_rigid.cam0.cx - 0.5
        cy = calib_rigid.cam0.cy - 0.5
        width = 1000.0
        height = 1500.0

        u_gt = 2.0 * edge_disp * (x - cx) / width
        v_gt = 2.0 * edge_disp * (y - cy) / height

        np.testing.assert_allclose(
            u,
            u_gt,
            rtol=rtol,
            atol=atol,
            err_msg=f"Horizontal displacement mismatch ({edge_disp} px)",
        )
        np.testing.assert_allclose(
            v,
            v_gt,
            rtol=rtol,
            atol=atol,
            err_msg=f"Vertical displacement mismatch ({edge_disp} px)",
        )


def test_2d_returned_results_match_saved_text_results(
    dic_temp_dir: Path, optimizer: str
) -> None:
    """The in-memory result should contain the same values as text output."""
    output_prefix = "test_in_memory_"

    common_args = dict(
        reference=ref0,
        deformed=def0,
        roi_mask=roi_rigid.mask,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="ZNSSD",
        shape_function="AFFINE",
        method="RASTER",
        output_basepath=dic_temp_dir,
        output_prefix=output_prefix,
        output_below_threshold=True,
        image_filter_kernel=1,
        optimizer=optimizer,
    )
    dic.calculate_2d(**common_args, output_results=False)
    returned = dic.calculate_2d(
        **common_args,
        output_results=True,
        layout="column",
    )

    output_files = sorted(dic_temp_dir.glob(f"{output_prefix}*.csv"))
    input_files = sorted(files)
    assert len(output_files) == len(input_files)
    assert returned.filenames == [file.name for file in input_files]

    for frame, output_file in enumerate(output_files):
        saved = np.loadtxt(output_file, skiprows=1, delimiter=",")
        np.testing.assert_allclose(saved[:, 0], returned.ss_x)
        np.testing.assert_allclose(saved[:, 1], returned.ss_y)
        np.testing.assert_allclose(saved[:, 2], returned.u_px[frame], equal_nan=True)
        np.testing.assert_allclose(saved[:, 3], returned.v_px[frame], equal_nan=True)
        np.testing.assert_allclose(saved[:, 4], returned.mag_px[frame], equal_nan=True)
        np.testing.assert_array_equal(saved[:, 5], returned.converged[frame])
        np.testing.assert_allclose(saved[:, 6], returned.cost[frame], equal_nan=True)
        np.testing.assert_allclose(saved[:, 7], returned.ftol[frame], equal_nan=True)
        np.testing.assert_allclose(saved[:, 8], returned.xtol[frame], equal_nan=True)
        np.testing.assert_allclose(saved[:, 9], returned.niter[frame], equal_nan=True)


# ------------------------------------------------------------------------------
# SSD
# ------------------------------------------------------------------------------

def test_2d_ssd_rigid(dic_temp_dir: Path, optimizer: str) -> None:
    dic.calculate_2d(
        reference=ref0,
        deformed=def0,
        roi_mask=roi_rigid.mask,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="SSD",
        shape_function="AFFINE",
        method="MULTIWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_ssd_rigid_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    output_files = dic_temp_dir / "test_ssd_rigid_*.csv"
    validate(output_pattern=output_files, gt=u, atol=0.01)


# ------------------------------------------------------------------------------
# NSSD
# ------------------------------------------------------------------------------

def test_2d_nssd_scaled_image_rigid(dic_temp_dir: Path, optimizer: str) -> None:
    dic.calculate_2d(
        reference=ref_arr,
        deformed=def_arr_scaled,
        roi_mask=roi_rigid.mask,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="NSSD",
        shape_function="AFFINE",
        method="MULTIWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_2d_nssd_scaled_image_rigid_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    output_file = (
        dic_temp_dir
        / "test_2d_nssd_scaled_image_rigid_def_img_0000.csv"
    )

    validate(output_pattern=output_file, gt=[0.8], atol=0.01, stereo=False)


# ------------------------------------------------------------------------------
# ZNSSD
# ------------------------------------------------------------------------------

def test_2d_znssd_scaled_offset_image_rigid(
    dic_temp_dir: Path,
    optimizer: str,
) -> None:
    dic.calculate_2d(
        reference=ref_arr,
        deformed=def_arr_scaled_offset,
        roi_mask=roi_rigid.mask,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="ZNSSD",
        shape_function="AFFINE",
        method="MULTIWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_2d_znssd_scaled_offset_image_rigid_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    output_file = (
        dic_temp_dir
        / "test_2d_znssd_scaled_offset_image_rigid_def_img_0000.csv"
    )

    validate(output_pattern=output_file, gt=[0.8], atol=0.01, stereo=False)


# ------------------------------------------------------------------------------
# Raster ZNSSD Affine
# ------------------------------------------------------------------------------

def test_2d_image_scan_znssd_affine(
    dic_temp_dir: Path, optimizer: str
) -> None:
    dic.calculate_2d(
        reference=ref0,
        deformed=def0,
        roi_mask=roi_rigid.mask,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="ZNSSD",
        shape_function="AFFINE",
        method="RASTER",
        output_basepath=dic_temp_dir,
        output_prefix="test_2d_image_scan_znssd_affine_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate(
        dic_temp_dir / "test_2d_image_scan_znssd_affine_*.csv",
        u,
        atol=0.01,
    )


# ------------------------------------------------------------------------------
# Raster ZNSSD Rigid
# ------------------------------------------------------------------------------

def test_2d_image_scan_znssd_rigid(
    dic_temp_dir: Path, optimizer: str
) -> None:
    dic.calculate_2d(
        reference=ref0,
        deformed=def0,
        roi_mask=roi_rigid.mask,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="ZNSSD",
        shape_function="RIGID",
        method="RASTER",
        output_basepath=dic_temp_dir,
        output_prefix="test_2d_image_scan_znssd_rigid_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate(
        dic_temp_dir / "test_2d_image_scan_znssd_rigid_*.csv",
        u,
        atol=0.01,
    )


# ------------------------------------------------------------------------------
# Raster NSSD
# ------------------------------------------------------------------------------

def test_2d_image_scan_nssd_affine(
    dic_temp_dir: Path, optimizer: str
) -> None:
    dic.calculate_2d(
        reference=ref0,
        deformed=def0,
        roi_mask=roi_rigid.mask,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="NSSD",
        shape_function="AFFINE",
        method="RASTER",
        output_basepath=dic_temp_dir,
        output_prefix="test_2d_image_scan_nssd_affine_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate(
        dic_temp_dir / "test_2d_image_scan_nssd_affine_*.csv",
        u,
        atol=0.01,
    )


# ------------------------------------------------------------------------------
# Multiwindow RG
# ------------------------------------------------------------------------------

def test_2d_rg_znssd_affine(dic_temp_dir: Path, optimizer: str) -> None:
    dic.calculate_2d(
        reference=ref0,
        deformed=def0,
        roi_mask=roi_rigid.mask,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="ZNSSD",
        shape_function="AFFINE",
        method="MULTIWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_2d_rg_znssd_affine_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate(
        dic_temp_dir / "test_2d_rg_znssd_affine_*.csv",
        u,
        atol=0.01,
    )

# ------------------------------------------------------------------------------
# Multiwindow RG
# ------------------------------------------------------------------------------

def test_2d_rg_znssd_quad(dic_temp_dir: Path, optimizer: str) -> None:
    dic.calculate_2d(
        reference=ref0,
        deformed=def0,
        roi_mask=roi_rigid.mask,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="ZNSSD",
        shape_function="QUAD",
        method="MULTIWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_2d_rg_znssd_quad_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate(
        dic_temp_dir / "test_2d_rg_znssd_quad_*.csv",
        u,
        atol=0.01,
    )

# ------------------------------------------------------------------------------
# singlewindow RG
# ------------------------------------------------------------------------------

def test_2d_singlewindow_znssd_affine(
    dic_temp_dir: Path, optimizer: str
) -> None:
    dic.calculate_2d(
        reference=ref0,
        deformed=def0,
        roi_mask=roi_rigid.mask,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="ZNSSD",
        shape_function="AFFINE",
        method="MULTIWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_2d_rg_znssd_affine_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate(
        dic_temp_dir / "test_2d_rg_znssd_affine_*.csv",
        u,
        atol=0.01,
    )

# ------------------------------------------------------------------------------
# Large displacement FFT with mutlwindow
# ------------------------------------------------------------------------------

def test_2d_multiwindow_fft_large(dic_temp_dir: Path, optimizer: str) -> None:
    dic.calculate_2d(
        reference=ref0,
        deformed=def_large,
        roi_mask=roi_rigid.mask,
        seed=plate_seed,
        subset_size=32,
        subset_step=16,
        max_displacement=100,
        correlation_criteria="ZNSSD",
        shape_function="RIGID",
        method="MULTIWINDOW",
        output_basepath=dic_temp_dir,
        output_prefix="test_fft_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    outputs = [
        ("test_fft_rigid_cam0_frame25.csv", 25.0),
        ("test_fft_rigid_cam0_frame50.csv", 50.0),
    ]

    for filename, disp in outputs:
        output_file = dic_temp_dir / filename
        validate(output_file, [disp], atol=0.01)

# ------------------------------------------------------------------------------
# Large displacement FFT with mutlwindow
# ------------------------------------------------------------------------------

def test_2d_multiwindow_rg_fft_large(
    dic_temp_dir: Path, optimizer: str
) -> None:
    dic.calculate_2d(
        reference=ref0,
        deformed=def_large,
        roi_mask=roi_rigid.mask,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=100,
        correlation_criteria="ZNSSD",
        shape_function="RIGID",
        method="MULTIWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_fft_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    outputs = [
        ("test_fft_rigid_cam0_frame25.csv", 25.0),
        ("test_fft_rigid_cam0_frame50.csv", 50.0),
    ]

    for filename, disp in outputs:
        output_file = dic_temp_dir / filename
        validate(output_file, [disp], atol=0.01)

# ------------------------------------------------------------------------------
# Large displacement FFT with singlewindow
# ------------------------------------------------------------------------------

def test_2d_singlewindow_fft_large(
    dic_temp_dir: Path, optimizer: str
) -> None:
    dic.calculate_2d(
        reference=ref0,
        deformed=def_large,
        roi_mask=roi_rigid.mask,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=100,
        correlation_criteria="ZNSSD",
        shape_function="RIGID",
        method="SINGLEWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_fft_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    outputs = [
        ("test_fft_rigid_cam0_frame25.csv", 25.0),
        ("test_fft_rigid_cam0_frame50.csv", 50.0),
    ]

    for filename, disp in outputs:
        output_file = dic_temp_dir / filename
        validate(output_file, [disp], atol=0.01)


# ------------------------------------------------------------------------------
# Multiwindow RG
# ------------------------------------------------------------------------------

def test_2d_hydro_rg_znssd_affine(
    dic_temp_dir: Path, optimizer: str
) -> None:
    dic.calculate_2d(
        reference=ref0_hydro,
        deformed=def0_hydro,
        roi_mask=roi_hydro.mask,
        seed=plate_seed,
        subset_size=21,
        subset_step=10,
        max_displacement=2,
        correlation_criteria="ZNSSD",
        shape_function="AFFINE",
        method="MULTIWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_hydro_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate_hydro(
        dic_temp_dir / "test_hydro_*.csv",
        u,
        atol=0.005,
    )

# ------------------------------------------------------------------------------
# Multiwindow RG
# ------------------------------------------------------------------------------

def test_2d_hydro_rg_znssd_quad(
    dic_temp_dir: Path, optimizer: str
) -> None:
    dic.calculate_2d(
        reference=ref0_hydro,
        deformed=def0_hydro,
        roi_mask=roi_hydro.mask,
        seed=plate_seed,
        subset_size=21,
        subset_step=10,
        max_displacement=2,
        correlation_criteria="ZNSSD",
        shape_function="QUAD",
        method="MULTIWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_hydro_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate_hydro(
        dic_temp_dir / "test_hydro_*.csv",
        u,
        atol=0.008,  # more noise for quad
    )

# ------------------------------------------------------------------------------
# STEREO
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("reference_error_px", [0, 3])
def test_3d_rejects_final_epipolar_error(
    dic_temp_dir: Path, reference_error_px: int,
) -> None:
    image = np.random.default_rng(43).integers(0, 256, (128, 128), dtype=np.uint8)
    right_reference = np.roll(image, (reference_error_px, -5), axis=(0, 1))
    left_deformed = np.roll(image, 1, axis=1)
    right_deformed = np.roll(left_deformed, (3 - reference_error_px, -5), axis=(0, 1))
    camera = calib.CamIntrinsics(300., 300., 0., 64., 64., np.zeros(5))
    calibration = calib.Calib(camera, camera, np.array([-20., 0., 0.]), np.zeros(3))
    roi = dic.RegionOfInterest(image)
    roi.rect_boundary(left=24, right=24, bottom=24, top=24)

    result = dic.calculate_3d(
        reference=[image, right_reference],
        deformed=[left_deformed[None, ...], right_deformed[None, ...]],
        roi_mask=roi.mask,
        calibration=calibration,
        seed=[64, 64],
        subset_size=21,
        subset_step=10,
        max_displacement=8,
        epi_search_distance=12,
        epi_distance_threshold=2,
        image_filter_kernel=1,
        method="SINGLEWINDOW_RG",
        output_results=False,
        output_basepath=dic_temp_dir,
        num_threads=1,
        print_level=0,
    )

    stereo = result.stereo
    assert stereo is not None and stereo.epi_dist_px is not None
    rejected_frame = 0 if reference_error_px else 1
    rejected = stereo.epi_dist_px[rejected_frame] > 2
    assert np.any(rejected)
    np.testing.assert_allclose(stereo.epi_dist_px[rejected_frame, rejected], 3, atol=0.1)
    assert stereo.converged is not None and np.all(stereo.converged[rejected_frame, rejected])
    for field in (stereo.x_mm, stereo.y_mm, stereo.z_mm, stereo.u_mm, stereo.v_mm, stereo.w_mm):
        assert np.all(np.isnan(field[rejected_frame, rejected]))

    if reference_error_px:
        accepted_geometry = np.isfinite(stereo.epi_dist_px[1]) & (stereo.epi_dist_px[1] <= 2)
        without_reference = rejected & accepted_geometry
        assert np.any(without_reference)
        for field in (stereo.u_mm, stereo.v_mm, stereo.w_mm):
            assert np.all(np.isnan(field[1, without_reference]))
    else:
        assert np.any(np.isfinite(stereo.x_mm[0]))


def test_3d_rg_znssd_affine(dic_temp_dir: Path, optimizer: str) -> None:
    dic.calculate_3d(
        reference=[ref0, ref1],
        deformed=[def0, def1],
        roi_mask=roi_rigid.mask,
        calibration=calib_rigid,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="ZNSSD",
        shape_function="AFFINE",
        method="MULTIWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_3d_rg_znssd_affine_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate(
        dic_temp_dir / "test_3d_rg_znssd_affine_*.csv",
        u,
        atol=0.01,
        atol_stereo=0.001,
        stereo=True,
    )


def test_3d_rg_znssd_affine_incremental(
    dic_temp_dir: Path, optimizer: str
) -> None:
    dic.calculate_3d(
        reference=[ref0, ref1],
        deformed=[def0, def1],
        roi_mask=roi_rigid.mask,
        calibration=calib_rigid,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="ZNSSD",
        shape_function="AFFINE",
        incremental_update="IMAGE",
        incremental_update_value=1,
        method="MULTIWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_3d_rg_znssd_incremental_affine_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate(
        dic_temp_dir / "test_3d_rg_znssd_incremental_affine*.csv",
        gt=u,
        stereo=True,
        atol=0.01,
        atol_stereo=0.001,
    )


def test_3d_rg_znssd_quad(dic_temp_dir: Path, optimizer: str) -> None:
    dic.calculate_3d(
        reference=[ref0, ref1],
        deformed=[def0, def1],
        roi_mask=roi_rigid.mask,
        calibration=calib_rigid,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="ZNSSD",
        shape_function="QUAD",
        method="MULTIWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_3d_rg_znssd_quad_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate(
        dic_temp_dir / "test_3d_rg_znssd_quad_*.csv",
        gt=u,
        stereo=True,
        atol=0.01,
        atol_stereo=0.005,
    )


def test_f32_support(dic_temp_dir: Path, optimizer: str) -> None:
    np.random.seed(100)
    ref_arr = np.random.uniform(0, 200, size=(400, 400)).astype(np.float32)
    def_arr = np.roll(ref_arr, 1, axis=1)
    def_arr = np.roll(def_arr, -1, axis=0)

    roi = dic.RegionOfInterest(ref_arr)
    roi.rect_boundary(10, 10, 10, 10)

    dic.calculate_2d(
        reference=ref_arr,
        deformed=def_arr,
        roi_mask=roi.mask,
        seed=synthetic_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=10,
        output_basepath=dic_temp_dir,
        output_prefix="test_f32_support_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate(
        dic_temp_dir / "test_f32_support*.csv",
        gt=[1.0],
        stereo=False,
        atol=0.001,
        atol_stereo=0.00001,
    )


@pytest.mark.parametrize("interpolation_routine", ["BSPLINE", "HERMITE"])
def test_f64_support_with_filter(
    dic_temp_dir: Path,
    interpolation_routine: str,
    optimizer: str,
) -> None:
    np.random.seed(100)
    ref_arr = np.random.uniform(0, 200, size=(400, 400)).astype(np.float64)
    def_arr = np.roll(ref_arr, 1, axis=1)
    def_arr = np.roll(def_arr, -1, axis=0)

    roi = dic.RegionOfInterest(ref_arr)
    roi.rect_boundary(10, 10, 10, 10)

    dic.calculate_2d(
        reference=ref_arr,
        deformed=def_arr,
        roi_mask=roi.mask,
        seed=synthetic_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=10,
        interpolation_routine=interpolation_routine,
        method="RASTER",
        output_basepath=dic_temp_dir,
        output_prefix=f"test_f64_{interpolation_routine.lower()}_filter_",
        image_filter_kernel=5,
        optimizer=optimizer,
    )

    validate(
        dic_temp_dir / f"test_f64_{interpolation_routine.lower()}_filter_*.csv",
        gt=[1.0],
        stereo=False,
        atol=0.01,
        atol_stereo=0.00001,
    )


@pytest.mark.parametrize("fft_precision", ["F32", "F64"])
def test_f64_support_with_fft(
    dic_temp_dir: Path,
    fft_precision: str,
    optimizer: str,
) -> None:
    np.random.seed(100)
    ref_arr = np.random.uniform(0, 200, size=(400, 400)).astype(np.float64)
    def_arr = np.roll(ref_arr, 1, axis=1)
    def_arr = np.roll(def_arr, -1, axis=0)

    roi = dic.RegionOfInterest(ref_arr)
    roi.rect_boundary(10, 10, 10, 10)

    dic.calculate_2d(
        reference=ref_arr,
        deformed=def_arr,
        roi_mask=roi.mask,
        seed=synthetic_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=10,
        method="MULTIWINDOW_RG",
        fft_precision=fft_precision,
        output_basepath=dic_temp_dir,
        output_prefix=f"test_f64_fft_{fft_precision.lower()}_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate(
        dic_temp_dir / f"test_f64_fft_{fft_precision.lower()}_*.csv",
        gt=[1.0],
        stereo=False,
        atol=0.01,
        atol_stereo=0.00001,
    )


def test_f64_stereo_support(dic_temp_dir: Path, optimizer: str) -> None:
    reference = [
        np.asarray(Image.open(path), dtype=np.float64)
        for path in (ref0, ref1)
    ]
    deformed = [
        np.stack([np.asarray(Image.open(path), dtype=np.float64) for path in paths])
        for paths in (def0, def1)
    ]

    dic.calculate_3d(
        reference=reference,
        deformed=deformed,
        roi_mask=roi_rigid.mask,
        calibration=calib_rigid,
        seed=plate_seed,
        subset_size=31,
        subset_step=15,
        max_displacement=60,
        correlation_criteria="ZNSSD",
        shape_function="AFFINE",
        method="MULTIWINDOW_RG",
        output_basepath=dic_temp_dir,
        output_prefix="test_f64_stereo_",
        image_filter_kernel=1,
        optimizer=optimizer,
    )

    validate(
        dic_temp_dir / "test_f64_stereo_*.csv",
        u,
        atol=0.01,
        atol_stereo=0.001,
        stereo=True,
    )

