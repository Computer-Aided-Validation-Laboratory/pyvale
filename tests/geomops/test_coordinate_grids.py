# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 The Computer Aided Validation Team
# ==============================================================================

"""Analytic checks for reference-frame transforms and sensor grids."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pyvale.geomops as geom


@pytest.mark.parametrize("construction", ["rotation", "axis_angle", "axes", "points"])
def test_coordinate_frame_against_quarter_turn(construction: str) -> None:
    origin = (10.0, 20.0, 30.0)
    match construction:
        case "rotation":
            frame = geom.CoordSys(
                origin=origin,
                rotation_to_ref=Rotation.from_quat([0, 0, 1, 1]),
            )
        case "axis_angle":
            frame = geom.CoordSys.from_axis_angle(
                origin=origin, axis=(0, 0, 2), angle=90, degrees=True
            )
        case "axes":
            frame = geom.CoordSys.from_axes(
                origin=origin, z_axis=(0, 0, 2), x_reference=(0, 3, 4)
            )
        case "points":
            frame = geom.CoordSys.from_axis_points(
                origin=origin,
                point_on_z_axis=(10, 20, 32),
                x_reference_point=(10, 23, 34),
            )
        case _:
            raise AssertionError(construction)

    local = np.array([[0, 0, 0], [2, 3, 4], [-1, 2, 0]])
    reference = np.array([[10, 20, 30], [7, 22, 34], [8, 19, 30]])
    np.testing.assert_allclose(frame.to_ref_points(local), reference, atol=1e-14)
    np.testing.assert_allclose(frame.to_local_points(reference), local, atol=1e-14)
    np.testing.assert_allclose(frame.to_ref_points(local[1]), reference[1], atol=1e-14)


def test_coordinate_frame_rejects_undefined_axes() -> None:
    with pytest.raises(ValueError, match="nonzero"):
        geom.CoordSys.from_axis_angle(origin=(0, 0, 0), axis=(0, 0, 0), angle=1)
    with pytest.raises(ValueError, match="parallel"):
        geom.CoordSys.from_axes(
            origin=(0, 0, 0), z_axis=(0, 0, 1), x_reference=(0, 0, -1)
        )
    with pytest.raises(ValueError, match="single rotation"):
        geom.CoordSys(origin=(0, 0, 0), rotation_to_ref=Rotation.identity(2))
    with pytest.raises(ValueError, match="finite coordinates"):
        geom.CoordSys(origin=(0, 0, np.nan), rotation_to_ref=Rotation.identity())


def test_rotated_cartesian_grid_preserves_interior_samples_and_order() -> None:
    frame = geom.CoordSys.from_axis_angle(
        origin=(10, 20, 30), axis=(0, 0, 1), angle=90, degrees=True
    )
    num_sensors = (2, 2, 1)
    bounds = ((0, 3), (-3, 3), (2, 2))
    local = [[1, -1, 2], [2, -1, 2], [1, 1, 2], [2, 1, 2]]
    expected = [[11, 21, 32], [11, 22, 32], [9, 21, 32], [9, 22, 32]]
    np.testing.assert_array_equal(geom.gen_pos_grid_inside(num_sensors, *bounds), local)
    np.testing.assert_allclose(
        geom.gen_cartesian_pos_grid_inside(num_sensors, *bounds, coord_sys=frame),
        expected,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        geom.gen_cartesian_pos_grid(x=[1, 2], y=[-1, 1], z=[2], coord_sys=frame),
        expected,
        atol=1e-14,
    )


def test_cylinder_grid_radial_and_axial_spacing_on_custom_axis() -> None:
    frame = geom.CoordSys.from_axes(
        origin=(1, 2, 3), z_axis=(1, 0, 0), x_reference=(1, 1, 0)
    )
    actual = geom.gen_cylinder_pos_grid(
        radii=[2, 4], axial=[0, 5], azimuth=[0, 90], degrees=True, coord_sys=frame
    )
    expected = [
        [1, 4, 3], [1, 2, 5], [6, 4, 3], [6, 2, 5],
        [1, 6, 3], [1, 2, 7], [6, 6, 3], [6, 2, 7],
    ]
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    np.testing.assert_allclose(
        geom.gen_cylinder_pos_grid_inside(
            (2, 2, 2), (0, 6), (-5, 10), (-np.pi / 2, np.pi), coord_sys=frame
        ),
        expected,
        atol=1e-14,
    )


def test_sphere_grid_angles_and_poles() -> None:
    expected = [
        [0, 0, -2], [0, 0, -2], [2, 0, 0],
        [0, 2, 0], [0, 0, 2], [0, 0, 2],
    ]
    points = geom.gen_sphere_pos_grid(
        radii=[2], elevation=[-90, 0, 90], azimuth=[0, 90], degrees=True
    )
    np.testing.assert_allclose(points, expected, atol=1e-14)
    np.testing.assert_array_equal(points[[0, 1, 4, 5], :2], 0.0)

    frame = geom.CoordSys.from_axes(
        origin=(1, 2, 3), z_axis=(1, 0, 0), x_reference=(0, 1, 0)
    )
    inside = geom.gen_sphere_pos_grid_inside(
        (1, 2, 2), (2, 2), (-90, 90), (-90, 180), degrees=True, coord_sys=frame
    )
    np.testing.assert_allclose(
        inside,
        [[0, 2 + np.sqrt(3), 3], [0, 2, 3 + np.sqrt(3)],
         [2, 2 + np.sqrt(3), 3], [2, 2, 3 + np.sqrt(3)]],
        atol=1e-14,
    )


def test_curved_grid_rejects_invalid_samples_and_bounds() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        geom.gen_cylinder_pos_grid(radii=[-1], axial=[0], azimuth=[0])
    with pytest.raises(ValueError, match="finite"):
        geom.gen_cylinder_pos_grid(radii=[1], axial=[np.nan], azimuth=[0])
    with pytest.raises(ValueError, match="positive integers"):
        geom.gen_cylinder_pos_grid_inside((1, 0, 1), (1, 1), (0, 1), (0, 1))
    with pytest.raises(ValueError, match="finite and ordered"):
        geom.gen_cylinder_pos_grid_inside((1, 1, 1), (1, 1), (1, 0), (0, 1))
    with pytest.raises(ValueError, match="Elevation"):
        geom.gen_sphere_pos_grid(radii=[1], elevation=[np.pi], azimuth=[0])
    with pytest.raises(ValueError, match="Elevation"):
        geom.gen_sphere_pos_grid_inside(
            (1, 1, 1), (1, 1), (-91, 91), (0, 1), degrees=True
        )


def test_grid_source_recipe_replays_rotated_grids_exactly(tmp_path: Path) -> None:
    frame = geom.CoordSys(
        origin=(10, -20, 30),
        rotation_to_ref=Rotation.from_quat([0.123, 0.234, 0.456, 0.678]),
    )
    sources = {
        "plane": geom.CoordGrid(
            counts=(1, 1, 1), x=(0, 0), y=(0, 0), z=(0, 0), coord_sys=frame
        ),
        "cylinder": geom.CylinderGrid(
            radii=[2.0],
            axial=[0.0, 1.0],
            azimuth=np.array([0, 90]),
            degrees=True,
            coord_sys=frame,
        ),
        "sphere": geom.SphereGrid(
            radii=[5.0], elevation=[0.0, np.pi / 6], azimuth=[0.0], coord_sys=frame
        ),
    }
    selection = geom.CoordSelect(
        sources=sources,
        operations=tuple(geom.SelectCoords(source=name) for name in sources),
    )
    expected = frame.to_ref_points(
        [[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 0, 1], [0, 2, 1],
         [5, 0, 0], [5 * np.sqrt(3) / 2, 0, 2.5]]
    )
    coords = selection.gen_coord_array()
    np.testing.assert_allclose(coords, expected, rtol=0, atol=1e-14)
    path = tmp_path / "grid.json"
    geom.save_selection_recipe(path, selection, length_unit="mm")
    loaded = geom.load_selection_recipe(path)
    np.testing.assert_array_equal(loaded.coords, coords)
    replayed, _ = loaded.replay()
    np.testing.assert_array_equal(replayed, coords)
