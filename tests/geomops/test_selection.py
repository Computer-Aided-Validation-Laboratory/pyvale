# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Independent geometric references for ordered mesh and coordinate selection."""

import json
from pathlib import Path

import numpy as np
import pytest

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.dataio import EMeshType, SimData
from pyvale.sensoropt.optimiser import OptDiscrete


def test_point_cloud_and_mixed_recipe_replay(tmp_path: Path) -> None:
    points = np.array(
        [[2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
    )
    cloud = SimData(coords=points)
    nodes = geom.MeshSelect(
        source=cloud,
        operations=(
            geom.SelectNodeIndices(indices=(0, 1)),
            geom.SelectNodeBounds(x=(1, 1), operation=geom.ESelectOp.EXCLUDE),
            geom.SelectNodeIndices(indices=(2, 3)),
        ),
    )
    recipe = geom.CoordSelect(
        sources={
            "cloud": geom.MeshSource(nodes),
            "grid": geom.CoordGrid(counts=(2, 1, 1), x=(0, 3), y=(0, 0), z=(0, 0)),
            "extra": np.array([[4.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        },
        operations=(
            geom.SelectCoords(source="cloud"),
            geom.SelectCoords(source="grid"),
            geom.SelectCoords(source="extra"),
            geom.SelectCoordBounds(x=(3, 3), operation=geom.ESelectOp.EXCLUDE),
            geom.SelectCoordBounds(x=(1, 4)),
        ),
    )
    coords = recipe.gen_coord_array()
    np.testing.assert_array_equal(coords, [[2, 0, 0], [1, 0, 0], [4, 0, 0]])
    assert coords.flags.owndata
    assert cloud.coords is points
    path = tmp_path / "mixed.json"
    geom.save_selection_recipe(path, recipe, length_unit="mm")
    loaded = geom.load_selection_recipe(path)
    np.testing.assert_array_equal(loaded.coords, loaded.replay()[0])
    np.testing.assert_array_equal(loaded.coords, coords)

    document = json.loads(path.read_text())
    document["version"] = 2
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="version"):
        geom.load_selection_recipe(path)

    elements_only = geom.MeshSelect(
        source=cloud, operations=(geom.SelectElemIndices(),)
    )
    with pytest.raises(ValueError, match="connectivity"):
        elements_only.get_masks()


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (geom.EElemBounds.CENTRE, True),
        (geom.EElemBounds.ANY_NODE, True),
        (geom.EElemBounds.ALL_NODES, False),
    ],
)
def test_distorted_quad_centre_bounds_and_independent_masks(
    mode: geom.EElemBounds,
    expected: bool,
) -> None:
    vertices = np.array(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [3.0, 2.0, 0.0], [1.0, 2.0, 0.0]]
    )
    source = SimData(coords=vertices, connect={"quad": np.array([[0, 1, 2, 3]])})
    selection = geom.MeshSelect(
        source=source,
        operations=(
            geom.SelectNodeIndices(indices=(0,)),
            geom.SelectElemBounds(x=(0, 2), mode=mode),
        ),
    )
    nodes, cells = selection.get_masks()
    np.testing.assert_array_equal(nodes, [True, False, False, False])
    np.testing.assert_array_equal(cells["quad"], [expected])
    if expected:
        coords = selection.gen_coord_array(
            elem_nodes=True, elem_centres=True, subdivisions=2
        )
        np.testing.assert_allclose(coords[:5], [*vertices, [2, 1, 0]])
        assert len(coords) == 9


def test_tet_reference_samples_and_outward_skin() -> None:
    source = SimData(
        coords=np.vstack((np.zeros(3), np.eye(3))),
        connect={"tet": np.array([[0, 1, 2, 3]])},
        mesh_type=EMeshType.VOL,
    )
    selection = geom.MeshSelect(source=source, operations=(geom.SelectElemIndices(),))
    samples = selection.gen_coord_array(elem_centres=True, subdivisions=2)
    assert samples.shape == (11, 3)
    np.testing.assert_allclose(samples[0], [0.25, 0.25, 0.25])
    assert np.max(np.sum(samples, axis=1)) == 1.0
    surface = geom.extract_surf_mesh(source)
    selection = geom.MeshSelect(source=surface, operations=(geom.SelectElemIndices(),))
    coords, rotations = selection.gen_coord_frames(elem_centres=True)
    normals = np.stack([rotation.apply([0.0, 0.0, 1.0]) for rotation in rotations])
    assert len(coords) == 4
    assert np.all(np.sum(normals * (coords - 0.25), axis=1) > 0)


def test_curved_quad_pointwise_normals_and_export(tmp_path: Path) -> None:
    # Standard VTK QUAD9 nodes on z = x² with x, y in [0, 1].
    xy = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.5, 0.0],
            [1.0, 0.5],
            [0.5, 1.0],
            [0.0, 0.5],
            [0.5, 0.5],
        ]
    )
    vertices = np.column_stack((xy, xy[:, 0] ** 2))
    source = SimData(
        coords=vertices, connect={"quad": np.arange(9)[None]}, mesh_type=EMeshType.SURF
    )
    selection = geom.MeshSelect(
        source=source,
        operations=(geom.SelectElemNormal(direction=(-1.0, 0.0, 1.0), angle_tol=1),),
    )
    coords, rotations = selection.gen_coord_frames(elem_centres=True, subdivisions=2)
    assert coords.shape == (9, 3)
    np.testing.assert_allclose(coords[:, 2], coords[:, 0] ** 2)
    matrices = np.stack([rotation.as_matrix() for rotation in rotations])
    expected = np.column_stack(
        (-2 * coords[:, 0], np.zeros(len(coords)), np.ones(len(coords)))
    )
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(matrices[:, :, 2], expected, atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(matrices), np.ones(len(coords)))
    _, node_rotations = geom.MeshSelect(
        source=source, operations=(geom.SelectNodeIndices(),)
    ).gen_coord_frames()
    np.testing.assert_allclose(
        node_rotations[1].apply([0.0, 0.0, 1.0]),
        [-2 / np.sqrt(5), 0, 1 / np.sqrt(5)],
        atol=1e-14,
    )
    path = tmp_path / "curve.json"
    geom.save_selection_recipe(
        path,
        selection,
        length_unit="m",
        include_rotations=True,
        generation=geom.CoordGenOpts(elem_centres=True, subdivisions=2),
    )
    loaded = geom.load_selection_recipe(path)
    regenerated, replayed = loaded.replay()
    assert replayed is not None and loaded.rotations is not None
    np.testing.assert_array_equal(regenerated, loaded.coords)
    for first, second in zip(replayed, loaded.rotations, strict=True):
        np.testing.assert_allclose(first.as_matrix(), second.as_matrix(), atol=1e-14)
    points_file = tmp_path / "curve.candidate_coords.npy"
    points_file.write_bytes(points_file.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        geom.load_selection_recipe(path)


def test_plot_mesh_uses_separate_cell_masks() -> None:
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    )
    mesh = SimData(coords=points, connect={"tri": np.array([[0, 1, 2], [1, 3, 2]])})
    selection = geom.MeshSelect(
        source=mesh,
        operations=(
            geom.SelectNodeIndices(indices=(0,)),
            geom.SelectElemIndices(indices=(0,)),
        ),
    )
    masks_before = selection.get_masks()
    plotter = geom.plot_mesh_selection(
        selection, coords=selection.gen_coord_array(elem_centres=True), off_screen=True
    )
    try:
        assert len(plotter.renderer.actors) == 5
        np.testing.assert_array_equal(selection.get_masks()[0], masks_before[0])
        np.testing.assert_array_equal(
            selection.get_masks()[1]["tri"], masks_before[1]["tri"]
        )
    finally:
        plotter.close()


def evaluate_vector(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    return np.broadcast_to(
        np.array([0.0, 5.0, 0.0])[None, :, None], (len(points), 3, len(times))
    )


@pytest.mark.parametrize(
    "optimiser",
    [
        opt.OptFixedLayout(),
        opt.OptExhaustive(num_sensors=1),
        opt.OptGreedyForward(num_sensors=1),
        opt.OptGreedyBackward(num_sensors=1),
        opt.OptExchange(max_iterations=10),
    ],
)
def test_site_frame_composes_local_angle(
    optimiser: OptDiscrete,
) -> None:
    from scipy.spatial.transform import Rotation

    sites = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_vector, default_times=np.array([0.0]), num_components=3
    )
    field = sens.FieldVector(sampler, ("x", "y", "z"), geom.EDim.THREED)
    array = sens.SensorsPoint(
        sens.SensorData(positions=sites[:1]), field, channels=("x",)
    )
    frame = Rotation.from_euler("y", 90, degrees=True)
    design = opt.DesignSpace(
        positions={"v": sites},
        site_frames={
            "v": (frame,)
            if isinstance(optimiser, opt.OptFixedLayout)
            else (frame, Rotation.from_euler("x", 90.0, degrees=True))
        },
        angles={
            "v": opt.gen_sensor_angles(
                axis="z", angle_range=(0.0, 90.0), step=90.0, degrees=True
            )
        },
    )
    result = opt.SensorOptEngine(
        progress=False,
        sensor_arrays={"v": array},
        design_space=design,
        optimiser=optimiser,
        objectives=(
            opt.ObjSignal(
                sensor_keys=("v",),
                reductions=opt.ESignalReduce.RMS,
            ),
        ),
        seed=30,
    ).optimise()
    assert result.success
    np.testing.assert_allclose(result.objective_values, [-5.0])
    rotations = result.sensor_data["v"].angles
    assert rotations is not None
    np.testing.assert_allclose(
        rotations[0].apply([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-14
    )


def test_area_weighted_normals_use_unselected_incident_faces() -> None:
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    source = SimData(
        coords=points,
        connect={"tri": np.array([[0, 1, 2], [0, 3, 1]])},
        mesh_type=EMeshType.SURF,
    )
    selection = geom.MeshSelect(
        source=source,
        operations=(
            geom.SelectNodeIndices(indices=(0,)),
            geom.SelectElemIndices(indices=(0,)),
        ),
    )
    _, rotations = selection.gen_coord_frames(reference_direction=(0.0, 1.0, 2.0))
    frame = rotations[0].as_matrix()
    np.testing.assert_allclose(
        frame[:, 2], np.array([0.0, 1.0, 2.0]) / np.sqrt(5), atol=1e-14
    )
    np.testing.assert_allclose(frame[:, 0], [1.0, 0.0, 0.0], atol=1e-14)

    # The node's area-weighted frame differs from either face's pointwise frame.
    with pytest.raises(ValueError, match="incompatible surface normals"):
        selection.gen_coord_frames(subdivisions=1)


def test_degenerate_surface_mapping_is_rejected() -> None:
    mesh = SimData(
        coords=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        connect={"tri": np.array([[0, 1, 2]])},
        mesh_type=EMeshType.SURF,
    )
    selection = geom.MeshSelect(source=mesh, operations=(geom.SelectElemIndices(),))
    with pytest.raises(ValueError, match="Degenerate"):
        selection.gen_coord_frames(elem_centres=True)


def test_recipe_reports_missing_geometry_sidecar(tmp_path: Path) -> None:
    source = SimData(coords=np.array([[1.0, 2.0, 3.0]]))
    selection = geom.MeshSelect(source=source, operations=(geom.SelectNodeIndices(),))
    path = tmp_path / "nodes.json"
    geom.save_selection_recipe(path, selection, length_unit="m")
    (tmp_path / "nodes.source1.npz").unlink()
    with pytest.raises(FileNotFoundError, match="source file does not exist"):
        geom.load_selection_recipe(path)


def test_recipe_reports_changed_geometry_sidecar(tmp_path: Path) -> None:
    source = SimData(coords=np.array([[1.0, 2.0, 3.0]]))
    selection = geom.MeshSelect(source=source, operations=(geom.SelectNodeIndices(),))
    path = tmp_path / "nodes.json"
    geom.save_selection_recipe(path, selection, length_unit="m")
    geometry_path = tmp_path / "nodes.source1.npz"
    with np.load(geometry_path, allow_pickle=False) as geometry:
        arrays = dict(geometry)
    arrays["coords"] = np.array([[1.0, 2.0, 4.0]])
    np.savez(geometry_path, **arrays)
    with pytest.raises(ValueError, match="fingerprint"):
        geom.load_selection_recipe(path)


def test_coordinate_bounds_can_restore_excluded_source_points() -> None:
    recipe = geom.CoordSelect(
        sources={"xyz": np.array([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0]])},
        operations=(
            geom.SelectCoords(source="xyz"),
            geom.SelectCoordBounds(x=(2.0, 2.0), operation=geom.ESelectOp.EXCLUDE),
            geom.SelectCoordBounds(x=(2.0, 2.0), operation=geom.ESelectOp.ADD),
        ),
    )
    np.testing.assert_array_equal(recipe.gen_coord_array(), [[1, 0, 0], [2, 0, 0]])


def test_intersection_keeps_existing_order_and_allows_later_additions() -> None:
    points = np.array([[2.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]])
    recipe = geom.CoordSelect(
        sources={"original": points, "reversed": points[::-1]},
        operations=(
            geom.SelectCoords(source="original"),
            geom.SelectCoordBounds(x=(1, 2), operation=geom.ESelectOp.INTERSECT),
            geom.SelectCoords(source="reversed"),
        ),
    )
    np.testing.assert_array_equal(recipe.gen_coord_array(), points[[0, 2, 1]])

    selection = geom.MeshSelect(
        source=SimData(coords=points),
        operations=(
            geom.SelectNodeIndices(),
            geom.SelectNodeBounds(x=(1, 2), operation=geom.ESelectOp.INTERSECT),
        ),
    )
    np.testing.assert_array_equal(selection.gen_coord_array(), points[[0, 2]])


def test_coincident_surface_samples_reject_incompatible_normals() -> None:
    mesh = SimData(
        coords=np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        connect={"tri": np.array([[0, 1, 2], [0, 2, 1]])},
        mesh_type=EMeshType.SURF,
    )
    selection = geom.MeshSelect(source=mesh, operations=(geom.SelectElemIndices(),))
    assert selection.gen_coord_array(elem_centres=True).shape == (1, 3)
    with pytest.raises(ValueError, match="incompatible surface normals"):
        selection.gen_coord_frames(elem_centres=True)


def test_volume_sites_feed_discrete_sensor_optimisation() -> None:
    mesh = SimData(
        coords=np.vstack((np.zeros(3), np.eye(3))),
        connect={"tet": np.array([[0, 1, 2, 3]])},
        mesh_type=EMeshType.VOL,
    )
    selection = geom.MeshSelect(source=mesh, operations=(geom.SelectElemIndices(),))
    sites = selection.gen_coord_array(elem_centres=True, subdivisions=2)
    assert mesh.coords is not None
    sim_data = SimData(
        coords=mesh.coords,
        connect=mesh.connect,
        time=np.array([0.0, 1.0]),
        node_vars={"score": np.broadcast_to(mesh.coords[:, :1], (4, 2))},
        mesh_type=EMeshType.VOL,
    )
    field = sens.FieldScalar(sim_data, "score", geom.EDim.THREED)
    array = sens.SensorsPoint(sens.SensorData(positions=sites[:1]), field)
    result = opt.SensorOptEngine(
        progress=False,
        sensor_arrays={"score": array},
        design_space=opt.DesignSpace(
            positions={"score": sites},
        ),
        objectives=(
            opt.ObjSignal(
                sensor_keys=("score",),
                reductions=opt.ESignalReduce.RMS,
            ),
        ),
        optimiser=opt.OptExhaustive(num_sensors=1),
    ).optimise()
    assert result.success
    np.testing.assert_array_equal(result.sensor_data["score"].positions, [[1, 0, 0]])


def test_3d_field_components_on_embedded_surface_use_surface_elements() -> None:
    corners = np.array(
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]
    )
    source = SimData(
        coords=corners,
        connect={"quad": np.array([[0, 1, 2, 3]])},
        mesh_type=EMeshType.SURF,
        time=np.array([0.0]),
        node_vars={"x": corners[:, :1], "y": corners[:, 1:2], "z": corners[:, 2:3]},
    )
    selection = geom.MeshSelect(source=source, operations=(geom.SelectElemIndices(),))
    points, frames = selection.gen_coord_frames(elem_centres=True)
    field = sens.FieldVector(source, ("x", "y", "z"), geom.EDim.THREED)
    np.testing.assert_allclose(field.sample_field(points), [[[0.0], [0.5], [0.5]]])
    np.testing.assert_allclose(
        frames[0].apply([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0], atol=1e-14
    )
