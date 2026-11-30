# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import runpy
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.sensoropt.optimiser import OptDiscrete


def evaluate_vector(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    # At x=0 the vector points along x, at x=1 it points along y.
    x = points[:, 0, None]
    return np.stack(((1.0 - x) * times, 2.0 * x * times), axis=1)


def test_angle_generator_includes_only_requested_grid_points() -> None:
    angles = opt.gen_sensor_angles(
        axis="z",
        angle_range=(0.0, 360.0),
        step=90.0,
        degrees=True,
        include_endpoint=False,
    )
    rotated_axes = [angle.apply([1, 0, 0]) for angle in angles]
    np.testing.assert_allclose(
        rotated_axes, [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], atol=1e-12
    )
    fractional = opt.gen_sensor_angles(axis="z", angle_range=(0.0, 0.3), step=0.1)
    assert len(fractional) == 4
    np.testing.assert_allclose(fractional[-1].magnitude(), 0.3)
    with pytest.raises(ValueError, match="positive step"):
        opt.gen_sensor_angles(axis="z", angle_range=(0.0, 0.3), step=0.0)


@pytest.mark.parametrize(
    "optimiser",
    [
        opt.OptFixedLayout(),
        opt.OptExhaustive(num_sensors=2),
        opt.OptGreedyForward(num_sensors=2),
        opt.OptGreedyForward(
            num_sensors=2, start=opt.OptStartLayout(sites={"g": (0, 1)})
        ),
        opt.OptGreedyForward(
            num_sensors=2, start=opt.OptStartExhaustive(counts={"g": 2})
        ),
        opt.OptGreedyForward(
            num_sensors=2, start=opt.OptStartRandom(counts={"g": 2}, num_layouts=4)
        ),
        opt.OptGreedyBackward(num_sensors=2),
        opt.OptExchange(max_iterations=5),
    ],
)
def test_each_sensor_can_select_an_angle_at_a_distinct_site(
    optimiser: OptDiscrete,
) -> None:
    times = np.array([1.0, 2.0])
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_vector, default_times=times, num_components=2
    )
    field = sens.FieldVector(sampler, ("x", "y"), geom.EDim.TWOD)
    sites = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    array = sens.SensorsPoint(sens.SensorData(positions=sites), field, channels=("x",))
    candidates = tuple(Rotation.from_euler("z", [[0.0], [90.0]], degrees=True))
    engine = opt.SensorOptEngine(
        progress=False,
        sensor_arrays={"g": array},
        design_space=opt.DesignSpace(
            positions={"g": sites},
            sample_times={"g": (times[:1], times[1:])},
            angles={"g": candidates},
        ),
        objectives=(
            opt.ObjSignal(
                sensor_keys=("g",),
                reductions=opt.ESignalReduce.RMS,
            ),
        ),
        optimiser=optimiser,
        seed=23,
        history_stride=10,
    )

    result = engine.optimise()
    assert result.success
    selected = result.sensor_data["g"]
    np.testing.assert_array_equal(selected.positions, sites)
    np.testing.assert_array_equal(selected.sample_times, [2.0])
    assert selected.angles is not None
    np.testing.assert_allclose(
        [rotation.magnitude() for rotation in selected.angles], [0.0, np.pi / 2]
    )
    np.testing.assert_allclose(result.objective_values, [-np.sqrt(10.0)])
    assert array.get_sensor_data().angles is None
    if isinstance(optimiser, (opt.OptFixedLayout, opt.OptExhaustive)):
        assert result.num_iterations == 8
        assert result.history is not None
        assert all(not run.moves for run in result.history.runs)
    if isinstance(optimiser, opt.OptExchange):
        assert result.history is not None
        run = result.history.runs[1]
        assert [(move.kind, move.site_index) for move in run.moves] == [
            (opt.EOptMoveKind.START, 0),
            (opt.EOptMoveKind.START, 1),
            (opt.EOptMoveKind.ROTATED, 1),
        ]
    if isinstance(optimiser, opt.OptGreedyForward) and optimiser.start is not None:
        assert result.num_start_layouts == 8

    engine.optimiser = opt.OptFixedLayout()
    engine.design_space = opt.DesignSpace(angles={"g": candidates[1]})
    shared = engine.optimise()
    assert shared.num_iterations == 1
    rotations = shared.sensor_data["g"].angles
    assert rotations is not None and len(rotations) == 1
    np.testing.assert_allclose(shared.objective_values, [-np.sqrt(5.0)])


@pytest.mark.data
def test_strain_gauge_angle_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    example = runpy.run_path(
        str(
            Path(__file__).with_name("reference_cases") / "ex12_strain_gauge_angles.py"
        ),
        init_globals={"SENSOROPT_PROGRESS": False},
    )
    assert "[SensorOpt]" not in capsys.readouterr().out
    results = example["results"]
    assert all(result.success for result in results.values())
    offsets = np.array(list(product((-1, 1), (-1, 1), (0,))))
    offsets = offsets * example["gauge_dims"] / (2 * np.sqrt(3))
    field = example["strain_field"]

    def mean_square(position: np.ndarray, rotation: Rotation) -> float:
        gauss_points = position + rotation.apply(offsets)
        strain_xx, strain_yy, strain_xy = field.sample_field(gauss_points).transpose(
            1, 0, 2
        )
        axis_x, axis_y, _ = rotation.apply([1, 0, 0])
        local_strain = (
            axis_x**2 * strain_xx
            + axis_y**2 * strain_yy
            + 2 * axis_x * axis_y * strain_xy
        )
        return float(np.mean(np.mean(local_strain, axis=0) ** 2))

    angles = example["candidate_angles"]
    gauge_positions = example["gauge_positions"]
    shared_powers = [mean_square(site, Rotation.identity()) for site in gauge_positions]
    independent_powers = [
        max(mean_square(site, angle) for angle in angles) for site in gauge_positions
    ]
    joint_powers = sorted(
        max(mean_square(site, angle) for angle in angles)
        for site in example["candidate_sites"]
    )[-len(gauge_positions) :]
    for name, powers in zip(
        ("shared", "independent", "joint"),
        (shared_powers, independent_powers, joint_powers),
        strict=True,
    ):
        np.testing.assert_allclose(
            results[name].objective_values, [-np.sqrt(np.mean(powers))], atol=1e-14
        )
    shared = results["shared"].sensor_data["strain"]
    independent = results["independent"].sensor_data["strain"]
    joint = results["joint"].sensor_data["strain"]
    np.testing.assert_array_equal(independent.positions, shared.positions)
    assert independent.angles is not None
    azimuths = [
        rotation.as_euler("xyz", degrees=True)[2] for rotation in independent.angles
    ]
    np.testing.assert_allclose(azimuths, [-60.0, 60.0])
    assert not np.array_equal(joint.positions, independent.positions)
    for key, result in results.items():
        layout = result.sensor_data["strain"]
        assert layout.spatial_averager is sens.EIntSpatialType.QUAD4PT
        np.testing.assert_array_equal(layout.spatial_dims, [4.0, 2.0, 0.0])
        assert (example["output_path"] / f"{key}.png").stat().st_size > 0


@pytest.mark.parametrize(
    ("angles", "message"),
    [
        ((), "Invalid angle domain"),
        (Rotation.identity(2), "single Rotation"),
        (Rotation.from_euler("x", 0.25), "Out of plane rotation"),
    ],
)
def test_invalid_angle_domains_fail_before_search(
    angles: Rotation | tuple[Rotation, ...], message: str
) -> None:
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_vector, default_times=np.array([1.0]), num_components=2
    )
    field = sens.FieldVector(sampler, ("x", "y"), geom.EDim.TWOD)
    array = sens.SensorsPoint(sens.SensorData(positions=np.zeros((1, 3))), field)
    engine = opt.SensorOptEngine(
        progress=False,
        sensor_arrays={"g": array},
        design_space=opt.DesignSpace(angles={"g": angles}),
        objectives=(
            opt.ObjSignal(
                sensor_keys=("g",),
                reductions=opt.ESignalReduce.RMS,
            ),
        ),
        optimiser=opt.OptFixedLayout(),
    )

    with pytest.raises(ValueError, match=message):
        engine.optimise()
