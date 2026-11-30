import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.verif import pointsensscalar


def test_save_and_replay_optimal_layout(tmp_path: Path) -> None:
    simulation = pointsensscalar.simdata_2d_analytic()
    assert simulation.time is not None
    field = sens.FieldScalar(simulation, "temperature", geom.EDim.TWOD)
    shared_angle = Rotation.from_quat([0, 0, 0.123, 0.456])
    first = sens.SensorData(
        positions=np.array([[1.0, 1.0, 0.0], [2.0, 1.0, 0.0]]),
        sample_times=simulation.time[:2],
        angles=(shared_angle,),
        spatial_averager=sens.EIntSpatialType.QUAD4PT,
        spatial_dims=np.array([0.4, 0.2, 0.0]),
    )
    second = sens.SensorData(
        positions=np.array([[3.0, 1.0, 0.0], [4.0, 1.0, 0.0]]),
        angles=(Rotation.identity(), Rotation.from_rotvec([0, 0, -0.3])),
    )
    arrays = {
        "shared": sens.SensorsPoint(first, field),
        "per_sensor": sens.SensorsPoint(second, field),
    }
    for array in arrays.values():
        array.set_error_chain([sens.ErrRandGen(sens.GenNormal(std=0.1))])
    result = opt.SensorOptEngine(
        sensor_arrays=arrays,
        design_space=opt.DesignSpace(),
        objectives=(
            opt.ObjSignal(
                sensor_keys=tuple(arrays),
                reductions=opt.ESignalReduce.RMS,
            ),
        ),
        optimiser=opt.OptFixedLayout(),
        progress=False,
    ).optimise()
    assert result.success

    path = tmp_path / "optimal.json"
    sens.save_sensor_layout(path, result.sensor_data)
    loaded = sens.load_sensor_layout(str(path))
    assert list(loaded) == list(result.sensor_data)
    for name, expected in result.sensor_data.items():
        actual = loaded[name]
        np.testing.assert_array_equal(actual.positions, expected.positions)
        np.testing.assert_array_equal(actual.sample_times, expected.sample_times)
        np.testing.assert_array_equal(actual.spatial_dims, expected.spatial_dims)
        assert actual.spatial_averager is expected.spatial_averager
        assert actual.angles is not None and expected.angles is not None
        np.testing.assert_array_equal(
            [angle.as_quat() for angle in actual.angles],
            [angle.as_quat() for angle in expected.angles],
        )
    assert loaded["per_sensor"].sample_times is None
    assert loaded["per_sensor"].spatial_dims is None

    simulator = sens.ExperimentSimulator(
        {"simulation": simulation}, arrays, seed=42, progress=False
    )
    original = simulator.run_layouts({"optimal": result.sensor_data}, num_exp_per_sim=3)
    replay = simulator.run_layouts({"optimal": loaded}, num_exp_per_sim=3)
    assert original["optimal"].keys() == replay["optimal"].keys()
    for key, values in original["optimal"].items():
        np.testing.assert_array_equal(replay["optimal"][key], values)


def test_save_and_load_empty_layouts(tmp_path: Path) -> None:
    path = tmp_path / "empty.json"
    sens.save_sensor_layout(path, {})
    assert sens.load_sensor_layout(path) == {}
    sens.save_sensor_layout(
        path, {"empty": sens.SensorData(positions=np.empty((0, 3)), angles=())}
    )
    data = sens.load_sensor_layout(path)["empty"]
    assert data.positions is not None and data.positions.shape == (0, 3)
    assert data.angles == ()
    assert data.sample_times is None


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("positions", [[1, 2]], "Sensor positions"),
        ("sample_times", [float("nan")], "finite"),
        ("quaternions_xyzw", [[0, 0, 0, 2]], "unit norm"),
        ("quaternions_xyzw", [[0, 0, 0, 1]] * 2, "one rotation or one per sensor"),
        ("spatial_averager", "unknown", "Unknown spatial averager"),
    ],
)
def test_load_rejects_invalid_layout_array(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    path = tmp_path / "invalid.json"
    sens.save_sensor_layout(
        path, {"point": sens.SensorData(positions=np.zeros((1, 3)))}
    )
    document = json.loads(path.read_text())
    document["arrays"][0][field] = value
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=message):
        sens.load_sensor_layout(path)


def test_load_rejects_unknown_versions_and_duplicate_names(tmp_path: Path) -> None:
    path = tmp_path / "layout.json"
    sens.save_sensor_layout(
        path, {"point": sens.SensorData(positions=np.zeros((1, 3)))}
    )
    document = json.loads(path.read_text())
    document["arrays"].append(document["arrays"][0])
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="Duplicate sensor array name"):
        sens.load_sensor_layout(path)
    document["version"] = 2
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="Unsupported sensor layout version"):
        sens.load_sensor_layout(path)


def test_invalid_layout_leaves_existing_file_intact(tmp_path: Path) -> None:
    path = tmp_path / "layout.json"
    sens.save_sensor_layout(path, {})
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Sensor positions"):
        sens.save_sensor_layout(path, {"array": sens.SensorData()})
    assert path.read_bytes() == original
