"""Check console status independently of stored SensorOpt history."""

import numpy as np
import pytest

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.verif.analyticsimdatafactory import scalar_linear_2d


@pytest.fixture
def engine() -> opt.SensorOptEngine:
    simulation, _ = scalar_linear_2d()
    sites = np.array([[1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [3.0, 1.0, 0.0]])
    field = sens.FieldScalar(simulation, "temperature", geom.EDim.TWOD)
    array = sens.SensorsPoint(sens.SensorData(positions=sites[:2]), field)
    return opt.SensorOptEngine(
        sensor_arrays={"point": array},
        design_space=opt.DesignSpace(
            positions={"point": sites},
            position_axes={"point": opt.EDesignAxis.DISC},
        ),
        objectives=(opt.ObjSensorCost(unit_costs={"point": 1.0}),),
        optimiser=opt.OptGreedyForward(num_sensors=2),
        seed=42,
    )


def test_progress_defaults_on_and_reports_returned_cost(
    engine: opt.SensorOptEngine, capsys: pytest.CaptureFixture[str]
) -> None:
    result = engine.optimise()
    assert result.history is None
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "[SensorOpt] Forward greedy | 2 sensors requested | 1 worker"
    assert "Step 1/2 | 1 sensor | 3 scored | best cost 1 |" in lines[1]
    assert "Step 2/2 | 2 sensors | 5 scored | best cost 1 |" in lines[2]
    assert "Finished | sensor count reached | 2 sensors | final cost 2 |" in lines[3]

    engine.progress = False
    engine.history_stride = 1
    quiet = engine.optimise()
    assert quiet.history is not None
    assert capsys.readouterr().out == ""
    np.testing.assert_array_equal(result.objective_values, quiet.objective_values)
    np.testing.assert_array_equal(
        result.sensor_data["point"].positions, quiet.sensor_data["point"].positions
    )


def test_parallel_multistart_status_identifies_each_start(
    engine: opt.SensorOptEngine, capfd: pytest.CaptureFixture[str]
) -> None:
    engine.workers = 2
    times = engine.sensor_arrays["point"].get_field().get_time_steps()
    assert times is not None
    engine.design_space.sample_times = {"point": (times[:1], times[-1:])}
    engine.optimiser = opt.OptMultiStart(
        optimiser=opt.OptGreedyForward(num_sensors=2),
        starts=(
            opt.OptStartLayout(sites={"point": (0,)}),
            opt.OptStartLayout(sites={"point": (1,)}),
        ),
    )
    assert engine.optimise().success
    lines = capfd.readouterr().out.splitlines()
    assert len(lines) == 6
    assert "Multistart forward greedy | 2 sensors requested | 2 workers" in lines[0]
    assert "Schedule 1/2 | Start 1 | Step 1/1 | 2 sensors | 3 scored |" in lines[1]
    assert "Schedule 1/2 | Start 2 | Step 1/1 | 2 sensors | 6 scored |" in lines[2]
    assert "Schedule 2/2 | Start 1 | Step 1/1 | 2 sensors | 9 scored |" in lines[3]
    assert "Schedule 2/2 | Start 2 | Step 1/1 | 2 sensors | 12 scored |" in lines[4]
    assert "Finished | sensor count reached" in lines[5]


def test_exhaustive_status_reports_last_candidate_before_finish(
    engine: opt.SensorOptEngine, capsys: pytest.CaptureFixture[str]
) -> None:
    engine.optimiser = opt.OptExhaustive(num_sensors=1, max_iterations=2)
    result = engine.optimise()
    assert result.stop_condition is opt.EOptStopCond.ITERATION_LIMIT
    lines = capsys.readouterr().out.splitlines()
    assert "Candidate 1 | 1 sensor | 1 scored |" in lines[1]
    assert "Candidate 2 | 1 sensor | 2 scored |" in lines[-2]
    assert "Finished | iteration limit | 1 sensor | final cost 1 |" in lines[-1]


def test_target_status_uses_steps_without_an_iteration_total(
    engine: opt.SensorOptEngine, capsys: pytest.CaptureFixture[str]
) -> None:
    engine.optimiser = opt.OptGreedyForward(target_objective=1.0)
    assert engine.optimise().success
    lines = capsys.readouterr().out.splitlines()
    assert "Forward greedy | target cost 1 |" in lines[0]
    assert "Step 1 | 1 sensor | 3 scored |" in lines[1]
    assert "Finished | objective target reached |" in lines[2]
