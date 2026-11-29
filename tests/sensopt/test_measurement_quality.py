# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Analytic references for measurement error and constant-noise SNR."""

import numpy as np
import pytest

import pyvale.sensoropt as opt
import pyvale.sensorsim as sens


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        (opt.EErrMetric.RMSE, [np.sqrt(35.0 / 3.0), np.sqrt(17.0 / 3.0)]),
        (opt.EErrMetric.MAE, [3.0, 5.0 / 3.0]),
        (opt.EErrMetric.MAX_ERR, [5.0, 4.0]),
    ],
)
def test_measurement_error_pools_readings_and_preserves_experiments(
    metric: opt.EErrMetric, expected: list[float]
) -> None:
    keys = sens.EExpSimKeys
    first = np.array([[[[-3.0, 1.0]]], [[[4.0, -1.0]]]])
    second = np.array([[[[5.0]]], [[[0.0]]]])
    sensor_data = {
        "a": sens.SensorData(positions=np.zeros((1, 3))),
        "b": sens.SensorData(positions=np.zeros((1, 3))),
    }
    objective = opt.ObjMeasErr(sensor_keys=("a", "b", "unused"), metric=metric)
    assert objective.get_required_outputs() == frozenset({keys.MEASUREMENT, keys.TRUTH})
    outputs: dict[tuple[str, str, sens.EExpSimKeys], np.ndarray] = {}
    for scenario, scale in (("a", 1.0), ("b", 2.0)):
        for key, error in (("a", first), ("b", second)):
            truth = np.full_like(error, 20.0)
            outputs[scenario, key, keys.TRUTH] = truth
            outputs[scenario, key, keys.MEASUREMENT] = truth + scale * error

    actual = objective.eval(
        sensor_data=sensor_data, experiment_data=outputs, scenario_keys=("a", "b")
    )
    np.testing.assert_allclose(actual, np.array([[1.0], [2.0]]) * expected)


def test_snr_uses_nominal_rms_and_clamps_zero_signal() -> None:
    objective = opt.ObjSignalToNoise(sensor_keys=("a",), noise_rms=2.0, min_snr_db=-80)
    truth_key = sens.EExpSimKeys.TRUTH
    assert objective.get_required_outputs() == frozenset({truth_key})
    truth = np.array([[[[0.0, 8.0]]], [[[0.0, 8.0]]]])
    zero = np.zeros_like(truth)
    outputs = {("signal", "a", truth_key): truth, ("zero", "a", truth_key): zero}
    actual = objective.eval(
        sensor_data={"a": sens.SensorData()},
        experiment_data=outputs,
        scenario_keys=("signal", "zero"),
    )
    expected = -20.0 * np.log10(np.sqrt(32.0) / 2.0)
    np.testing.assert_allclose(actual, [[expected, expected], [80.0, 80.0]])
    with pytest.raises(ValueError, match="noise_rms"):
        opt.ObjSignalToNoise(sensor_keys=("a",), noise_rms=0.0)
