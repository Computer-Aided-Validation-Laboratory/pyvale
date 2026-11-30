# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import numpy as np
import pytest

import pyvale.geomops as geom
import pyvale.sensorsim as sens


def evaluate_affine_field(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    return 20.0 + 2.0 * points[:, 0, None, None] + 3.0 * times[None, None, :]


@pytest.mark.parametrize("store_all_errs", [False, True])
@pytest.mark.parametrize(
    ("dependence", "systematic_error"),
    [(sens.EErrDep.INDEPENDENT, 9.0), (sens.EErrDep.DEPENDENT, 10.0)],
)
def test_offset_gain_and_random_error_accounting(
    store_all_errs: bool, dependence: sens.EErrDep, systematic_error: float
) -> None:
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_affine_field, default_times=np.array([0.0]), num_components=1
    )
    field = sens.FieldScalar(sampler, "temperature", geom.EDim.TWOD)
    array = sens.SensorsPoint(sens.SensorData(positions=np.zeros((2, 3))), field)
    array.set_error_chain(
        [
            sens.ErrSysOffset(5.0),
            sens.ErrSysOffsetPercent(20.0, err_dep=dependence),
            sens.ErrRandGen(sens.GenNormal(mean=2.0, std=0.0, seed=17)),
        ],
        sens.ErrIntOpts(store_all_errs=store_all_errs),
    )

    measurements = array.sim_measurements()
    np.testing.assert_allclose(array.get_truth(), np.full((2, 1, 1), 20.0))
    systematic = array.get_errors_systematic()
    random = array.get_errors_random()
    total_error = array.get_errors_total()
    assert systematic is not None and random is not None and total_error is not None
    np.testing.assert_allclose(systematic, systematic_error)
    np.testing.assert_allclose(random, 2.0)
    np.testing.assert_allclose(total_error, systematic_error + 2.0)
    np.testing.assert_allclose(measurements, 20.0 + systematic_error + 2.0)
    np.testing.assert_allclose(measurements, array.get_truth() + total_error)


def test_field_error_matches_known_position_and_time_offsets() -> None:
    times = np.array([0.0, 1.0, 2.0])
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_affine_field, default_times=times, num_components=1
    )
    field = sens.FieldScalar(sampler, "temperature", geom.EDim.TWOD)
    array = sens.SensorsPoint(
        sens.SensorData(positions=np.zeros((2, 3)), sample_times=times), field
    )
    position_offsets = np.array([[0.5, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    time_offsets = np.array([0.25, 0.5, -0.25])
    array.set_error_chain(
        [
            sens.ErrSysField(
                field,
                sens.ErrFieldData(
                    pos_offset_xyz=position_offsets, time_offset=time_offsets
                ),
            )
        ]
    )

    measurements = array.sim_measurements()
    expected_error = 2.0 * position_offsets[:, 0, None, None] + 3.0 * time_offsets
    systematic = array.get_errors_systematic()
    assert systematic is not None
    np.testing.assert_allclose(systematic, expected_error)
    np.testing.assert_allclose(measurements, array.get_truth() + expected_error)


def test_error_chain_diagnostics_describe_only_the_latest_trial() -> None:
    sensor_data = sens.SensorData(positions=np.zeros((2, 3)))
    truth = np.full((2, 1, 1), 20.0)
    integrator = sens.ErrIntegrator(
        [sens.ErrSysOffset(5.0)],
        sensor_data,
        truth.shape,
        sens.ErrIntOpts(store_all_errs=True),
    )

    for _ in range(2):
        np.testing.assert_array_equal(integrator.calc_errors_from_chain(truth), 5.0)
        np.testing.assert_array_equal(integrator.get_errs_by_chain(), truth[None] / 4)
        acquisition_states = integrator.get_sens_data_by_chain()
        assert acquisition_states is not None
        assert len(acquisition_states) == 1


def test_field_error_requires_nominal_positions() -> None:
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_affine_field, default_times=np.array([0.0]), num_components=1
    )
    field = sens.FieldScalar(sampler, "temperature", geom.EDim.TWOD)
    error = sens.ErrSysField(field, sens.ErrFieldData())

    with pytest.raises(ValueError, match="nominal sensor positions"):
        error.sim_errs(np.zeros((1, 1, 1)), sens.SensorData())


@pytest.mark.parametrize(
    ("generator", "expected"),
    [
        (sens.GenF(5.0, 7.0, seed=123), np.random.default_rng(123).f(5.0, 7.0, (2, 3))),
        (
            sens.GenGamma(2.0, 3.0, seed=123),
            np.random.default_rng(123).gamma(2.0, 3.0, (2, 3)),
        ),
    ],
)
def test_seeded_distribution_uses_all_parameters(
    generator: sens.IGenRandom,
    expected: np.ndarray,
) -> None:
    np.testing.assert_array_equal(generator.generate((2, 3)), expected)


@pytest.mark.parametrize("percent", [False, True])
def test_generated_systematic_offsets_are_shared_across_time(percent: bool) -> None:
    seed = 270
    truth = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    source = sens.GenNormal(mean=1.0, std=0.2, seed=seed)
    expected_offsets = np.random.default_rng(seed).normal(1.0, 0.2, (2, 2, 1))
    if percent:
        error = sens.ErrSysGenPercent(source)
        expected = truth * (expected_offsets / 100.0)
    else:
        error = sens.ErrSysGen(source)
        expected = np.broadcast_to(expected_offsets, truth.shape)

    actual, _ = error.sim_errs(truth, sens.SensorData())

    np.testing.assert_array_equal(actual, expected)
