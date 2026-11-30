# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import runpy
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from scipy.spatial.transform import Rotation

import pyvale.geomops as geom
import pyvale.sensorsim as sens
from pyvale.verif.analyticsimdatafactory import scalar_linear_2d


def evaluate_temperature(
    points: npt.NDArray[np.float64], times: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    return (20.0 + points[:, 0, None] + times[None, :] ** 2)[:, None, :]


def test_analytic_scalar_with_inclusive_bounds() -> None:
    def evaluate_in_bounds(
        points: npt.NDArray[np.float64], times: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        assert np.all((0.0 <= points[:, 0]) & (points[:, 0] <= 2.0))
        assert np.all((0.0 <= times) & (times <= 1.0))
        return evaluate_temperature(points, times)

    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_in_bounds,
        default_times=np.array([0.0, 1.0]),
        num_components=1,
        bounds=sens.FieldSampleBounds(x=(0.0, 2.0), time=(0.0, 1.0)),
    )
    sensors_field = sens.FieldScalar(
        sampler,
        comp_key="temperature",
        spatial_dims=geom.EDim.TWOD,
    )
    sensors = sens.SensorsPoint(
        sensor_data=sens.SensorData(
            positions=np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
            sample_times=np.array([0.0, 0.5, 1.0, 1.5]),
        ),
        field=sensors_field,
    )
    np.testing.assert_allclose(
        sensors.get_truth(), [[[22.0, 22.25, 23.0, np.nan]], [[np.nan] * 4]]
    )
    np.testing.assert_allclose(
        sampler.sample(np.array([[0.0, 0.0, 0.0]])), [[[20.0, 21.0]]]
    )
    assert np.isnan(sampler.sample(np.array([[3.0, 0.0, 0.0]]))).all()
    assert sensors.get_descriptor() == sens.DescriptorFactory.scalar()

    descriptor = sens.DescriptorFactory.temperature()
    labelled = sens.SensorsPoint(sensors.get_sensor_data(), sensors_field, descriptor)
    assert labelled.get_descriptor() is descriptor


def evaluate_vector(
    points: npt.NDArray[np.float64], times: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    return np.broadcast_to(
        np.array([2.0, 3.0])[None, :, None], (len(points), 2, len(times))
    )


def evaluate_tensor(
    points: npt.NDArray[np.float64], times: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    return np.broadcast_to(
        np.array([2.0, 3.0, 1.0])[None, :, None], (len(points), 3, len(times))
    )


def test_analytic_vector_and_tensor_rotations() -> None:
    data = sens.SensorData(
        positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        angles=(Rotation.identity(), Rotation.from_euler("z", 90, degrees=True)),
    )
    times = np.array([0.0])
    vector_field = sens.FieldVector(
        sens.FieldSampleAnalytic(
            evaluate=evaluate_vector, default_times=times, num_components=2
        ),
        comp_keys=("x", "y"),
        spatial_dims=geom.EDim.TWOD,
    )
    vector = sens.SensorsPoint(
        sensor_data=data,
        field=vector_field,
    )
    tensor_field = sens.FieldTensor(
        sens.FieldSampleAnalytic(
            evaluate=evaluate_tensor, default_times=times, num_components=3
        ),
        norm_comp_keys=("xx", "yy"),
        dev_comp_keys=("xy",),
        spatial_dims=geom.EDim.TWOD,
    )
    tensor = sens.SensorsPoint(
        sensor_data=data,
        field=tensor_field,
    )
    np.testing.assert_allclose(vector.get_truth()[..., 0], [[2.0, 3.0], [3.0, -2.0]])
    np.testing.assert_allclose(
        tensor.get_truth()[..., 0], [[2.0, 3.0, 1.0], [3.0, 2.0, -1.0]]
    )
    assert vector.get_descriptor() == sens.DescriptorFactory.vector()
    assert tensor.get_descriptor() == sens.DescriptorFactory.tensor(geom.EDim.TWOD)


def test_replacing_sampler_clears_caches_and_refreshes_time_shape() -> None:
    sim_data, _ = scalar_linear_2d()
    positions = np.array([[1.0, 1.0, 0.0]])
    sensors_field = sens.FieldScalar(
        sim_data,
        comp_key="temperature",
        spatial_dims=geom.EDim.TWOD,
    )
    sensors = sens.SensorsPoint(
        sensor_data=sens.SensorData(positions=positions),
        field=sensors_field,
    )
    sensors.set_error_chain([sens.ErrSysOffset(offset=2.0)])
    before = sensors.sim_measurements().copy()
    times = np.array([0.0, 0.25, 0.5])

    sensors.set_field_sampler(
        sens.FieldSampleAnalytic(
            evaluate=evaluate_temperature, default_times=times, num_components=1
        )
    )
    assert sensors.get_measurement_shape() == (1, 1, 3)
    np.testing.assert_array_equal(sensors.get_errors_total(), np.zeros((1, 1, 3)))
    np.testing.assert_allclose(
        sensors.get_measurements(), (23.0 + times**2)[None, None]
    )
    with pytest.raises(ValueError, match="component count"):
        sensors.set_field_sampler(
            sens.FieldSampleAnalytic(
                evaluate=evaluate_vector, default_times=times, num_components=2
            )
        )
    np.testing.assert_allclose(sensors.get_truth(), (21.0 + times**2)[None, None])

    sensors.set_field_sampler(
        sens.FieldInterpMesh(sim_data, ("temperature",), geom.EDim.TWOD)
    )
    np.testing.assert_allclose(sensors.get_measurements(), before)


def evaluate_shifted_temperature(
    points: npt.NDArray[np.float64], times: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    return 2.0 * evaluate_temperature(points, times)


def test_sampler_swap_is_local_and_rebinds_field_errors() -> None:
    times = np.array([0.0, 1.0])
    original = sens.FieldSampleAnalytic(
        evaluate=evaluate_temperature, default_times=times, num_components=1
    )
    field = sens.FieldScalar(original, "temperature", geom.EDim.TWOD)
    data = sens.SensorData(positions=np.array([[1.0, 0.0, 0.0]]))
    first = sens.SensorsPoint(data, field)
    second = sens.SensorsPoint(data, field)
    first.set_error_chain(
        [
            sens.ErrSysField(
                field, sens.ErrFieldData(pos_offset_xyz=np.array([[0.5, 0.0, 0.0]]))
            )
        ]
    )

    np.testing.assert_allclose(first.sim_measurements(), [[[21.5, 22.5]]])
    np.testing.assert_allclose(second.get_truth(), [[[21.0, 22.0]]])
    replacement = sens.FieldSampleAnalytic(
        evaluate=evaluate_shifted_temperature, default_times=times, num_components=1
    )

    detached = first.get_field().with_sampler(replacement)
    np.testing.assert_allclose(detached.sample_field(data.positions), [[[42.0, 44.0]]])
    assert first.get_field() is field

    working = sens.copy_sensor_array(first, sampler=replacement)
    np.testing.assert_array_equal(working.get_errors_total(), np.zeros((1, 1, 2)))
    np.testing.assert_allclose(working.sim_measurements(), [[[43.0, 45.0]]])
    assert first.get_field() is field
    np.testing.assert_allclose(first.get_measurements(), [[[21.5, 22.5]]])

    first.set_field_sampler(replacement)

    assert first.get_field() is not field
    assert second.get_field() is field
    np.testing.assert_allclose(second.get_truth(), [[[21.0, 22.0]]])
    np.testing.assert_allclose(first.get_truth(), [[[42.0, 44.0]]])
    np.testing.assert_allclose(first.sim_measurements(), [[[43.0, 45.0]]])
    np.testing.assert_allclose(first.get_errors_total(), [[[1.0, 1.0]]])

    cached = first.get_measurements()
    with pytest.raises(ValueError, match="one-dimensional"):
        first.set_sensor_data(
            sens.SensorData(positions=data.positions, sample_times=np.zeros((2, 1)))
        )
    assert first.get_measurements() is cached

    first.set_error_chain([sens.ErrRandGen(sens.GenNormal(std=1.0, seed=123))])
    first.sim_measurements()
    control = sens.copy_sensor_array(first)

    first.set_field_sampler(original)
    first.sim_measurements()
    control.sim_measurements()
    np.testing.assert_array_equal(
        first.get_errors_random(), control.get_errors_random()
    )


def test_working_array_shares_sim_data_and_owns_mutable_state() -> None:
    sim_data, _ = scalar_linear_2d()
    field = sens.FieldScalar(sim_data, "temperature", geom.EDim.TWOD)
    data = sens.SensorData(positions=np.array([[1.0, 0.0, 0.0]]))
    source = sens.SensorsPoint(data, field)
    source.set_error_chain([sens.ErrSysOffset(offset=2.0)])
    measurements = source.sim_measurements()

    working = sens.copy_sensor_array(source)
    assert working.get_field() is source.get_field()
    assert working.get_field().get_sim_data() is source.get_field().get_sim_data()
    assert working.get_error_integrator() is not source.get_error_integrator()
    assert working.get_descriptor() is not source.get_descriptor()
    np.testing.assert_array_equal(
        working.get_errors_total(), np.zeros(working.get_measurement_shape())
    )

    working.set_sensor_data(sens.SensorData(positions=np.array([[2.0, 0.0, 0.0]])))
    working.sim_measurements()
    np.testing.assert_array_equal(source.get_sensor_data().positions, data.positions)
    assert source.get_measurements() is measurements


@pytest.mark.parametrize(
    ("example", "num_strain_components"),
    [("ex6a_analytic_thermmech2d", 3), ("ex6b_analytic_thermmech3d", 6)],
)
def test_analytic_thermomechanical_examples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    example: str,
    num_strain_components: int,
) -> None:
    monkeypatch.chdir(tmp_path)
    namespace = runpy.run_module(f"pyvale.examples.extsensorsim.{example}")

    temperature = namespace["temperature_measurements"]
    strain = namespace["strain_measurements"]
    assert temperature.shape == (3, 1, 27)
    assert strain.shape == (3, num_strain_components, 33)
    assert np.all(np.isfinite(temperature))
    assert np.all(np.isfinite(strain))
    assert not namespace["display_grid"].point_data

    output_path = namespace["output_path"]
    for component in ("temperature", "axial_strain"):
        for plot_type in ("sensor_locations", "traces"):
            image = output_path / f"{component}_{plot_type}.png"
            assert image.stat().st_size > 0


def test_analytic_sampler_rejects_missing_component_axis() -> None:
    def evaluate_without_component_axis(
        points: np.ndarray, times: np.ndarray
    ) -> np.ndarray:
        return points[:, 0, None] + times[None, :]

    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_without_component_axis,
        default_times=np.array([0.0, 1.0]),
        num_components=1,
    )
    with pytest.raises(ValueError, match="must return samples with shape"):
        sampler.sample(np.zeros((2, 3)))


def test_reseeded_copies_reproduce_draws_and_preserve_source_rng() -> None:
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_temperature,
        default_times=np.array([0.0, 1.0]),
        num_components=1,
    )
    field = sens.FieldScalar(sampler, "temperature", geom.EDim.TWOD)
    source = sens.SensorsPoint(sens.SensorData(positions=np.zeros((2, 3))), field)
    source.set_error_chain([sens.ErrRandGen(sens.GenNormal(seed=123))])
    source.sim_measurements()

    control = sens.copy_sensor_array(source)
    first = sens.copy_sensor_array(source, seed=456)
    second = sens.copy_sensor_array(source, seed=456)
    first_draw = first.sim_measurements()
    np.testing.assert_array_equal(first_draw, second.sim_measurements())
    np.testing.assert_array_equal(first.sim_measurements(), second.sim_measurements())
    source_draw = source.sim_measurements()
    np.testing.assert_array_equal(source_draw, control.sim_measurements())
    assert not np.array_equal(first_draw, source_draw)


def test_analytic_sampler_owns_results_and_protects_callback_inputs() -> None:
    points = np.zeros((2, 3))
    times = np.array([0.0, 1.0])
    buffer = np.full((2, 1, 2), 5.0)

    def evaluate(sample_points: np.ndarray, sample_times: np.ndarray) -> np.ndarray:
        sample_points[:] = 10.0
        sample_times[:] = 20.0
        return buffer

    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate, default_times=times, num_components=1
    )
    samples = sampler.sample(points, times)
    buffer[:] = 30.0

    np.testing.assert_array_equal(samples, 5.0)
    np.testing.assert_array_equal(points, 0.0)
    np.testing.assert_array_equal(times, [0.0, 1.0])
