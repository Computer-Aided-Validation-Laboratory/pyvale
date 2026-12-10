# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pyvale.geomops as geom
import pyvale.sensorsim as sens


def evaluate_quadratic_field(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    return points[:, 0, None, None] ** 2 + times[None, None, :]


@pytest.mark.parametrize(
    ("spatial_averager", "second_moment"),
    [
        (sens.EIntSpatialType.RECT1PT, 0.0),
        (sens.EIntSpatialType.RECT4PT, 1.0 / 4.0),
        (sens.EIntSpatialType.RECT9PT, 2.0 / 27.0),
        (sens.EIntSpatialType.QUAD4PT, 1.0 / 12.0),
        (sens.EIntSpatialType.QUAD9PT, 1.0 / 12.0),
    ],
)
def test_spatial_rule_matches_rotated_quadratic_average(
    spatial_averager: sens.EIntSpatialType,
    second_moment: float,
) -> None:
    times = np.array([0.0, 2.0])
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_quadratic_field, default_times=times, num_components=1
    )
    field = sens.FieldScalar(sampler, "temperature", geom.EDim.TWOD)
    width, height = 4.0, 2.0
    sensor_data = sens.SensorData(
        positions=np.array([[0.0, 0.0, 0.0], [3.0, 1.0, 0.0]]),
        angles=(Rotation.identity(), Rotation.from_euler("z", 90, degrees=True)),
        spatial_averager=spatial_averager,
        spatial_dims=np.array([width, height, 0.0]),
    )
    array = sens.SensorsPoint(sensor_data, field)

    # The normalised second moment scales by the square of the projected width.
    expected_means = np.array(
        [width**2 * second_moment, 3.0**2 + height**2 * second_moment]
    )
    expected = expected_means[:, None, None] + times[None, None, :]
    np.testing.assert_allclose(array.get_truth(), expected)


def test_one_footprint_rotation_applies_to_all_sensors() -> None:
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_quadratic_field,
        default_times=np.array([0.0]),
        num_components=1,
    )
    field = sens.FieldScalar(sampler, "temperature", geom.EDim.TWOD)
    rotation = Rotation.from_euler("z", 90, degrees=True)
    positions = np.array([[0.0, 0.0, 0.0], [3.0, 1.0, 0.0]])
    spatial_dims = np.array([4.0, 2.0, 0.0])
    shared_rotation = sens.SensorData(
        positions=positions,
        angles=(rotation,),
        spatial_averager=sens.EIntSpatialType.QUAD4PT,
        spatial_dims=spatial_dims,
    )
    individual_rotations = sens.SensorData(
        positions=positions,
        angles=(rotation, rotation),
        spatial_averager=sens.EIntSpatialType.QUAD4PT,
        spatial_dims=spatial_dims,
    )

    shared = sens.SensorsPoint(shared_rotation, field).get_truth()
    individual = sens.SensorsPoint(individual_rotations, field).get_truth()
    np.testing.assert_allclose(shared, individual)


def evaluate_affine_vector(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    scale = 1.0 + points[:, 0, None, None] + times[None, None, :]
    return scale * np.array([3.0, 4.0])[None, :, None]


def evaluate_affine_tensor(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    scale = 1.0 + points[:, 0, None, None] + times[None, None, :]
    return scale * np.array([5.0, 1.0, 2.0])[None, :, None]


@pytest.mark.parametrize(
    "spatial_averager",
    [
        sens.EIntSpatialType.RECT4PT,
        sens.EIntSpatialType.RECT9PT,
        sens.EIntSpatialType.QUAD4PT,
        sens.EIntSpatialType.QUAD9PT,
    ],
)
@pytest.mark.parametrize("tensor_field", [False, True], ids=["vector", "tensor"])
def test_spatial_average_rotates_every_point_into_its_sensor_frame(
    spatial_averager: sens.EIntSpatialType, tensor_field: bool
) -> None:
    times = np.array([0.0, 2.0])
    if tensor_field:
        sampler = sens.FieldSampleAnalytic(
            evaluate=evaluate_affine_tensor, default_times=times, num_components=3
        )
        field = sens.FieldTensor(sampler, ("xx", "yy"), ("xy",), geom.EDim.TWOD)
        local_components = np.array([[5.0, 1.0, 2.0], [1.0, 5.0, -2.0]])
    else:
        sampler = sens.FieldSampleAnalytic(
            evaluate=evaluate_affine_vector, default_times=times, num_components=2
        )
        field = sens.FieldVector(sampler, ("x", "y"), geom.EDim.TWOD)
        local_components = np.array([[3.0, 4.0], [4.0, -3.0]])

    positions = np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
    sensor_data = sens.SensorData(
        positions=positions,
        angles=(Rotation.identity(), Rotation.from_euler("z", 90.0, degrees=True)),
        spatial_averager=spatial_averager,
        spatial_dims=np.array([4.0, 2.0, 0.0]),
    )

    # The average of an affine field over a symmetric footprint is its centre value.
    centre_scale = 1.0 + positions[:, 0, None, None] + times[None, None, :]
    expected = local_components[:, :, None] * centre_scale
    np.testing.assert_allclose(
        sens.SensorsPoint(sensor_data, field).get_truth(), expected
    )
