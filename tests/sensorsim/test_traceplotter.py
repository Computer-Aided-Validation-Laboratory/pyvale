from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pytest

import pyvale.geomops as geom
import pyvale.sensorsim as sens
from pyvale.sensorsim.visualimages import plot_field_image


def evaluate_traces(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    return points[:, 0, None, None] + times[None, None, :]


@pytest.fixture
def sensor_array() -> Iterator[sens.SensorsPoint]:
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_traces,
        default_times=np.array([0.0, 1.0]),
        num_components=1,
    )
    field = sens.FieldScalar(sampler, "temperature", geom.EDim.TWOD)
    positions = np.zeros((6, 3))
    positions[:, 0] = np.arange(6)
    yield sens.SensorsPoint(sens.SensorData(positions=positions), field)
    plt.close("all")


@pytest.mark.parametrize(("sensors_per_plot", "expected"), [(2, 3), (None, 1), (7, 1)])
def test_trace_grid_groups_simulation_truth_and_measurements(
    sensor_array: sens.SensorsPoint, sensors_per_plot: int | None, expected: int
) -> None:
    options = sens.TraceOptsSensor(sensors_per_plot=sensors_per_plot, sim_line=":")
    _, axes = sens.plot_time_traces(sensor_array, trace_opts=options)

    populated_axes = [axis for axis in axes if axis.get_visible()]
    assert len(populated_axes) == expected
    expected_sensor = 0
    for axis in populated_axes:
        for line in axis.lines:
            np.testing.assert_array_equal(
                line.get_ydata(), [expected_sensor // 3, expected_sensor // 3 + 1]
            )
            expected_sensor += 1
    assert expected_sensor == 18


def test_trace_selection_uses_sensor_numbers_without_mutating_options(
    sensor_array: sens.SensorsPoint,
) -> None:
    options = sens.TraceOptsSensor(sensors_to_plot=np.array([6, 1]), truth_line=None)
    _, axes = sens.plot_time_traces(sensor_array, trace_opts=options)

    np.testing.assert_array_equal(axes[0].lines[0].get_ydata(), [5.0, 6.0])
    np.testing.assert_array_equal(axes[0].lines[1].get_ydata(), [0.0, 1.0])
    np.testing.assert_array_equal(options.sensors_to_plot, [6, 1])
    assert options.one_line is None


def test_plot_field_image_uses_explicit_options() -> None:
    image = np.arange(6).reshape(2, 3)
    options = sens.PlotOptsGeneral(resolution=120)
    figure, axis = plot_field_image(image, title_str="Temperature", plot_opts=options)
    try:
        assert figure.dpi == 120
        assert axis.get_title() == "Temperature"
        np.testing.assert_array_equal(axis.images[0].get_array(), image)
    finally:
        plt.close(figure)
