# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Reported channels and channel-scoped sensor errors."""

import runpy
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from scipy.spatial.transform import Rotation

import pyvale.geomops as geom
import pyvale.sensorsim as sens


def evaluate_vector(
    points: npt.NDArray[np.float64], times: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    x_component = np.broadcast_to(3.0 + points[:, 0, None], (len(points), len(times)))
    return np.stack((x_component, np.full_like(x_component, 4.0)), axis=1)


@pytest.mark.parametrize("store_all_errs", [False, True])
def test_field_and_channel_errors_act_on_reported_readings(
    store_all_errs: bool,
) -> None:
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_vector, default_times=np.array([0.0, 1.0]), num_components=2
    )
    field = sens.FieldVector(sampler, ("x", "y"), geom.EDim.TWOD)
    data = sens.SensorData(positions=np.zeros((2, 3)))
    array = sens.SensorsPoint(
        data,
        field,
        channels=(
            sens.EVecReduce.MAGNITUDE,
            sens.VecProjection(direction=(0.0, 2.0), name="vertical"),
            "x",
        ),
    )
    mounting_error = sens.ErrSysField(
        field, sens.ErrFieldData(pos_offset_xyz=np.array([[1.0, 0.0, 0.0]]))
    )
    array.set_error_chain(
        [
            mounting_error,
            sens.ErrOnChannels(
                channels=("vertical",),
                errors=(sens.ErrSysOffset(1.0),),
            ),
            sens.ErrOnChannels(
                channels=(sens.EVecReduce.MAGNITUDE, "x"),
                errors=(
                    sens.ErrSysOffsetPercent(10.0, err_dep=sens.EErrDep.DEPENDENT),
                ),
            ),
        ],
        sens.ErrIntOpts(store_all_errs=store_all_errs),
    )

    truth = np.array([5.0, 4.0, 3.0])
    reported = np.array([1.1 * np.sqrt(32.0), 5.0, 4.4])
    np.testing.assert_allclose(
        array.get_truth(), np.broadcast_to(truth[None, :, None], (2, 3, 2))
    )
    np.testing.assert_allclose(
        array.sim_measurements(), np.broadcast_to(reported[None, :, None], (2, 3, 2))
    )
    copied = sens.copy_sensor_array(array)
    np.testing.assert_allclose(copied.sim_measurements(), array.get_measurements())

    if store_all_errs:
        integrator = array.get_error_integrator()
        assert integrator is not None
        stored = integrator.get_errs_by_chain()
        assert stored is not None
        assert stored.shape == (3, 2, 3, 2)
        np.testing.assert_array_equal(stored[1, :, [0, 2], :], 0.0)
        np.testing.assert_allclose(stored.sum(axis=0), array.get_errors_total())

    with pytest.raises(ValueError, match="reading-only"):
        array.set_error_chain(
            [sens.ErrOnChannels(channels=("vertical",), errors=(mounting_error,))]
        )


def evaluate_symmetric_tensor(
    points: npt.NDArray[np.float64], times: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    components = np.array([2.0, 2.0, 4.0, 1.0, 0.0, 0.0])
    return np.broadcast_to(components[None, :, None], (len(points), 6, len(times)))


def test_three_dimensional_tensor_invariants_are_rotation_invariant() -> None:
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_symmetric_tensor,
        default_times=np.array([0.0]),
        num_components=6,
        bounds=sens.FieldSampleBounds(x=(0.0, 1.0)),
    )
    field = sens.FieldTensor(
        sampler, ("xx", "yy", "zz"), ("xy", "xz", "yz"), geom.EDim.THREED
    )
    data = sens.SensorData(
        positions=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        angles=(
            Rotation.identity(),
            Rotation.from_euler("z", 35.0, degrees=True),
            Rotation.identity(),
        ),
    )
    array = sens.SensorsPoint(
        data,
        field,
        channels=(
            sens.ETensReduce.PRINCIPAL_VALUES,
            sens.ETensReduce.TRACE,
            sens.ETensReduce.MEAN_NORMAL,
            sens.ETensReduce.DEVIATORIC_MAGNITUDE,
        ),
    )

    truth = array.get_truth()
    expected = [4.0, 3.0, 1.0, 8.0, 8.0 / 3.0, np.sqrt(14.0 / 3.0)]
    np.testing.assert_allclose(truth[:2, :, 0], [expected, expected])
    assert np.isnan(truth[2]).all()


@pytest.mark.data
def test_vector_tensor_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    example = runpy.run_module(
        "pyvale.examples.extsensorsim.ex8_vector_tensor_reductions"
    )
    assert example["magnitude_measurements"].shape[1] == 1
    assert example["displacement_measurements"].shape[1] == 2
    assert example["strain_measurements"].shape[1] == 8
    assert len(tuple(example["output_path"].glob("*.png"))) == 6


def evaluate_planar_tensor(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    components = np.array([4.0, 4.0, 2.0])
    return np.broadcast_to(components[None, :, None], (len(points), 3, len(times)))


def test_planar_principal_channels_and_grouped_errors() -> None:
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_planar_tensor, default_times=np.array([0.0]), num_components=3
    )
    field = sens.FieldTensor(sampler, ("xx", "yy"), ("xy",), geom.EDim.TWOD)
    array = sens.SensorsPoint(
        sens.SensorData(positions=np.zeros((1, 3))),
        field,
        channels=(
            sens.ETensReduce.PRINCIPAL_MIN,
            "xy",
            sens.ETensReduce.PRINCIPAL_VALUES,
            sens.ETensReduce.PRINCIPAL_MAX,
        ),
    )
    array.set_error_chain(
        [
            sens.ErrOnChannels(
                channels=(sens.ETensReduce.PRINCIPAL_VALUES,),
                errors=(sens.ErrSysOffset(3.0),),
            ),
        ]
    )

    assert array.get_channel_keys() == (
        "principal_min",
        "xy",
        "principal_1",
        "principal_2",
        "principal_max",
    )
    np.testing.assert_allclose(array.get_truth()[0, :, 0], [2, 2, 6, 2, 6])
    np.testing.assert_allclose(array.sim_measurements()[0, :, 0], [2, 2, 9, 5, 6])


@pytest.mark.parametrize(
    ("channels", "message"),
    [
        (("unknown",), "Unknown reported channel"),
        ((sens.EVecReduce.MAGNITUDE, "magnitude"), "same channel twice"),
    ],
)
def test_scoped_errors_validate_channel_selectors(
    channels: tuple[str | sens.EVecReduce, ...], message: str
) -> None:
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_vector, default_times=np.array([0.0]), num_components=2
    )
    field = sens.FieldVector(sampler, ("x", "y"), geom.EDim.TWOD)
    array = sens.SensorsPoint(
        sens.SensorData(positions=np.zeros((1, 3))),
        field,
        channels=(sens.EVecReduce.MAGNITUDE, "x"),
    )
    with pytest.raises(ValueError, match=message):
        array.set_error_chain(
            [sens.ErrOnChannels(channels=channels, errors=(sens.ErrSysOffset(1.0),))]
        )


def test_scoped_and_global_errors_follow_chain_order() -> None:
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_vector, default_times=np.array([0.0]), num_components=2
    )
    field = sens.FieldVector(sampler, ("x", "y"), geom.EDim.TWOD)
    array = sens.SensorsPoint(
        sens.SensorData(positions=np.zeros((1, 3))),
        field,
        channels=(sens.EVecReduce.MAGNITUDE, "x"),
    )
    array.set_error_chain(
        [
            sens.ErrSysOffset(1.0),
            sens.ErrOnChannels(
                channels=(sens.EVecReduce.MAGNITUDE,),
                errors=(sens.ErrSysOffset(2.0),),
            ),
            sens.ErrSysOffsetPercent(50.0, err_dep=sens.EErrDep.DEPENDENT),
            sens.ErrOnChannels(
                channels=("x",),
                errors=(
                    sens.ErrSysOffsetPercent(25.0, err_dep=sens.EErrDep.DEPENDENT),
                ),
            ),
        ]
    )

    np.testing.assert_allclose(array.sim_measurements()[0, :, 0], [12.0, 7.5])
