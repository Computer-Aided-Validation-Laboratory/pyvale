# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import runpy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import pyvale.geomops as geom
import pyvale.sensorsim as sens
from pyvale.dataio import SimData
from pyvale.verif.analyticsimdatafactory import scalar_linear_2d


@pytest.mark.parametrize("method", list(sens.ETimeInterp))
def test_temporal_interpolation_recovers_native_values(
    method: sens.ETimeInterp,
) -> None:
    native_times = np.array([0.0, 1.0, 2.5, 4.0])
    sample_times = np.array([4.0, 0.5, 2.5, 2.5, -1.0, 5.0])
    values = np.array(
        [
            [[0.0, 2.0, 3.0, 3.0], [1.0, 2.0, 4.0, 5.0]],
            [[np.nan] * 4, [20.0, 25.0, 29.0, 31.0]],
        ]
    )

    samples = sens.interp_to_sample_time(
        values, native_times, sample_times, method=method
    )
    np.testing.assert_array_equal(
        samples[..., [0, 2, 3, 4, 5]], values[..., [3, 2, 2, 0, 3]]
    )
    assert np.isnan(samples[1, 0]).all()
    assert np.isfinite(samples[1, 1]).all()


@pytest.mark.parametrize("use_mesh", [True, False])
def test_cubic_field_interpolates_a_cubic_time_history(use_mesh: bool) -> None:
    mesh, _ = scalar_linear_2d()
    assert mesh.coords is not None
    native_times = np.array([0.0, 1.0, 2.0, 3.0])
    temperature = 20.0 + mesh.coords[:, :1] + native_times**3
    sim_data = replace(mesh, time=native_times, node_vars={"temperature": temperature})
    if not use_mesh:
        sim_data.connect = None

    field = sens.FieldScalar(
        sim_data,
        "temperature",
        geom.EDim.TWOD,
        time_interp=sens.ETimeInterp.CUBIC_BSPLINE,
    )
    points = np.array([[1.0, 1.0, 0.0], [2.0, 1.0, 0.0]])
    sample_times = np.array([0.25, 0.75, 2.5])

    expected = 20.0 + points[:, 0, None, None] + sample_times**3
    np.testing.assert_allclose(field.sample_field(points, sample_times), expected)
    np.testing.assert_allclose(
        field.sample_field(points), 20.0 + points[:, 0, None, None] + native_times**3
    )


def test_pchip_does_not_overshoot_a_monotone_trace() -> None:
    times = np.arange(4.0)
    values = np.array([[[0.0, 0.0, 1.0, 1.0]]])
    sample_times = np.linspace(0.0, 3.0, 120)
    samples = sens.interp_to_sample_time(
        values, times, sample_times, method=sens.ETimeInterp.PCHIP
    )

    assert np.all(np.diff(samples, axis=-1) >= 0.0)
    assert samples.min() == 0.0
    assert samples.max() == 1.0


@pytest.mark.data
def test_temporal_interpolation_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    example = runpy.run_module(
        "pyvale.examples.extsensorsim.ex7_temporal_interpolation"
    )
    assert len(example["retained_indices"]) == 9
    assert len(example["traces"]) == 3
    retained = example["retained_indices"]
    indices = example["native_sample_indices"][retained]
    for trace in example["traces"].values():
        np.testing.assert_array_equal(trace[indices], example["native_trace"][retained])

    rmses = [np.sqrt(np.mean(errors**2)) for errors in example["errors"].values()]
    np.testing.assert_allclose(rmses, [1.495, 0.333, 0.259], atol=5e-4)
    assert (example["output_path"] / "temporal_interpolation.png").stat().st_size > 0


@pytest.mark.parametrize("method", list(sens.ETimeInterp))
def test_single_time_history_returns_constant(method: sens.ETimeInterp) -> None:
    values = np.array([[[3.0], [7.0]], [[-2.0], [np.nan]]])
    samples = sens.interp_to_sample_time(
        values, np.array([2.0]), np.array([-1.0, 2.0, 5.0]), method=method
    )
    np.testing.assert_array_equal(samples, np.repeat(values, 3, axis=-1))


@pytest.mark.parametrize("method", list(sens.ETimeInterp))
def test_interp_with_partially_missing_history(method: sens.ETimeInterp) -> None:
    times = np.arange(4.0)
    values = np.array([[[0.0, 2.0, np.nan, 6.0], [0.0, 2.0, 4.0, 6.0]]])
    requests = np.array([0.5, 1.5, 2.0, 2.5, 3.0])
    first_sample = 1.0 if method is sens.ETimeInterp.LINEAR else np.nan
    expected = [[[first_sample, np.nan, np.nan, np.nan, 6.0], [1, 3, 4, 5, 6]]]

    result = sens.interp_to_sample_time(values, times, requests, method=method)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("sampler_module", ["fieldinterpmesh", "fieldinterppoints"])
def test_native_times_bypass_temporal_interpolation(sampler_module: str) -> None:
    sim_data, _ = scalar_linear_2d()
    if sampler_module == "fieldinterppoints":
        sim_data.connect = None
    field = sens.FieldScalar(
        sim_data, "temperature", geom.EDim.TWOD, time_interp=sens.ETimeInterp.PCHIP
    )
    positions = np.array([[1.0, 1.0, 0.0]])
    array = sens.SensorsPoint(sens.SensorData(positions=positions), field)
    assert sim_data.time is not None
    expected = field.sample_field(positions, sim_data.time)

    with patch(f"pyvale.sensorsim.{sampler_module}.interp_to_sample_time") as interp:
        np.testing.assert_array_equal(array.get_truth(), expected)
        interp.assert_not_called()


def test_point_cloud_preserves_component_order_and_time_axis() -> None:
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    native_times = np.array([0.0, 1.0, 3.0])
    simulation = SimData(
        coords=nodes,
        time=native_times,
        node_vars={
            "first": nodes[:, :1] + 2.0 * native_times,
            "second": 10.0 - 3.0 * nodes[:, 1:2] + native_times,
        },
    )
    field = sens.FieldInterpPoints(
        simulation, ("second", "first"), geom.EDim.TWOD
    )
    points = np.array([[0.1, 0.3, 0.0], [0.6, 0.2, 0.0], [1.0, 1.0, 0.0]])
    times = np.array([0.5, 2.0])

    expected = np.stack(
        [10.0 - 3.0 * points[:2, 1:2] + times, points[:2, :1] + 2.0 * times],
        axis=1,
    )
    readings = field.sample(points, times)
    np.testing.assert_allclose(readings[:2], expected)
    assert np.isnan(readings[2]).all()
