# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Temporal interpolation on simulation-backed fields."""

import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import pyvale.sensorsim as sens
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
        sens.EDim.TWOD,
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
