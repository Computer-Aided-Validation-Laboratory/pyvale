# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class ExpSimStats:
    mean: np.ndarray | None = None

    std: np.ndarray | None = None

    max: np.ndarray | None = None

    min: np.ndarray | None = None

    med: np.ndarray | None = None

    q25: np.ndarray | None = None

    q75: np.ndarray | None = None

    mad: np.ndarray | None = None


def calc_exp_sim_stats(
    exp_data: dict[tuple[str, ...], np.ndarray],
) -> dict[tuple[str, ...], ExpSimStats]:

    # dict[tuple[str,..],shape=(n_exps,n_sens,n_comps,n_time_steps)]
    exp_stats: dict[tuple[str, ...], ExpSimStats] = {}

    for kk, dd in exp_data.items():
        # f = float
        if dd.dtype.kind == "f":
            exp_stats[kk] = calc_sensor_array_stats(dd)
        # U = unicode string, S = byte string
        elif dd.dtype.kind == "U" or dd.dtype.kind == "S":
            exp_stats[kk] = dd

        # Implicitly remove anything that we don't expect: integers, objects etc

    # dict[tuple[str,..],shape=(n_exps,n_sens,n_comps,n_time_steps)]
    return exp_stats


def calc_sensor_array_stats(exp_data: np.ndarray) -> ExpSimStats:

    axis: int = 0
    exp_stats = ExpSimStats(
        max=np.max(exp_data, axis=axis),
        min=np.min(exp_data, axis=axis),
        mean=np.mean(exp_data, axis=axis),
        std=np.std(exp_data, axis=axis),
        med=np.median(exp_data, axis=axis),
        q25=np.quantile(exp_data, 0.25, axis=axis),
        q75=np.quantile(exp_data, 0.75, axis=axis),
        mad=np.median(
            np.abs(exp_data - np.median(exp_data, axis=axis, keepdims=True)), axis=axis
        ),
    )
    return exp_stats
