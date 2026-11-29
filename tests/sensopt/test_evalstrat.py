# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Analytic reference checks for ordered objective loss reductions."""

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

import pyvale.sensoropt as opt


@pytest.mark.parametrize(
    ("reduction", "expected"),
    [
        (opt.EvalMean(axis=opt.EEvalAxis.VIRTUAL_EXP), 4.0),
        (opt.EvalMedian(axis=opt.EEvalAxis.VIRTUAL_EXP), 3.0),
        (opt.EvalMax(axis=opt.EEvalAxis.VIRTUAL_EXP), 10.0),
        (opt.EvalMeanVar(axis=opt.EEvalAxis.VIRTUAL_EXP, penalty=2.0), 32.0),
        (
            opt.EvalMeanStd(axis=opt.EEvalAxis.VIRTUAL_EXP, penalty=2.0),
            4.0 + 2.0 * np.sqrt(14.0),
        ),
        (opt.EvalMedianMAD(axis=opt.EEvalAxis.VIRTUAL_EXP, penalty=2.0), 7.0),
        (opt.EvalQuantile(axis=opt.EEvalAxis.VIRTUAL_EXP, probability=0.75), 5.5),
        (opt.EvalCVaR(axis=opt.EEvalAxis.VIRTUAL_EXP, probability=0.625), 8.0),
        (opt.EvalCVaR(axis=opt.EEvalAxis.VIRTUAL_EXP, probability=0.99), 10.0),
        (opt.EvalCVaR(axis=opt.EEvalAxis.VIRTUAL_EXP, probability=0.0), 4.0),
    ],
)
def test_reduce_each_scenario_independently(
    reduction: opt.IEvalReduction, expected: float
) -> None:
    losses = np.array([[10.0, 0.0, 4.0, 2.0], [11.0, 1.0, 5.0, 3.0]])
    strategy = opt.EvalStrat(reductions=(reduction,))
    actual = strategy.reduce(losses, scenario_keys=("a", "b"))
    np.testing.assert_allclose(actual, [[expected], [expected + 1.0]])


def test_scenario_cvar_then_median() -> None:
    losses = np.array([[1.0, 15.0, 1.0], [8.0, 4.0, 1.0], [2.0, 3.0, 7.0]])
    scenario_tail = opt.EvalCVaR(axis=opt.EEvalAxis.SIM_SCENARIO, probability=0.5)
    experiment_median = opt.EvalMedian(axis=opt.EEvalAxis.VIRTUAL_EXP)
    strategy = opt.EvalStrat(reductions=(scenario_tail, experiment_median))
    actual = strategy.reduce(losses, scenario_keys=("a", "b", "c"))
    np.testing.assert_allclose(actual, [[6.0]])


@pytest.mark.parametrize(
    ("make_reduction", "message"),
    [
        (
            partial(opt.EvalMeanVar, axis=opt.EEvalAxis.VIRTUAL_EXP, penalty=-1.0),
            "penalty",
        ),
        (
            partial(opt.EvalMeanStd, axis=opt.EEvalAxis.VIRTUAL_EXP, penalty=np.inf),
            "penalty",
        ),
        (
            partial(opt.EvalMedianMAD, axis=opt.EEvalAxis.VIRTUAL_EXP, penalty=np.nan),
            "penalty",
        ),
        (
            partial(opt.EvalQuantile, axis=opt.EEvalAxis.VIRTUAL_EXP, probability=1.1),
            "probability",
        ),
        (
            partial(opt.EvalCVaR, axis=opt.EEvalAxis.VIRTUAL_EXP, probability=1.0),
            "probability",
        ),
    ],
)
def test_invalid_risk_parameters(
    make_reduction: Callable[[], opt.IEvalReduction], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        make_reduction()
