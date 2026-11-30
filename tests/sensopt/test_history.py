# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Check optimisation checkpoints, candidate counts, and plot coordinates."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens


def evaluate_temperature(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    return points[:, 0, None, None] + times[None, None, :]


def build_engine() -> opt.SensorOptEngine:
    sites = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float64)
    sampler = sens.FieldSampleAnalytic(
        evaluate=evaluate_temperature,
        default_times=np.array([0.0, 1.0]),
        num_components=1,
    )
    field = sens.FieldScalar(sampler, "temperature", geom.EDim.TWOD)
    array = sens.SensorsPoint(sens.SensorData(positions=sites[:2]), field)
    return opt.SensorOptEngine(
        progress=False,
        sensor_arrays={"a": array},
        design_space=opt.DesignSpace(
            positions={"a": sites}, position_axes={"a": opt.EDesignAxis.DISC}
        ),
        objectives=(opt.ObjSensorCost(unit_costs={"a": 1.0}),),
        optimiser=opt.OptGreedyForward(num_sensors=2),
    )


def test_greedy_history_records_attempts_and_returned_step() -> None:
    engine = build_engine()
    assert engine.optimise().history is None
    engine.history_stride = 10
    engine.design_space.input_constraints = (
        opt.ConstrainSensSites(default=opt.SensSiteBounds(x=(0, 1))),
    )
    engine.design_space.output_constraints = (
        opt.ConstrainObjVal(
            objective=opt.ObjSensorCost(unit_costs={"a": 1}), max_value=1.5
        ),
    )

    result = engine.optimise()
    assert result.stop_condition is opt.EOptStopCond.NO_FEASIBLE_MOVE
    history = result.history
    assert history is not None and history.selected_run_index == 0
    run = history.runs[0]
    assert [step.iteration for step in run.steps] == [0, 1, 2]
    selected = run.selected_step
    assert selected is not None and selected is run.steps[1]
    assert selected.current_objective == 1.0
    assert selected.sensor_count == 1
    last = run.steps[-1]
    assert last.current_objective is None and last.best_objective == 1.0
    assert (last.num_considered, last.num_scored) == (5, 2)
    assert (last.num_input_rejected, last.num_output_rejected) == (2, 1)

    figure, ax = opt.plot_opt_history(
        result, x_axis=opt.EOptHistoryAxis.SCORED_CANDIDATES
    )
    np.testing.assert_array_equal(ax.lines[2].get_xdata(), [2])
    np.testing.assert_array_equal(ax.lines[2].get_ydata(), [1.0])
    assert opt.plot_opt_history(result, ax=ax)[0] is figure
    plt.close(figure)


def test_schedule_searches_keep_separate_histories() -> None:
    engine = build_engine()
    engine.history_stride = 2
    engine.objectives = (opt.ObjSignalRMS(sensor_keys=("a",)),)
    engine.optimiser = opt.OptExhaustive(num_sensors=1)
    engine.design_space.sample_times = {"a": (np.array([0.0]), np.array([1.0]))}
    result = engine.optimise()
    assert result.num_iterations == 6

    history = result.history
    assert history is not None and history.selected_run_index == 1
    assert len(history.runs) == 2
    for index, run in enumerate(history.runs):
        np.testing.assert_array_equal(run.sample_times["a"], [float(index)])
        assert [step.iteration for step in run.steps] == [1, 2, 3]
        selected = run.selected_step
        assert selected is not None and selected is run.steps[-1]
        assert selected.current_objective == -2.0 - index
        assert selected.num_scored == 3


def test_selected_count_can_have_a_higher_cost_than_an_earlier_layout() -> None:
    engine = build_engine()
    engine.history_stride = 1
    result = engine.optimise()
    assert result.history is not None
    run = result.history.runs[0]
    assert run.selected_step is not None
    assert run.selected_step.current_objective == 2.0
    assert run.selected_step.best_objective == 1.0


def test_history_stride_must_be_positive() -> None:
    engine = build_engine()
    engine.history_stride = 0
    with pytest.raises(ValueError, match="history_stride"):
        engine.optimise()


@pytest.mark.parametrize(
    ("scale", "expected_final"),
    [
        (opt.EOptTermScale.RAW, [2.0, 6.0]),
        (opt.EOptTermScale.NORMALISED, [4.0, 5.0]),
        (opt.EOptTermScale.WEIGHTED, [12.0, 2.5]),
    ],
)
def test_weighted_term_plots_show_the_requested_scale(
    scale: opt.EOptTermScale, expected_final: list[float]
) -> None:
    engine = build_engine()
    engine.history_stride = 1
    engine.objectives = opt.ObjWeighted(
        terms=(
            opt.ObjTerm(
                objective=opt.ObjSensorCost(unit_costs={"a": 1.0}),
                label="Inventory",
                normalisation=opt.ObjNormAffine(gain=2.0),
                weight=3.0,
            ),
            opt.ObjTerm(
                objective=opt.ObjSensorCost(unit_costs={"a": 3.0}),
                label="Installation",
                normalisation=opt.ObjNormAffine(gain=1.0, offset=-1.0),
                weight=0.5,
            ),
        )
    )
    result = engine.optimise()
    assert result.history is not None
    selected = result.history.runs[0].selected_step
    assert selected is not None
    assert (
        sum(term.weighted for term in selected.term_values)
        == result.objective_values.item()
    )

    figure, axes = opt.plot_opt_objective_terms(result, scale=scale)
    assert [ax.get_title() for ax in axes] == ["Inventory", "Installation"]
    final_values = [
        np.asarray(ax.lines[0].get_ydata(), dtype=np.float64)[-1] for ax in axes
    ]
    np.testing.assert_allclose(final_values, expected_final)
    plt.close(figure)


def test_move_order_is_retained_between_sparse_checkpoints() -> None:
    engine = build_engine()
    engine.history_stride = 10
    engine.optimiser = opt.OptGreedyForward(
        num_sensors=2, start=opt.OptStartLayout(sites={"a": (1,)})
    )
    result = engine.optimise()
    assert result.history is not None
    moves = result.history.runs[0].moves
    assert [(move.iteration, move.kind, move.site_index) for move in moves] == [
        (0, opt.EOptMoveKind.START, 1),
        (1, opt.EOptMoveKind.PLACED, 0),
    ]

    # Three installed sensors give two removals with only the endpoints saved.
    engine.sensor_arrays["a"].set_sensor_data(
        sens.SensorData(positions=engine.design_space.positions["a"])
    )
    engine.optimiser = opt.OptGreedyBackward(num_sensors=1)
    result = engine.optimise()
    assert result.history is not None
    run = result.history.runs[0]
    assert [step.iteration for step in run.steps] == [0, 2]
    removed = [move for move in run.moves if move.kind is opt.EOptMoveKind.REMOVED]
    assert [(move.iteration, move.site_index) for move in removed] == [(1, 0), (2, 1)]

    figure, (sensor_ax, candidates_ax) = opt.plot_opt_search_counts(result)
    np.testing.assert_array_equal(sensor_ax.lines[0].get_ydata(), [3, 1])
    np.testing.assert_array_equal(candidates_ax.lines[0].get_ydata(), [1, 6])
    plt.close(figure)
