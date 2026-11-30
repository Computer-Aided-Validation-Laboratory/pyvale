# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 The Computer Aided Validation Team
# ==============================================================================

"""Analytic losses and candidate counts for the greedy search strategies."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass

import numpy as np
import pytest

import pyvale.geomops as geom
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.sensorsim.enums import EExpSimKeys
from pyvale.verif.analyticsimdatafactory import scalar_linear_2d


@dataclass(slots=True)
class TableLoss(opt.IObjFunc):
    loss: Mapping[tuple[int, ...], float]

    def get_required_outputs(self) -> frozenset[EExpSimKeys]:
        return frozenset()

    def eval(
        self,
        *,
        sensor_data: Mapping[str, sens.SensorData],
        experiment_data: opt.ExperimentData,
        scenario_keys: tuple[str, ...],
    ) -> np.ndarray:
        positions = sensor_data["point"].positions
        assert positions is not None
        return np.array(self.loss[tuple(int(x) for x in positions[:, 0])])


@pytest.mark.parametrize("reject_sample", [False, True])
def test_stochastic_greedy_samples_sites_and_checks_all_their_angles(
    reject_sample: bool,
) -> None:
    evaluated: list[tuple[int, ...]] = []

    def score_layouts(
        layouts: Iterable[tuple[int, ...]],
    ) -> Iterator[opt.ScoredLayout | None]:
        for layout in layouts:
            evaluated.append(layout)
            candidate = layout[0]
            if reject_sample and candidate < 2:
                yield None
            else:
                yield opt.ScoredLayout(layout, float(-candidate))

    # Seed 42 chooses physical site 0 when drawing one of sites 0, 1 and 2.
    problem = opt.DiscreteSearchProblem(
        variants=(range(0, 2), range(2, 4), range(4, 6)),
        site_domains={"point": range(3)},
        inventories={"point": 1},
        inventory=1,
        num_candidates=6,
        installed_sites=(),
        installed_candidates=(),
        score_layouts=score_layouts,
    )
    search = opt.OptGreedyForward(
        num_sensors=1, candidates=opt.OptSampleSites(num_sites=1)
    )
    (result,) = search.search(problem, rng=np.random.default_rng(42))
    assert result.success
    assert result.layout is not None
    if reject_sample:
        assert evaluated == [(0,), (1,), (2,), (3,), (4,), (5,)]
        assert result.layout.sites == (5,)
    else:
        assert evaluated == [(0,), (1,)]
        assert result.layout.sites == (1,)


def test_multistart_ranks_finished_layouts_and_tracks_winning_run() -> None:
    sim, _ = scalar_linear_2d()
    sites = np.array([[1., 1., 0.], [2., 1., 0.], [3., 1., 0.], [4., 1., 0.]])
    data = sens.SensorData(positions=sites[:2])
    field = sens.FieldScalar(sim, "temperature", geom.EDim.TWOD)
    loss = TableLoss({
        (1,): 0, (2,): 1, (3,): 2, (4,): 3,
        (1, 2): 8, (1, 3): 5, (1, 4): 6,
        (2, 3): 1, (2, 4): 2, (3, 4): 3,
    })
    engine = opt.SensorOptEngine(
        progress=False,
        sensor_arrays={"point": sens.SensorsPoint(data, field)},
        design_space=opt.DesignSpace(
            positions={"point": sites},
            position_axes={"point": opt.EDesignAxis.DISC},
        ),
        objectives=(loss,),
        optimiser=opt.OptGreedyForward(num_sensors=2),
        history_stride=1,
        seed=42,
    )
    baseline = engine.optimise()
    np.testing.assert_array_equal(
        baseline.sensor_data["point"].positions, sites[[0, 2]]
    )
    np.testing.assert_array_equal(baseline.objective_values, [5])

    engine.optimiser = opt.OptGreedyForward(
        num_sensors=2, candidates=opt.OptSampleSites(num_sites=len(sites))
    )
    full_sample = engine.optimise()
    assert full_sample.history == baseline.history

    engine.optimiser = opt.OptMultiStart(
        optimiser=opt.OptGreedyForward(num_sensors=2),
        starts=(
            opt.OptStartLayout(sites={"point": (1,)}),
            opt.OptStartLayout(sites={"point": (0,)}),
        ),
    )
    multi = engine.optimise()
    assert multi.success and multi.num_start_layouts == 2 and multi.num_iterations == 2
    np.testing.assert_array_equal(multi.sensor_data["point"].positions, sites[[1, 2]])
    np.testing.assert_array_equal(multi.objective_values, [1])
    assert multi.history is not None and multi.history.selected_run_index == 0
    assert len(multi.history.runs) == 2
    for run, start in zip(multi.history.runs, (1, 0), strict=True):
        assert run.num_start_layouts == 1
        assert [step.num_considered for step in run.steps] == [1, 4]
        assert run.moves[0].site_index == start
        assert run.moves[0].kind is opt.EOptMoveKind.START


def test_seeded_multistart_stochastic_preserves_parallel_results() -> None:
    sim, _ = scalar_linear_2d()
    sites = np.column_stack((np.arange(1., 9.), np.ones(8), np.zeros(8)))
    field = sens.FieldScalar(sim, "temperature", geom.EDim.TWOD)
    array = sens.SensorsPoint(sens.SensorData(positions=sites[:3]), field)
    array.set_error_chain([sens.ErrRandGen(sens.GenNormal())])
    engine = opt.SensorOptEngine(
        progress=False,
        sensor_arrays={"point": array},
        design_space=opt.DesignSpace(
            positions={"point": sites},
            position_axes={"point": opt.EDesignAxis.DISC},
        ),
        objectives=(
            opt.ObjSpec(
                objective=opt.ObjMeasErr(sensor_keys=("point",)),
                eval_strat=opt.EvalStrat(
                    reductions=(opt.EvalMean(axis=opt.EEvalAxis.VIRTUAL_EXP),)
                ),
            ),
        ),
        optimiser=opt.OptMultiStart(
            optimiser=opt.OptGreedyForward(
                num_sensors=3, candidates=opt.OptSampleSites(num_sites=2)
            ),
            starts=opt.OptStartRandom(counts={"point": 1}, num_layouts=3),
        ),
        seed=24,
        history_stride=1,
        num_virtual_exps=3,
    )
    serial = engine.optimise()
    engine.workers = 2
    parallel = engine.optimise()
    assert serial.success and parallel.success
    assert serial.num_start_layouts == parallel.num_start_layouts == 3
    assert serial.num_iterations == parallel.num_iterations == 6
    np.testing.assert_array_equal(serial.objective_values, parallel.objective_values)
    np.testing.assert_array_equal(
        serial.sensor_data["point"].positions, parallel.sensor_data["point"].positions
    )
    assert serial.history is not None and serial.history == parallel.history
    for run in serial.history.runs:
        assert [step.num_considered for step in run.steps] == [1, 3, 5]
