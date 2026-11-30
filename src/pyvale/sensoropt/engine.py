# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Evaluate discrete placements on engine-owned sensor arrays."""

from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import partial
from hashlib import blake2b
from itertools import groupby, product
from math import prod
from multiprocessing.pool import Pool
from numbers import Integral

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

from pyvale.dataio.simdata import SimData
from pyvale.geomops import EDim
from pyvale.sensoropt.constraintout import ConstrainObjVal
from pyvale.sensoropt.designspace import DesignSpace, EDesignAxis, IConstrainOut
from pyvale.sensoropt.evalstrat import ESampling, ISimSampler
from pyvale.sensoropt.history import (
    EOptMoveKind,
    OptHistory,
    OptHistoryMove,
    OptHistoryRun,
    OptTermValue,
    _HistoryRecorder,
)
from pyvale.sensoropt.objective import (
    IObjFunc,
    ObjFieldRecon,
    ObjSignal,
    ObjSignalPeakAbs,
    ObjSignalRMS,
    ObjSpec,
    ObjTerm,
    ObjWeighted,
)
from pyvale.sensoropt.optimiser import (
    EOptStopCond,
    Layout,
    OptDiscrete,
    OptExchange,
    OptExhaustive,
    OptFixedLayout,
    OptGreedyBackward,
    OptGreedyForward,
    OptStartExhaustive,
    OptStartLayout,
    _enumerate_starts,
    _sample_starts,
    _ScoredLayout,
    _search_backward,
    _search_exchange,
    _search_exhaustive,
    _search_forward,
    _SearchResult,
    _select_best_layout,
)
from pyvale.sensoropt.sampletimes import _validate_sample_times
from pyvale.sensoropt.simscenario import _prepare_objective
from pyvale.sensorsim.enums import EExpSimKeys
from pyvale.sensorsim.experimentsimulator import (
    ExperimentSimulator,
    _map_balanced,
    _validate_workers,
)
from pyvale.sensorsim.field import _build_scenario_sampler
from pyvale.sensorsim.fieldtensor import FieldTensor
from pyvale.sensorsim.fieldtransform import validate_rotation_planar_2d
from pyvale.sensorsim.fieldvector import FieldVector
from pyvale.sensorsim.sensorarray import ISensorArray, copy_sensor_array
from pyvale.sensorsim.sensordata import SensorData

_NOMINAL_SCENARIO = "nominal"


@dataclass(slots=True)
class OptResult:
    """Best layout found and the reason the optimiser stopped.

    Objective values contain the single score used for search. An empty layout
    and score mean no feasible candidate was evaluated. Success means the layout
    met the requested count or objective target. An iteration-limited exchange or
    exhaustive search can return a feasible layout with success and an incomplete
    search reported by the stop condition.

    num_start_layouts counts layouts considered before greedy additions,
    including rejected layouts. num_iterations counts the subsequent rounds.
    Counts are summed across sampling schedules. A fixed-layout search counts
    each evaluated orientation assignment once.
    """

    sensor_data: dict[str, SensorData]
    objective_values: npt.NDArray[np.float64]
    stop_condition: EOptStopCond
    num_iterations: int
    success: bool
    num_start_layouts: int = 0
    history: OptHistory | None = None


@dataclass(slots=True, kw_only=True)
class SensorOptEngine:
    """Optimise named arrays over discrete sites in already-bound fields.

    Each array's configured count is its inventory limit. Backward and exchange
    start at the configured positions. Each candidate gets one scalar score and
    virtual experiments for each simulation scenario. Unselected arrays are omitted.
    Each schedule combination gets a separate search and its own optimiser
    iteration limit, if specified. Sensors can select orientations independently.
    Set workers to evaluate equal batches of candidate layouts in parallel.
    Arrays, output constraints and objectives used by workers must be picklable.
    """

    sensor_arrays: Mapping[str, ISensorArray]
    design_space: DesignSpace
    objectives: tuple[IObjFunc | ObjSpec, ...] | ObjWeighted
    optimiser: OptDiscrete
    seed: int | None = None
    sim_scenarios: Mapping[str, SimData] | ISimSampler | None = None
    num_virtual_exps: int = 1
    sampling: ESampling = ESampling.NESTED
    history_stride: int | None = None
    workers: int | None = None

    def optimise(self) -> OptResult:
        """Search the configured design space without mutating any supplied array."""
        _validate_workers(self.workers)
        if self.workers is None or self.workers == 1:
            return self._optimise(None)
        with Pool(int(self.workers)) as pool:
            return self._optimise(pool)

    def _optimise(self, pool: Pool | None) -> OptResult:
        if not self.sensor_arrays:
            raise ValueError("Supply at least one sensor array.")
        if self.history_stride is not None and not _is_integer(
            self.history_stride, minimum=1
        ):
            raise ValueError("history_stride must be a positive integer.")
        # Position, time and angle domains
        optimiser = self.optimiser
        fixed_layout = isinstance(optimiser, OptFixedLayout)
        if not fixed_layout:
            if self.design_space.positions.keys() != self.sensor_arrays.keys():
                raise ValueError(
                    "Position domains must match the supplied sensor arrays."
                )
            if self.design_space.position_axes != dict.fromkeys(
                self.sensor_arrays, EDesignAxis.DISC
            ):
                raise ValueError("This engine requires discrete position domains.")

        time_domains: dict[str, tuple[npt.NDArray[np.float64], ...]] = {}
        for key, schedules in self.design_space.sample_times.items():
            if key not in self.sensor_arrays or not schedules:
                raise ValueError(f"Invalid sampling schedule domain for {key!r}.")
            time_domains[key] = tuple(
                _validate_sample_times(times) for times in schedules
            )
        time_search_keys = frozenset(time_domains)
        site_frames = self.design_space.site_frames
        if not site_frames.keys() <= self.sensor_arrays.keys():
            raise ValueError("Site frames must refer to supplied sensor arrays.")
        angle_domains: dict[str, tuple[Rotation, ...]] = {}
        for key, candidates in self.design_space.angles.items():
            rotations = (candidates,) if isinstance(candidates, Rotation) else candidates
            if key not in self.sensor_arrays or not rotations:
                raise ValueError(f"Invalid angle domain for {key!r}.")
            field = self.sensor_arrays[key].get_field()
            for rotation in rotations:
                if not isinstance(rotation, Rotation) or not rotation.single:
                    raise ValueError(
                        f"Each angle candidate for {key!r} must be a single Rotation."
                    )
                matrix = rotation.as_matrix()
                if not np.all(np.isfinite(matrix)):
                    raise ValueError(f"Angle candidates for {key!r} must be finite.")
                if key in site_frames or (
                    isinstance(field, (FieldVector, FieldTensor))
                    and field.get_spatial_dims() is EDim.TWOD
                ):
                    validate_rotation_planar_2d(matrix)
            angle_domains[key] = rotations

        nominal_data: dict[str, SensorData] = {}
        inventories: dict[str, int] = {}
        array_sites: list[npt.NDArray[np.float64]] = []
        site_domains: dict[str, range] = {}
        site_keys: list[str] = []
        installed_sites: list[int] = []
        available_count = 0

        for key, array in self.sensor_arrays.items():
            data = array.get_sensor_data()
            positions = data.positions
            if (
                positions is None
                or positions.ndim != 2
                or positions.shape[1] != 3
                or len(positions) == 0
                or not np.all(np.isfinite(positions))
            ):
                raise ValueError(f"Array {key!r} needs finite nominal XYZ positions.")

            if fixed_layout:
                sites = positions
                installed_sites.extend(
                    range(len(site_keys), len(site_keys) + len(sites))
                )
            else:
                sites = np.asarray(self.design_space.positions[key], dtype=np.float64)
                if (
                    sites.ndim != 2
                    or sites.shape[1] != 3
                    or not np.all(np.isfinite(sites))
                ):
                    raise ValueError(
                        f"Candidate sites for {key!r} need finite XYZ rows."
                    )
                if len(sites) == 0 or len(np.unique(sites, axis=0)) != len(sites):
                    raise ValueError(
                        f"The position domain for {key!r} needs unique sites."
                    )
            if (
                not fixed_layout
                and key not in angle_domains
                and key not in site_frames
                and data.angles is not None
                and len(data.angles) != 1
            ):
                raise ValueError(
                    "Discrete placement requires a shared rotation per array."
                )

            if key in site_frames:
                frames = site_frames[key]
                if len(frames) != len(sites):
                    raise ValueError(f"Site frames for {key!r} must match its site count.")
                field = array.get_field()
                for frame in frames:
                    if not isinstance(frame, Rotation) or not frame.single:
                        raise ValueError("Each site frame must be a single Rotation.")
                    matrix = frame.as_matrix()
                    if not np.all(np.isfinite(matrix)):
                        raise ValueError("Site frames must contain finite rotations.")
                    if isinstance(field, (FieldVector, FieldTensor)) and (
                        field.get_spatial_dims() is EDim.TWOD
                    ):
                        validate_rotation_planar_2d(matrix)

            if isinstance(optimiser, (OptGreedyBackward, OptExchange)):
                site_indices = {
                    tuple(position): index for index, position in enumerate(sites)
                }
                array_installed: set[int] = set()

                for position in positions:
                    site_index = site_indices.get(tuple(position))
                    if site_index is None or site_index in array_installed:
                        raise ValueError(
                            f"Installed positions for {key!r} must match "
                            "distinct sites."
                        )
                    array_installed.add(site_index)

                installed_sites.extend(
                    len(site_keys) + index for index in array_installed
                )

            nominal_data[key] = data
            inventories[key] = len(positions)
            available_count += min(len(sites), len(positions))
            site_domains[key] = range(len(site_keys), len(site_keys) + len(sites))
            site_keys.extend([key] * len(sites))
            array_sites.append(sites)

        all_sites = np.concatenate(array_sites)
        initial_sites: Layout = tuple(sorted(installed_sites))
        variants: list[range] = []
        candidate_stops: list[int] = []
        num_candidates = 0
        for key in site_keys:
            stop = num_candidates + len(angle_domains.get(key, (None,)))
            variants.append(range(num_candidates, stop))
            candidate_stops.append(stop)
            num_candidates = stop

        def get_candidate_site(index: int) -> int:
            return bisect_right(candidate_stops, index)

        def get_candidate_rotation(site: int, index: int) -> Rotation | None:
            key = site_keys[site]
            angles = angle_domains.get(key)
            local = None if angles is None else angles[index - variants[site].start]
            frames = site_frames.get(key)
            if frames is None:
                return local
            frame = frames[site - site_domains[key].start]
            return frame if local is None else frame * local

        def orient_layout(sites: Layout) -> Iterable[Layout]:
            return product(*(variants[site] for site in sites))

        if isinstance(optimiser, (OptExchange, OptExhaustive)):
            limit = optimiser.max_iterations
            if (limit is not None or isinstance(optimiser, OptExchange)) and (
                not _is_integer(limit, minimum=1)
            ):
                raise ValueError("max_iterations must be a positive integer.")
        if self.seed is not None and not _is_integer(self.seed, minimum=0):
            raise ValueError("seed must be a nonnegative integer.")

        if isinstance(optimiser, OptGreedyForward):
            if (optimiser.num_sensors is None) == (optimiser.target_objective is None):
                raise ValueError(
                    "Specify exactly one of num_sensors and target_objective."
                )
            max_sensors = optimiser.max_sensors
            if max_sensors is not None:
                if optimiser.target_objective is None:
                    raise ValueError("max_sensors requires target_objective.")
                if (
                    not _is_integer(max_sensors, minimum=1)
                    or max_sensors > available_count
                ):
                    raise ValueError("max_sensors must be within the available count.")
        if (
            isinstance(optimiser, OptExhaustive)
            and optimiser.num_sensors is None
            and optimiser.target_objective is None
        ):
            raise ValueError("Specify num_sensors or target_objective.")
        if isinstance(optimiser, (OptGreedyForward, OptExhaustive)):
            target = optimiser.target_objective
            if target is not None and not np.isfinite(target):
                raise ValueError("target_objective must be finite.")
        if not isinstance(optimiser, (OptExchange, OptFixedLayout)):
            count = optimiser.num_sensors
            if isinstance(optimiser, OptGreedyBackward) and count is None:
                raise ValueError("This optimiser requires num_sensors.")
            if isinstance(count, range):
                if count.step != 1 or count.start >= count.stop:
                    raise ValueError(
                        "num_sensors must be a nonempty range with step 1."
                    )
                if count.start < 1 or count.stop - 1 > available_count:
                    raise ValueError(
                        "num_sensors must be within the inventory and site count."
                    )
            elif count is not None:
                if not _is_integer(count, minimum=1):
                    raise ValueError("num_sensors must be a positive integer.")
                if count > available_count:
                    raise ValueError(
                        "num_sensors must be within the inventory and site count."
                    )

        # Objectives and shared simulation outputs
        if isinstance(self.objectives, ObjWeighted):
            terms = self.objectives.terms
            if any(not np.isfinite(term.weight) or term.weight < 0 for term in terms):
                raise ValueError("Objective weights must be finite and nonnegative.")
            terms = tuple(term for term in terms if term.weight > 0)
            if not terms:
                raise ValueError("A weighted objective requires a positive weight.")
        else:
            if len(self.objectives) != 1:
                raise ValueError("Supply one objective or an ObjWeighted combination.")
            terms = (ObjTerm(objective=self.objectives[0]),)

        if not _is_integer(self.num_virtual_exps, minimum=1):
            raise ValueError("num_virtual_exps must be a positive integer.")
        if not isinstance(self.sampling, ESampling):
            raise TypeError("sampling must be an ESampling member.")
        if self.sampling is ESampling.PAIRED and self.num_virtual_exps != 1:
            raise ValueError("PAIRED sampling requires num_virtual_exps=1.")

        sim_scenarios: dict[str, SimData] = {}
        physics_seed = np.random.SeedSequence(self.seed)
        physics_rng_seed, measurement_sequence = physics_seed.spawn(2)
        measurement_seed = int(measurement_sequence.generate_state(1, dtype=np.uint64)[0])
        source = self.sim_scenarios

        if isinstance(source, ISimSampler):
            count = source.num_sim_scenarios
            if not _is_integer(count, minimum=1):
                raise ValueError("A sampler requires a positive num_sim_scenarios.")
            rng = np.random.default_rng(physics_rng_seed)
            cases = source.sample(rng=rng)
            if len(cases) != count or not all(
                isinstance(case, SimData) for case in cases
            ):
                raise ValueError(
                    "The sampler must return num_sim_scenarios SimData cases."
                )
            keys = (f"sample_{index}" for index in range(count))
            sim_scenarios = dict(zip(keys, cases, strict=True))
        elif source is not None:
            if not source:
                raise ValueError("Supply at least one named simulation scenario.")

            sim_scenarios = dict(source)

        scenario_keys = tuple(sim_scenarios) or (_NOMINAL_SCENARIO,)
        objective_specs = tuple(
            term.objective if isinstance(term.objective, ObjSpec) else None
            for term in terms
        )
        objectives = tuple(
            term.objective.objective
            if isinstance(term.objective, ObjSpec)
            else term.objective
            for term in terms
        )
        empty_score_keys: list[tuple[str, ...]] = []

        for term, objective in zip(terms, objectives, strict=True):
            if term.empty_score is None:
                empty_score_keys.append(())
                continue
            if not np.isfinite(term.empty_score):
                raise ValueError("empty_score must be finite.")
            keys = term.sensor_keys
            if keys is None and isinstance(
                objective,
                (ObjFieldRecon, ObjSignal, ObjSignalPeakAbs, ObjSignalRMS),
            ):
                keys = objective.sensor_keys
            if not keys or not self.sensor_arrays.keys() >= set(keys):
                raise ValueError("empty_score requires valid input sensor keys.")
            empty_score_keys.append(keys)

        required_outputs = frozenset().union(
            *(objective.get_required_outputs() for objective in objectives),
            *(
                constraint.get_required_outputs()
                for constraint in self.design_space.output_constraints
            ),
        )

        scenario_arrays: dict[str, dict[str, ISensorArray]] = {}
        if required_outputs:
            for scenario_key in scenario_keys:
                arrays: dict[str, ISensorArray] = {}

                for key, array in self.sensor_arrays.items():
                    sampler = None
                    if scenario_key in sim_scenarios:
                        field = array.get_field()
                        sampler = _build_scenario_sampler(
                            sim_scenarios[scenario_key], field
                        )

                    arrays[key] = copy_sensor_array(array, sampler=sampler)

                scenario_arrays[scenario_key] = arrays

        history_runs: list[OptHistoryRun] = []

        # Spatial search for one combination of schedules and angles
        def search_configuration(
            scheduled_data: Mapping[str, SensorData],
            resolved_objectives: tuple[IObjFunc, ...],
            output_constraints: tuple[IConstrainOut, ...],
            chosen_times: dict[str, npt.NDArray[np.float64]],
        ) -> OptResult:
            recorder = (
                None if self.history_stride is None
                else _HistoryRecorder(stride=self.history_stride, steps=[])
            )

            moves: list[OptHistoryMove] = []
            previous_candidates: dict[int, int] = {}
            best_orientations: dict[Layout, _ScoredLayout] = {}
            initial_candidates: Layout = ()
            tracks_moves = isinstance(
                optimiser, (OptGreedyForward, OptGreedyBackward, OptExchange)
            )

            def record_step(iteration: int, layout: _ScoredLayout | None) -> None:
                assert recorder is not None
                step = recorder.record_step(
                    iteration,
                    None if layout is None else layout.objective,
                    None if layout is None else len(layout.sites),
                    () if layout is None else layout.term_values,
                )
                if layout is not None and layout.history_step is None:
                    layout.history_step = step
                if not tracks_moves or (iteration > 0 and layout is None):
                    return

                if layout is None:
                    candidates = initial_candidates
                elif isinstance(optimiser, OptGreedyBackward):
                    candidates = best_orientations[layout.sites].sites
                else:
                    candidates = layout.sites
                current = {get_candidate_site(index): index for index in candidates}

                for site in sorted(previous_candidates.keys() | current.keys()):
                    if site not in current:
                        kind = EOptMoveKind.REMOVED
                    elif site not in previous_candidates:
                        kind = EOptMoveKind.START if iteration == 0 else EOptMoveKind.PLACED
                    elif current[site] != previous_candidates[site]:
                        kind = EOptMoveKind.ROTATED
                    else:
                        continue
                    key = site_keys[site]
                    x, y, z = all_sites[site]
                    moves.append(
                        OptHistoryMove(
                            iteration, kind, key, site - site_domains[key].start,
                            (float(x), float(y), float(z)),
                        )
                    )
                previous_candidates.clear()
                previous_candidates.update(current)

            observe = None if recorder is None else record_step

            def decode_layout(layout: Layout) -> dict[str, SensorData]:
                by_array: dict[str, list[int]] = {}
                for candidate in layout:
                    site = get_candidate_site(candidate)
                    by_array.setdefault(site_keys[site], []).append(candidate)

                layout_data: dict[str, SensorData] = {}
                for key, candidates in by_array.items():
                    site_indices = [get_candidate_site(index) for index in candidates]
                    positions = all_sites[site_indices]
                    data = scheduled_data[key]
                    rotations = data.angles
                    if key in angle_domains or key in site_frames:
                        if key not in site_frames and len(angle_domains[key]) == 1:
                            rotations = angle_domains[key]
                        else:
                            chosen: list[Rotation] = []
                            for index in candidates:
                                rotation = get_candidate_rotation(get_candidate_site(index), index)
                                assert rotation is not None
                                chosen.append(rotation)
                            rotations = tuple(chosen)
                    layout_data[key] = replace(data, positions=positions, angles=rotations)
                return layout_data

            def prepare_layout(
                layout: Layout,
            ) -> tuple[Layout, dict[str, SensorData]] | None:
                if len({get_candidate_site(index) for index in layout}) != len(layout):
                    return None
                sensor_data = decode_layout(layout)

                for key, data in sensor_data.items():
                    assert data.positions is not None
                    if len(data.positions) > inventories[key]:
                        return None

                for constraint in self.design_space.input_constraints:
                    residuals = constraint.eval(sensor_data)
                    if not np.all(np.isfinite(residuals)):
                        raise ValueError("Input constraint residuals must be finite.")
                    if np.any(residuals > 0):
                        return None

                return layout, sensor_data

            context = _ScoreContext(
                scenario_arrays, self.num_virtual_exps, required_outputs,
                measurement_seed, output_constraints, scenario_keys, terms,
                empty_score_keys, resolved_objectives, objective_specs,
                recorder is not None,
            )
            evaluate = partial(_score_candidate, context=context)

            def score_layouts(
                layouts: Iterable[Layout],
            ) -> Iterator[_ScoredLayout | None]:
                prepared = map(prepare_layout, layouts)
                if pool is None:
                    for candidate in prepared:
                        score = None if candidate is None else evaluate(candidate)
                        record_score(candidate, score)
                        yield score
                    return

                assert self.workers is not None
                batch = tuple(prepared)
                valid = [candidate for candidate in batch if candidate is not None]
                scored = (
                    map(evaluate, valid)
                    if len(valid) < 2
                    else _map_balanced(pool, self.workers, evaluate, valid)
                )
                for candidate in batch:
                    score = None if candidate is None else next(scored)
                    record_score(candidate, score)
                    yield score

            def record_score(
                candidate: tuple[Layout, dict[str, SensorData]] | None,
                score: _ScoredLayout | None,
            ) -> None:
                if recorder is None:
                    return
                recorder.num_considered += 1
                if candidate is None:
                    recorder.num_input_rejected += 1
                elif score is None:
                    recorder.num_output_rejected += 1
                else:
                    recorder.record_score(score.objective)

            num_start_layouts = 0

            if isinstance(optimiser, OptGreedyForward):
                start = optimiser.start
                best_start: _ScoredLayout | None = None

                if start is not None:
                    starts: Iterable[Layout]
                    if isinstance(start, OptStartLayout):
                        counts = {
                            key: len(indices) for key, indices in start.sites.items()
                        }
                    else:
                        counts = start.counts
                    count_limit = optimiser.num_sensors or optimiser.max_sensors
                    domains = _get_start_domains(
                        counts, site_domains, inventories, count_limit
                    )

                    if isinstance(start, OptStartLayout):
                        indices: list[int] = []
                        for key, local_sites in start.sites.items():
                            domain = site_domains[key]
                            if any(
                                not _is_integer(site, minimum=0) or site >= len(domain)
                                for site in local_sites
                            ) or len(set(local_sites)) != len(local_sites):
                                raise ValueError(
                                    f"Invalid or duplicate starting sites for {key!r}."
                                )
                            indices.extend(domain[int(site)] for site in local_sites)
                        starts = orient_layout(tuple(sorted(indices)))
                    elif isinstance(start, OptStartExhaustive):
                        starts = (
                            layout
                            for sites in _enumerate_starts(domains)
                            for layout in orient_layout(sites)
                        )
                    else:
                        if not _is_integer(start.num_layouts, minimum=1):
                            raise ValueError("num_layouts must be a positive integer.")
                        random_seed = None if self.seed is None else int(self.seed)
                        starts = _sample_starts(
                            domains, int(start.num_layouts), random_seed, variants=variants
                        )

                    for candidate in score_layouts(starts):
                        num_start_layouts += 1
                        if candidate is not None and (
                            best_start is None or candidate.objective < best_start.objective
                        ):
                            best_start = candidate

                if start is not None and best_start is None:
                    if (
                        isinstance(start, OptStartLayout)
                        and not time_domains
                        and not angle_domains
                    ):
                        raise ValueError("The starting layout violates constraints.")
                    if observe is not None:
                        observe(0, None)
                    search = _SearchResult(
                        None, EOptStopCond.NO_FEASIBLE_START, 0, False
                    )
                else:
                    search = _search_forward(
                        optimiser,
                        num_sites=num_candidates,
                        inventory=available_count,
                        score_layouts=score_layouts,
                        start=best_start,
                        observe=observe,
                    )
            elif isinstance(optimiser, OptGreedyBackward):
                initial_candidates = tuple(variants[site][0] for site in initial_sites)

                def score_sites(
                    layouts: Iterable[Layout],
                ) -> Iterator[_ScoredLayout | None]:
                    sites_by_move = tuple(layouts)
                    oriented = (
                        layout
                        for sites in sites_by_move
                        for layout in orient_layout(sites)
                    )
                    move_keys = (
                        sites
                        for sites in sites_by_move
                        for _ in range(prod(len(variants[site]) for site in sites))
                    )
                    scored = zip(move_keys, score_layouts(oriented), strict=True)
                    for sites, group in groupby(scored, key=lambda item: item[0]):
                        best = _select_best_layout(candidate for _, candidate in group)
                        if best is None:
                            yield None
                        else:
                            best_orientations[sites] = best
                            yield replace(best, sites=sites)

                search = _search_backward(
                    optimiser, initial_sites=initial_sites, score_layouts=score_sites,
                    observe=observe,
                )
                if search.layout is not None:
                    oriented = best_orientations[search.layout.sites]
                    oriented.history_step = search.layout.history_step
                    search = replace(search, layout=oriented)
            elif isinstance(optimiser, OptExchange):
                # Start at the configured orientation when it is in the domain.
                installed_candidates: list[int] = []
                for site in initial_sites:
                    key = site_keys[site]
                    angles = scheduled_data[key].angles
                    candidates = variants[site]
                    initial = candidates[0]
                    if angles and len(candidates) > 1:
                        nominal = angles[0]
                        if len(angles) > 1:
                            positions = scheduled_data[key].positions
                            assert positions is not None
                            matches = np.all(positions == all_sites[site], axis=1)
                            nominal = angles[int(np.flatnonzero(matches)[0])]
                        for candidate in candidates:
                            rotation = get_candidate_rotation(site, candidate)
                            assert rotation is not None
                            if (nominal.inv() * rotation).magnitude() < 1e-8:
                                initial = candidate
                                break
                    installed_candidates.append(initial)
                initial_candidates = tuple(installed_candidates)

                search = _search_exchange(
                    optimiser,
                    initial_sites=initial_candidates,
                    num_sites=num_candidates,
                    score_layouts=score_layouts,
                    observe=observe,
                )
            elif isinstance(optimiser, OptFixedLayout):
                selected: _ScoredLayout | None = None
                count = 0
                for count, candidate in enumerate(
                    score_layouts(orient_layout(initial_sites)), start=1
                ):
                    if observe is not None:
                        observe(count, candidate)
                    if candidate is not None and (
                        selected is None or candidate.objective < selected.objective
                    ):
                        selected = candidate
                search = _SearchResult(
                    selected, EOptStopCond.SEARCH_EXHAUSTED, count, selected is not None
                )
            else:
                search = _search_exhaustive(
                    optimiser,
                    num_sites=len(all_sites),
                    inventory=available_count,
                    score_layouts=score_layouts,
                    variants=variants,
                    observe=observe,
                )

            selected_data: dict[str, SensorData] = {}
            objective_values = np.empty(0, dtype=np.float64)

            if search.layout is not None:
                selected_data = decode_layout(search.layout.sites)
                objective_values = np.array([search.layout.objective], dtype=np.float64)

            if recorder is not None:
                selected_step = None if search.layout is None else search.layout.history_step
                history_runs.append(
                    recorder.finish(
                        selected_step,
                        {key: times.copy() for key, times in chosen_times.items()},
                        num_start_layouts,
                        tuple(moves),
                    )
                )

            return OptResult(
                sensor_data=selected_data,
                objective_values=objective_values,
                stop_condition=search.stop_condition,
                num_iterations=search.num_iterations,
                success=search.success,
                num_start_layouts=num_start_layouts,
            )

        # Compare the best layouts across schedules and angles
        constraints = self.design_space.output_constraints
        objectives_to_prepare = list(objectives)

        for constraint in constraints:
            if isinstance(constraint, ConstrainObjVal):
                objectives_to_prepare.append(constraint.objective)

        stops_on_target = (
            isinstance(optimiser, (OptGreedyForward, OptExhaustive))
            and optimiser.target_objective is not None
        )

        selected_result: OptResult | None = None
        selected_run_index: int | None = None
        num_iterations = 0
        num_start_layouts = 0

        for schedules in product(*time_domains.values()):
            chosen_times = dict(zip(time_domains, schedules, strict=True))
            scheduled_data = {
                key: replace(
                    data, sample_times=chosen_times.get(key, data.sample_times)
                )
                for key, data in nominal_data.items()
            }
            schedule_in_window = True

            for key, times in chosen_times.items():
                if sim_scenarios:
                    native_grids = tuple(case.time for case in sim_scenarios.values())
                else:
                    field = self.sensor_arrays[key].get_field()
                    native_grids = (field.get_time_steps(),)

                for native_times in native_grids:
                    if native_times is None:
                        continue

                    if times[0] < native_times[0] or times[-1] > native_times[-1]:
                        schedule_in_window = False
                        break

                if not schedule_in_window:
                    break

            if not schedule_in_window:
                continue

            prepared: list[IObjFunc] = []

            for objective in objectives_to_prepare:
                outcome = _prepare_objective(
                    objective,
                    sim_scenarios=sim_scenarios,
                    sensor_arrays=self.sensor_arrays,
                    nominal_data=scheduled_data,
                    nominal_key=_NOMINAL_SCENARIO,
                    time_search_keys=time_search_keys,
                )

                if isinstance(outcome, str):
                    if not time_domains:
                        raise ValueError(outcome)
                    break

                prepared.append(outcome)

            if len(prepared) != len(objectives_to_prepare):
                continue

            resolved = tuple(prepared[: len(objectives)])
            constraint_objectives = iter(prepared[len(objectives) :])
            output_constraints: list[IConstrainOut] = []

            for constraint in constraints:
                if isinstance(constraint, ConstrainObjVal):
                    constraint = replace(
                        constraint, objective=next(constraint_objectives)
                    )

                output_constraints.append(constraint)

            candidate = search_configuration(
                scheduled_data, resolved, tuple(output_constraints), chosen_times
            )
            num_iterations += candidate.num_iterations
            num_start_layouts += candidate.num_start_layouts

            if selected_result is None or _prefer_schedule(
                candidate,
                selected_result,
                target_mode=stops_on_target,
            ):
                selected_result = candidate
                if history_runs and candidate.objective_values.size:
                    selected_run_index = len(history_runs) - 1
                else:
                    selected_run_index = None

        history = (
            None if self.history_stride is None
            else OptHistory(
                tuple(history_runs),
                selected_run_index,
                tuple(
                    term.label or type(objective).__name__
                    for term, objective in zip(terms, objectives, strict=True)
                ),
            )
        )
        if selected_result is None:
            return OptResult(
                sensor_data={},
                objective_values=np.empty(0, dtype=np.float64),
                stop_condition=EOptStopCond.NO_FEASIBLE_MOVE,
                num_iterations=0,
                success=False,
                history=history,
            )

        return replace(
            selected_result,
            num_iterations=num_iterations,
            num_start_layouts=num_start_layouts,
            history=history,
        )


def _prefer_schedule(
    candidate: OptResult, current: OptResult, *, target_mode: bool
) -> bool:
    if candidate.success != current.success:
        return candidate.success
    if candidate.success and target_mode:
        candidate_count = sum(
            len(data.positions)
            for data in candidate.sensor_data.values()
            if data.positions is not None
        )
        current_count = sum(
            len(data.positions)
            for data in current.sensor_data.values()
            if data.positions is not None
        )
        if candidate_count != current_count:
            return candidate_count < current_count
    return bool(candidate.objective_values.size) and (
        not current.objective_values.size
        or candidate.objective_values[0] < current.objective_values[0]
    )


def _get_start_domains(
    counts: Mapping[str, int],
    site_domains: Mapping[str, range],
    inventories: Mapping[str, int],
    count_limit: int | None,
) -> tuple[tuple[range, int], ...]:
    for key, count in counts.items():
        if key not in site_domains:
            raise ValueError(f"Unknown starting sensor array {key!r}.")
        if not _is_integer(count, minimum=0) or count > min(
            len(site_domains[key]), inventories[key]
        ):
            raise ValueError(f"Invalid starting count for {key!r}.")
    total = sum(int(count) for count in counts.values())
    if total == 0 or (count_limit is not None and total > count_limit):
        raise ValueError(
            "A start must select at least one sensor within the count limit."
        )
    return tuple(
        (domain, int(counts[key]))
        for key, domain in site_domains.items()
        if counts.get(key)
    )


def _is_integer(value: object, *, minimum: int) -> bool:
    return (
        isinstance(value, Integral)
        and not isinstance(value, bool)
        and int(value) >= minimum
    )


@dataclass(slots=True)
class _ScoreContext:
    scenario_arrays: Mapping[str, Mapping[str, ISensorArray]]
    num_virtual_exps: int
    required_outputs: frozenset[EExpSimKeys]
    measurement_seed: int
    output_constraints: tuple[IConstrainOut, ...]
    scenario_keys: tuple[str, ...]
    terms: tuple[ObjTerm, ...]
    empty_score_keys: list[tuple[str, ...]]
    resolved_objectives: tuple[IObjFunc, ...]
    objective_specs: tuple[ObjSpec | None, ...]
    track_terms: bool


def _score_candidate(
    candidate: tuple[Layout, dict[str, SensorData]],
    *,
    context: _ScoreContext,
) -> _ScoredLayout | None:
    layout, sensor_data = candidate
    digest = blake2b(digest_size=16)
    for key, data in sorted(sensor_data.items()):
        encoded_key = key.encode()
        digest.update(len(encoded_key).to_bytes(8, "little"))
        digest.update(encoded_key)
        assert data.positions is not None
        digest.update(len(data.positions).to_bytes(8, "little"))
        digest.update(np.asarray(data.positions, dtype="<f8").tobytes())
        for values in (
            data.sample_times,
            None if data.angles is None else np.array(
                [rotation.as_matrix() for rotation in data.angles]
            ),
        ):
            count = 0 if values is None else len(values)
            digest.update(count.to_bytes(8, "little"))
            if values is not None:
                digest.update(np.asarray(values, dtype="<f8").tobytes())
    candidate_key = tuple(
        int(word) for word in np.frombuffer(digest.digest(), dtype="<u4")
    )

    experiment_data = ExperimentSimulator.collect_virtual_exps(
        scenario_arrays=context.scenario_arrays,
        sensor_data=sensor_data,
        num_virtual_exps=context.num_virtual_exps,
        required_outputs=context.required_outputs,
        seed=context.measurement_seed,
        candidate_key=candidate_key,
    )

    for constraint in context.output_constraints:
        residuals = constraint.eval(
            sensor_data=sensor_data,
            experiment_data=experiment_data,
            scenario_keys=context.scenario_keys,
        )
        if not np.all(np.isfinite(residuals)):
            raise ValueError("Output constraint residuals must be finite.")
        if np.any(residuals > 0):
            return None

    score = 0.0
    term_values: list[OptTermValue] | None = [] if context.track_terms else None

    for term, keys, objective, spec in zip(
        context.terms,
        context.empty_score_keys,
        context.resolved_objectives,
        context.objective_specs,
        strict=True,
    ):
        if term.empty_score is not None and not any(
            key in sensor_data for key in keys
        ):
            value = term.empty_score
        else:
            values = objective.eval(
                sensor_data=sensor_data,
                experiment_data=experiment_data,
                scenario_keys=context.scenario_keys,
            )
            if not isinstance(values, np.ndarray) or not np.all(
                np.isfinite(values)
            ):
                raise ValueError(
                    "An objective must return finite values in an array."
                )
            if values.shape not in (
                (),
                (len(context.scenario_keys), context.num_virtual_exps),
            ):
                raise ValueError(
                    "An objective must return a scalar or a loss "
                    "per experiment."
                )
            if spec is not None:
                values = spec.eval_strat.reduce(
                    values, scenario_keys=context.scenario_keys
                )
            if values.shape not in ((), (1, 1)):
                raise ValueError(
                    "Use EvalStrat to reduce the objective to one score."
                )
            value = float(values.item())

        if not np.isfinite(value):
            raise ValueError("An objective must return a finite value.")
        normalised = value
        if term.normalisation is not None:
            normalised = term.normalisation.eval(value)
        weighted = term.weight * normalised
        if term_values is not None:
            term_values.append(OptTermValue(value, normalised, weighted))
        score += weighted

    if not np.isfinite(score):
        raise ValueError("The combined objective score must be finite.")

    return _ScoredLayout(layout, score, term_values=tuple(term_values or ()))
