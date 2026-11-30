# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Search strategies for discrete sensor sites."""

from __future__ import annotations

from abc import ABC, abstractmethod
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum, auto
from itertools import chain, combinations, groupby, islice, product
from math import comb, prod
from numbers import Integral
from random import Random

import numpy as np

from pyvale.sensoropt.history import OptHistoryStep, OptTermValue


class EOptStopCond(Enum):
    """Reason a placement search terminated."""

    SENSOR_COUNT_REACHED = auto()
    OBJECTIVE_TARGET_REACHED = auto()
    INVENTORY_EXHAUSTED = auto()
    SENSOR_LIMIT_REACHED = auto()
    NO_FEASIBLE_MOVE = auto()
    NO_FEASIBLE_START = auto()
    NO_IMPROVEMENT = auto()
    SEARCH_EXHAUSTED = auto()
    ITERATION_LIMIT = auto()


class EDiscreteLayout(Enum):
    """Initial position domain required by a search strategy."""

    FREE = auto()
    FIXED = auto()
    INSTALLED = auto()
    INSTALLED_ORIENTED = auto()


@dataclass(frozen=True, slots=True)
class DiscreteSearchSettings:
    layout: EDiscreteLayout
    track_moves: bool = False
    target_objective: float | None = None


class IDiscreteOptimiser(ABC):
    """Search ordered batches of discrete layout candidates."""

    __slots__ = ()

    @abstractmethod
    def get_search_settings(self) -> DiscreteSearchSettings:
        ...

    @abstractmethod
    def search(
        self, problem: DiscreteSearchProblem, *, rng: np.random.Generator
    ) -> Iterator[DiscreteSearchResult]:
        """Yield each completed search before scoring candidates for the next run."""
        ...


@dataclass(slots=True, kw_only=True)
class OptStartLayout:
    """Use these exact candidate indices, local to each named array."""

    sites: Mapping[str, tuple[int, ...]]


@dataclass(slots=True, kw_only=True)
class OptStartExhaustive:
    """Find the best feasible starting layout at the specified array counts."""

    counts: Mapping[str, int]


@dataclass(slots=True, kw_only=True)
class OptStartRandom:
    """Test up to num_layouts distinct random starts at the given array counts."""

    counts: Mapping[str, int]
    num_layouts: int


@dataclass(frozen=True, slots=True, kw_only=True)
class OptSampleSites:
    """Maximum physical sites sampled without replacement for a greedy move."""

    num_sites: int

    def __post_init__(self) -> None:
        if not _is_integer(self.num_sites, minimum=1):
            raise ValueError("Sampled num_sites must be a positive integer.")


@dataclass(slots=True, kw_only=True)
class OptGreedyForward(IDiscreteOptimiser):
    """Add sites to an optional start. Sample moves when candidates is supplied."""

    num_sensors: int | None = None
    target_objective: float | None = None
    max_sensors: int | None = None
    start: OptStartLayout | OptStartExhaustive | OptStartRandom | None = None


    candidates: OptSampleSites | None = None

    def get_search_settings(self) -> DiscreteSearchSettings:
        return DiscreteSearchSettings(EDiscreteLayout.FREE, True, self.target_objective)

    def search(
        self, problem: DiscreteSearchProblem, *, rng: np.random.Generator
    ) -> Iterator[DiscreteSearchResult]:
        _validate_forward(self, problem.inventory)
        if self.start is None:
            yield _search_forward(self, problem=problem, rng=rng)
            return

        starts = _get_starts(self.start, problem, self.num_sensors or self.max_sensors)
        best, count = _score_starts(problem, starts)
        if best is None:
            if (
                isinstance(self.start, OptStartLayout)
                and problem.require_feasible_start
            ):
                raise ValueError("The starting layout violates constraints.")
            yield _no_feasible_start(problem, count)
        else:
            result = _search_forward(self, problem=problem, rng=rng, start=best)
            yield replace(result, num_start_layouts=count)


@dataclass(slots=True, kw_only=True)
class OptGreedyBackward(IDiscreteOptimiser):
    """Remove sites from the installed layout until the target count is met."""

    num_sensors: int


    def get_search_settings(self) -> DiscreteSearchSettings:
        return DiscreteSearchSettings(EDiscreteLayout.INSTALLED, True)

    def search(
        self, problem: DiscreteSearchProblem, *, rng: np.random.Generator
    ) -> Iterator[DiscreteSearchResult]:
        _validate_count(self.num_sensors, problem.inventory, required=True)
        yield _run_backward(self, problem)


@dataclass(slots=True, kw_only=True)
class OptExchange(IDiscreteOptimiser):
    """Improve the installed layout by swapping one site at a time."""

    max_iterations: int


    def get_search_settings(self) -> DiscreteSearchSettings:
        return DiscreteSearchSettings(EDiscreteLayout.INSTALLED_ORIENTED, True)

    def search(
        self, problem: DiscreteSearchProblem, *, rng: np.random.Generator
    ) -> Iterator[DiscreteSearchResult]:
        _validate_iterations(self.max_iterations)
        yield _search_exchange(
            self,
            initial_sites=problem.installed_candidates,
            num_sites=problem.num_candidates,
            score_layouts=problem.score_layouts,
            observe=problem.observe,
        )


@dataclass(slots=True, kw_only=True)
class OptExhaustive(IDiscreteOptimiser):
    """Test all permitted combinations unless an iteration limit is supplied.

    Supply an exact count or an ascending range with step one. With a target
    and no explicit count, search from one through the available inventory.
    A target prefers the smallest qualifying layout, then the lowest score.
    """

    max_iterations: int | None = None
    num_sensors: int | range | None = None
    target_objective: float | None = None


    def get_search_settings(self) -> DiscreteSearchSettings:
        return DiscreteSearchSettings(
            EDiscreteLayout.FREE, target_objective=self.target_objective
        )

    def search(
        self, problem: DiscreteSearchProblem, *, rng: np.random.Generator
    ) -> Iterator[DiscreteSearchResult]:
        if self.num_sensors is None and self.target_objective is None:
            raise ValueError("Specify num_sensors or target_objective.")
        if self.max_iterations is not None:
            _validate_iterations(self.max_iterations)
        _validate_target(self.target_objective)
        _validate_count(self.num_sensors, problem.inventory, allow_range=True)
        yield _search_exhaustive(
            self,
            num_sites=len(problem.variants),
            inventory=problem.inventory,
            score_layouts=problem.score_layouts,
            variants=problem.variants,
            observe=problem.observe,
        )


@dataclass(slots=True, kw_only=True)
class OptFixedLayout(IDiscreteOptimiser):
    """Keep configured positions and search sample times and orientations."""


    def get_search_settings(self) -> DiscreteSearchSettings:
        return DiscreteSearchSettings(EDiscreteLayout.FIXED)

    def search(
        self, problem: DiscreteSearchProblem, *, rng: np.random.Generator
    ) -> Iterator[DiscreteSearchResult]:
        selected: ScoredLayout | None = None
        count = 0
        for count, candidate in enumerate(
            problem.score_layouts(_orient_layout(problem.installed_sites, problem)),
            start=1,
        ):
            if problem.observe is not None:
                problem.observe(count, candidate)
            if candidate is not None and (
                selected is None or candidate.objective < selected.objective
            ):
                selected = candidate
        yield DiscreteSearchResult(
            selected, EOptStopCond.SEARCH_EXHAUSTED, count, selected is not None
        )


@dataclass(slots=True, kw_only=True)
class OptMultiStart(IDiscreteOptimiser):
    """Run forward greedy independently from each feasible start."""

    optimiser: OptGreedyForward
    starts: OptStartRandom | OptStartExhaustive | tuple[OptStartLayout, ...]

    def get_search_settings(self) -> DiscreteSearchSettings:
        return self.optimiser.get_search_settings()

    def search(
        self, problem: DiscreteSearchProblem, *, rng: np.random.Generator
    ) -> Iterator[DiscreteSearchResult]:
        if self.optimiser.start is not None:
            raise ValueError("Supply starting layouts through OptMultiStart.starts.")
        _validate_forward(self.optimiser, problem.inventory)
        limit = self.optimiser.num_sensors or self.optimiser.max_sensors
        if isinstance(self.starts, tuple):
            if not self.starts:
                raise ValueError("Supply at least one starting layout.")
            if not all(isinstance(start, OptStartLayout) for start in self.starts):
                raise TypeError("Explicit multistart layouts must be OptStartLayout.")
            batches = (
                _get_starts(start, problem, limit) for start in self.starts
            )
        elif isinstance(self.starts, (OptStartRandom, OptStartExhaustive)):
            start_seed = int(rng.integers(2**63))
            starts = _get_starts(self.starts, problem, limit, seed=start_seed)
            batches = ((start,) for start in starts)
        else:
            raise TypeError("Supply explicit, random, or exhaustive multistart layouts.")

        for batch in batches:
            # Use a separate stream for the moves from each starting layout.
            run_rng = np.random.default_rng(int(rng.integers(2**63)))
            best, count = _score_starts(problem, batch)
            if best is None:
                yield _no_feasible_start(problem, count)
                continue
            result = _search_forward(
                self.optimiser, problem=problem, rng=run_rng, start=best
            )
            yield replace(result, num_start_layouts=count)


OptDiscrete = IDiscreteOptimiser
Layout = tuple[int, ...]


@dataclass(slots=True)
class ScoredLayout:
    sites: Layout
    objective: float
    history_step: OptHistoryStep | None = None
    term_values: tuple[OptTermValue, ...] = ()


ScoreLayouts = Callable[[Iterable[Layout]], Iterable[ScoredLayout | None]]
_StepObserver = Callable[[int, ScoredLayout | None], None]


@dataclass(slots=True)
class DiscreteSearchResult:
    layout: ScoredLayout | None
    stop_condition: EOptStopCond
    num_iterations: int
    success: bool
    num_start_layouts: int = 0


@dataclass(frozen=True, slots=True)
class DiscreteSearchProblem:
    """Discrete domains and ordered scoring callbacks for one schedule."""

    variants: Sequence[range]
    site_domains: Mapping[str, range]
    inventories: Mapping[str, int]
    inventory: int
    num_candidates: int
    installed_sites: Layout
    installed_candidates: Layout
    score_layouts: ScoreLayouts
    observe: _StepObserver | None = None
    start_seed: int | None = None
    require_feasible_start: bool = True


def _is_integer(value: object, *, minimum: int) -> bool:
    return (
        isinstance(value, Integral)
        and not isinstance(value, bool)
        and value >= minimum
    )


def _validate_target(target: float | None) -> None:
    if target is not None and not np.isfinite(target):
        raise ValueError("target_objective must be finite.")


def _validate_iterations(limit: int) -> None:
    if not _is_integer(limit, minimum=1):
        raise ValueError("max_iterations must be a positive integer.")


def _validate_count(
    count: int | range | None,
    inventory: int,
    *,
    required: bool = False,
    allow_range: bool = False,
) -> None:
    if count is None:
        if required:
            raise ValueError("This optimiser requires num_sensors.")
        return
    if isinstance(count, range):
        if not allow_range:
            raise ValueError("num_sensors must be a positive integer.")
        if count.step != 1 or count.start >= count.stop:
            raise ValueError("num_sensors must be a nonempty range with step 1.")
        lower, upper = count.start, count.stop - 1
    else:
        if not _is_integer(count, minimum=1):
            raise ValueError("num_sensors must be a positive integer.")
        lower = upper = count
    if lower < 1 or upper > inventory:
        raise ValueError("num_sensors must be within the inventory and site count.")


def _validate_forward(optimiser: OptGreedyForward, inventory: int) -> None:
    if (optimiser.num_sensors is None) == (optimiser.target_objective is None):
        raise ValueError("Specify exactly one of num_sensors and target_objective.")
    _validate_target(optimiser.target_objective)
    _validate_count(optimiser.num_sensors, inventory)
    limit = optimiser.max_sensors
    if optimiser.candidates is not None and not isinstance(
        optimiser.candidates, OptSampleSites
    ):
        raise TypeError("candidates must be OptSampleSites or None.")
    if limit is not None:
        if optimiser.target_objective is None:
            raise ValueError("max_sensors requires target_objective.")
        if not _is_integer(limit, minimum=1) or limit > inventory:
            raise ValueError("max_sensors must be within the available count.")


def _orient_layout(sites: Layout, problem: DiscreteSearchProblem) -> Iterator[Layout]:
    return product(*(problem.variants[site] for site in sites))


def _get_starts(
    start: OptStartLayout | OptStartExhaustive | OptStartRandom,
    problem: DiscreteSearchProblem,
    count_limit: int | None,
    *,
    seed: int | None = None,
) -> Iterable[Layout]:
    counts = (
        {key: len(indices) for key, indices in start.sites.items()}
        if isinstance(start, OptStartLayout)
        else start.counts
    )
    domains = _get_start_domains(
        counts, problem.site_domains, problem.inventories, count_limit
    )
    if isinstance(start, OptStartLayout):
        indices: list[int] = []
        for key, local_sites in start.sites.items():
            domain = problem.site_domains[key]
            if any(
                not _is_integer(site, minimum=0) or site >= len(domain)
                for site in local_sites
            ) or len(set(local_sites)) != len(local_sites):
                raise ValueError(f"Invalid or duplicate starting sites for {key!r}.")
            indices.extend(domain[int(site)] for site in local_sites)
        return _orient_layout(tuple(sorted(indices)), problem)
    if isinstance(start, OptStartExhaustive):
        return (
            layout
            for sites in _enumerate_starts(domains)
            for layout in _orient_layout(sites, problem)
        )
    if not _is_integer(start.num_layouts, minimum=1):
        raise ValueError("num_layouts must be a positive integer.")
    return _sample_starts(
        domains, int(start.num_layouts),
        problem.start_seed if seed is None else seed,
        variants=problem.variants,
    )


def _score_starts(
    problem: DiscreteSearchProblem, starts: Iterable[Layout]
) -> tuple[ScoredLayout | None, int]:
    best: ScoredLayout | None = None
    count = 0
    for count, candidate in enumerate(problem.score_layouts(starts), start=1):
        if candidate is not None and (
            best is None or candidate.objective < best.objective
        ):
            best = candidate
    return best, count


def _no_feasible_start(
    problem: DiscreteSearchProblem, count: int
) -> DiscreteSearchResult:
    if problem.observe is not None:
        problem.observe(0, None)
    return DiscreteSearchResult(None, EOptStopCond.NO_FEASIBLE_START, 0, False, count)


def _select_best_layout(
    candidates: Iterable[ScoredLayout | None]
) -> ScoredLayout | None:
    best: ScoredLayout | None = None

    for candidate in candidates:
        if candidate is not None and (best is None or candidate.objective < best.objective):
            best = candidate
    return best


def _search_forward(
    optimiser: OptGreedyForward,
    *,
    problem: DiscreteSearchProblem,
    rng: np.random.Generator,
    start: ScoredLayout | None = None,
) -> DiscreteSearchResult:
    observe = problem.observe
    current_sites = () if start is None else start.sites
    best = start
    target = optimiser.target_objective

    if observe is not None:
        observe(0, start)

    if start is not None:
        if len(current_sites) == optimiser.num_sensors:
            return DiscreteSearchResult(start, EOptStopCond.SENSOR_COUNT_REACHED, 0, True)
        if target is not None and start.objective <= target:
            return DiscreteSearchResult(start, EOptStopCond.OBJECTIVE_TARGET_REACHED, 0, True)

    count_limit = optimiser.num_sensors or optimiser.max_sensors or problem.inventory
    num_additions = count_limit - len(current_sites)

    for iteration in range(1, num_additions + 1):
        selected = _score_forward_moves(
            current_sites, problem, optimiser.candidates, rng
        )
        if observe is not None:
            observe(iteration, selected)

        if selected is None:
            return DiscreteSearchResult(best, EOptStopCond.NO_FEASIBLE_MOVE, iteration, False)

        current_sites = selected.sites
        if optimiser.num_sensors is not None:
            best = selected  # Prefer progress toward the requested count.
            if len(current_sites) == optimiser.num_sensors:
                return DiscreteSearchResult(
                    best, EOptStopCond.SENSOR_COUNT_REACHED, iteration, True
                )
        else:
            if best is None or selected.objective < best.objective:
                best = selected
            assert target is not None
            if selected.objective <= target:
                return DiscreteSearchResult(
                    best, EOptStopCond.OBJECTIVE_TARGET_REACHED, iteration, True
                )
    stop_condition = (
        EOptStopCond.INVENTORY_EXHAUSTED
        if optimiser.max_sensors is None
        else EOptStopCond.SENSOR_LIMIT_REACHED
    )
    return DiscreteSearchResult(best, stop_condition, num_additions, False)


def _score_forward_moves(
    current: Layout,
    problem: DiscreteSearchProblem,
    sampling: OptSampleSites | None,
    rng: np.random.Generator,
) -> ScoredLayout | None:
    if sampling is None:
        moves = (
            tuple(sorted((*current, candidate)))
            for candidate in range(problem.num_candidates)
            if candidate not in current
        )
        return _select_best_layout(problem.score_layouts(moves))

    occupied = {
        bisect_right(problem.variants, candidate, key=lambda variants: variants.stop)
        for candidate in current
    }
    eligible = sorted(
        site
        for key, domain in problem.site_domains.items()
        if sum(site in domain for site in occupied) < problem.inventories[key]
        for site in domain
        if site not in occupied
    )
    if not eligible:
        return None
    if sampling.num_sites >= len(eligible):
        # Preserve the full-neighbourhood order and accounting at full coverage.
        return _score_forward_moves(current, problem, None, rng)
    sampled = sorted(rng.choice(eligible, size=sampling.num_sites, replace=False))

    sampled_moves = (
        tuple(sorted((*current, candidate)))
        for site in sampled for candidate in problem.variants[site]
    )
    best = _select_best_layout(problem.score_layouts(sampled_moves))
    if best is not None:
        return best

    sampled_sites = set(sampled)
    remaining_moves = (
        tuple(sorted((*current, candidate)))
        for site in eligible if site not in sampled_sites
        for candidate in problem.variants[site]
    )
    return _select_best_layout(problem.score_layouts(remaining_moves))


def _run_backward(
    optimiser: OptGreedyBackward, problem: DiscreteSearchProblem
) -> DiscreteSearchResult:
    best_orientations: dict[Layout, ScoredLayout] = {}

    def score_sites(layouts: Iterable[Layout]) -> Iterator[ScoredLayout | None]:
        sites_by_move = tuple(layouts)
        oriented = (
            layout for sites in sites_by_move for layout in _orient_layout(sites, problem)
        )
        move_keys = (
            sites for sites in sites_by_move
            for _ in range(prod(len(problem.variants[site]) for site in sites))
        )
        scored = zip(move_keys, problem.score_layouts(oriented), strict=True)
        for sites, group in groupby(scored, key=lambda item: item[0]):
            best = _select_best_layout(candidate for _, candidate in group)
            if best is None:
                yield None
            else:
                best_orientations[sites] = best
                yield replace(best, sites=sites)

    def observe(iteration: int, layout: ScoredLayout | None) -> None:
        assert problem.observe is not None
        oriented = None if layout is None else best_orientations[layout.sites]
        problem.observe(iteration, oriented)
        if layout is not None and oriented is not None:
            layout.history_step = oriented.history_step

    result = _search_backward(
        optimiser,
        initial_sites=problem.installed_sites,
        score_layouts=score_sites,
        observe=None if problem.observe is None else observe,
    )
    if result.layout is None:
        return result
    oriented = best_orientations[result.layout.sites]
    oriented.history_step = result.layout.history_step
    return replace(result, layout=oriented)



def _enumerate_starts(
    domains: tuple[tuple[range, int], ...], index: int = 0
) -> Iterator[Layout]:
    if index == len(domains):
        yield ()
        return
    sites, count = domains[index]
    for selection in combinations(sites, count):
        for remaining in _enumerate_starts(domains, index + 1):
            yield selection + remaining


def _sample_starts(
    domains: tuple[tuple[range, int], ...],
    num_layouts: int,
    seed: int | None,
    *,
    variants: Sequence[range],
) -> Iterator[Layout]:
    # Each site in one array has the same number of angle candidates.
    angle_counts = tuple(len(variants[sites.start]) for sites, _ in domains)
    pool_sizes = tuple(
        comb(len(sites), count) * angle_count**count
        for (sites, count), angle_count in zip(domains, angle_counts, strict=True)
    )
    total = prod(pool_sizes)
    rng = Random(seed)
    # Sample ranks without replacement using a sparse partial shuffle.
    swaps: dict[int, int] = {}
    for remaining in range(total, total - min(num_layouts, total), -1):
        draw = rng.randrange(remaining)
        rank = swaps.get(draw, draw)
        last = remaining - 1
        swaps[draw] = swaps.pop(last, last)
        if draw == last:
            del swaps[draw]

        selections: list[Layout] = []
        for (sites, count), size, angle_count in zip(
            reversed(domains), reversed(pool_sizes), reversed(angle_counts), strict=True
        ):
            rank, local_rank = divmod(rank, size)
            site_rank, angle_rank = divmod(local_rank, angle_count**count)
            selected = []
            for site in _unrank_combination(sites, count, site_rank):
                angle_rank, angle_index = divmod(angle_rank, angle_count)
                selected.append(variants[site][angle_index])
            selections.append(tuple(selected))
        yield tuple(chain.from_iterable(reversed(selections)))


def _unrank_combination(sites: range, count: int, rank: int) -> Layout:
    """Decode a lexicographic combination rank without storing the combinations."""
    selected: list[int] = []
    for index, site in enumerate(sites):
        if count == 0:
            break
        block = comb(len(sites) - index - 1, count - 1)
        if rank < block:
            selected.append(site)
            count -= 1
        else:
            rank -= block
    return tuple(selected)


def _search_backward(
    optimiser: OptGreedyBackward,
    *,
    initial_sites: Layout,
    score_layouts: ScoreLayouts,
    observe: _StepObserver | None = None,
) -> DiscreteSearchResult:
    current_sites = initial_sites
    best = _select_best_layout(score_layouts((current_sites,)))
    if observe is not None:
        observe(0, best)
    if len(current_sites) == optimiser.num_sensors:
        if best is None:
            return DiscreteSearchResult(None, EOptStopCond.NO_FEASIBLE_MOVE, 0, False)
        return DiscreteSearchResult(best, EOptStopCond.SENSOR_COUNT_REACHED, 0, True)

    num_removals = len(initial_sites) - optimiser.num_sensors
    for iteration in range(1, num_removals + 1):
        moves = (
            current_sites[:index] + current_sites[index + 1 :]
            for index in range(len(current_sites))
        )
        selected = _select_best_layout(score_layouts(moves))
        if observe is not None:
            observe(iteration, selected)

        if selected is None:
            return DiscreteSearchResult(best, EOptStopCond.NO_FEASIBLE_MOVE, iteration, False)
        best = selected
        current_sites = selected.sites
    return DiscreteSearchResult(best, EOptStopCond.SENSOR_COUNT_REACHED, num_removals, True)


def _search_exchange(
    optimiser: OptExchange,
    *,
    initial_sites: Layout,
    num_sites: int,
    score_layouts: ScoreLayouts,
    observe: _StepObserver | None = None,
) -> DiscreteSearchResult:
    current_sites = initial_sites
    best = _select_best_layout(score_layouts((current_sites,)))
    if observe is not None:
        observe(0, best)

    for iteration in range(1, optimiser.max_iterations + 1):
        moves = (
            tuple(sorted((*current_sites[:index], *current_sites[index + 1 :], site)))
            for site in range(num_sites)
            if site not in current_sites
            for index in range(len(current_sites))
        )
        selected = _select_best_layout(score_layouts(moves))

        if observe is not None:
            accepted = selected
            if best is not None and (selected is None or selected.objective >= best.objective):
                accepted = best
            observe(iteration, accepted)

        if selected is None and best is None:
            return DiscreteSearchResult(None, EOptStopCond.NO_FEASIBLE_MOVE, iteration, False)
        if selected is None or (
            best is not None and selected.objective >= best.objective
        ):
            return DiscreteSearchResult(best, EOptStopCond.NO_IMPROVEMENT, iteration, True)

        best = selected
        current_sites = selected.sites

    return DiscreteSearchResult(
        best, EOptStopCond.ITERATION_LIMIT, optimiser.max_iterations, True
    )


def _search_exhaustive(
    optimiser: OptExhaustive,
    *,
    num_sites: int,
    inventory: int,
    score_layouts: ScoreLayouts,
    variants: Sequence[range],
    observe: _StepObserver | None = None,
) -> DiscreteSearchResult:
    count = optimiser.num_sensors
    if count is None:
        counts = range(1, min(inventory, num_sites) + 1)
    elif isinstance(count, range):
        counts = count
    else:
        counts = (count,)
    layouts = chain.from_iterable(
        combinations(range(num_sites), count) for count in counts
    )

    best: ScoredLayout | None = None
    qualifying: ScoredLayout | None = None
    target = optimiser.target_objective
    num_iterations = 0
    stop_condition = EOptStopCond.SEARCH_EXHAUSTED

    oriented_layouts = (
        layout for sites in layouts for layout in product(*(variants[site] for site in sites))
    )
    if optimiser.max_iterations is not None:
        limited = islice(oriented_layouts, optimiser.max_iterations)
    else:
        limited = oriented_layouts
    for candidate in score_layouts(limited):
        num_iterations += 1
        if candidate is None:
            if observe is not None:
                observe(num_iterations, None)
            continue
        score = candidate.objective
        if observe is not None:
            observe(num_iterations, candidate)
        if best is None or score < best.objective:
            best = candidate
        if (
            target is not None
            and score <= target
            and (
                qualifying is None
                or (
                    len(candidate.sites) == len(qualifying.sites)
                    and score < qualifying.objective
                )
            )
        ):
            qualifying = candidate

    if (
        optimiser.max_iterations is not None
        and next(oriented_layouts, None) is not None
    ):
        stop_condition = EOptStopCond.ITERATION_LIMIT
    success = best is not None if target is None else qualifying is not None
    return DiscreteSearchResult(qualifying or best, stop_condition, num_iterations, success)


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
