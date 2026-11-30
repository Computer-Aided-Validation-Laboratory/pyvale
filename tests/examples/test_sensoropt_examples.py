from collections.abc import Callable
from pathlib import Path

import pytest

_SENSOROPT_EXAMPLES = (
    (
        "ex00_quickstart",
        (
            "mounting",
            "mounting_reverse",
            "installed",
            "installed_reverse",
            "layout",
            "layout_reverse",
            "search",
            "reconstruction",
        ),
        ("layout.json",),
    ),
    ("ex01_greedy_placement", ("layout", "search"), ()),
    ("ex02_layout_refinement", ("installed", "refined", "exhaustive"), ()),
    ("ex03_installation_limits", ("spatial_limits", "channel_budget"), ()),
    ("ex04_transient_sampling", ("schedules", "layout"), ()),
    ("ex05_gauge_orientation", ("fixed_gauge_axes", "gauge_axes"), ()),
    ("ex06_sampled_physics", ("nominal_layout", "sampled_layout"), ()),
    (
        "ex07_robust_monoblock",
        (
            "mounting",
            "mounting_reverse",
            "nominal",
            "nominal_reverse",
            "robust",
            "robust_reverse",
            "constrained",
            "constrained_reverse",
            "robustness",
        ),
        ("layout.json",),
    ),
)


@pytest.mark.example
@pytest.mark.parametrize(
    ("example", "figures", "outputs"),
    _SENSOROPT_EXAMPLES,
)
def test_sensoropt_tutorial(
    run_example: Callable[..., Path],
    example: str,
    figures: tuple[str, ...],
    outputs: tuple[str, ...],
) -> None:
    tag = f"sensopt_{example[:4]}"
    directory = Path("pyvale-output") / tag
    figure_files = tuple(
        f"{tag}_fig{index:02d}_{figure}.png"
        for index, figure in enumerate(figures, start=1)
    )
    run_example(
        f"sensopt/{example}.py",
        tuple(str(directory / name) for name in (*figure_files, *outputs)),
    )
