from collections.abc import Callable
from pathlib import Path

import pytest

_SENSOROPT_EXAMPLES = (
    ("ex00_quickstart", ("layout.png", "search.png")),
    ("ex01_count_and_refinement", ("multistart.png",)),
    ("ex02_installation_limits", ("layout.png", "terms_raw.png", "terms_weighted.png")),
    ("ex03_transient_sampling", ("schedules.png",)),
    ("ex04_gauge_orientation", ("gauge_axes.png",)),
    ("ex05_sampled_physics", ("held_out_layouts.png",)),
    ("ex06_monoblock_layout", ("comparison.png", "layout.json")),
    ("ex07_robust_monoblock", ("robustness.png", "layout.json")),
)


@pytest.mark.example
@pytest.mark.parametrize(
    ("example", "outputs"),
    tuple((f"sensopt/{name}.py", outputs) for name, outputs in _SENSOROPT_EXAMPLES),
)
def test_sensoropt_tutorial(
    run_example: Callable[..., Path],
    example: str,
    outputs: tuple[str, ...],
) -> None:
    number = Path(example).stem[:4]
    directory = Path("pyvale-output") / f"sensopt_{number}"
    run_example(example, tuple(str(directory / name) for name in outputs))
