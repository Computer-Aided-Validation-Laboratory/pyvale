# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 The Computer Aided Validation Team
# ==============================================================================
"""Compare Feebee gallery renders across OpenMP thread counts.

Five examples (ex3c, ex3d, ex3g, ex3h, and ex3i) use Blender's Python API
(``bpy``) to unwrap meshes and generate UV coordinates for texture mapping.
Feebee then uses those coordinates to render the BMP and TIFF images that
this test compares byte-for-byte. Each example runs in separate processes
with one and two OpenMP threads.

When the optional Blender backend is unavailable, pytest skips those five
examples. The basic scene, element types, and materials and shading examples
(ex3a, ex3b, and ex3e) still run because they do not need Blender for scene
preparation.
"""

import filecmp
import os
from pathlib import Path
import subprocess
import sys

import pytest

from pyvale import render


EXAMPLES_ROOT = (
    Path(__file__).resolve().parents[2] / "src" / "pyvale" / "examples" / "render3d"
)
BLENDER_EXAMPLE_PREFIXES = frozenset(("ex3c", "ex3d", "ex3g", "ex3h", "ex3i"))


@pytest.mark.data
@pytest.mark.parametrize(
    "example_path",
    sorted(
        path
        for path in EXAMPLES_ROOT.glob("ex3?_feebee_*.py")
        # The full-size nested-refraction demo exceeds the serial render timeout.
        if path.stem != "ex3f_feebee_nested_refraction"
    ),
    ids=lambda path: path.stem,
)
def test_feebee_demo_thread_parity(example_path: Path, tmp_path: Path) -> None:
    """Render the same demo with one and two threads and compare its images."""
    if (
        example_path.stem.split("_", maxsplit=1)[0] in BLENDER_EXAMPLE_PREFIXES
        and not render.blender_available()
    ):
        pytest.skip("This Feebee example requires the PyVale Blender extra.")

    serial_dir = tmp_path / "serial"
    parallel_dir = tmp_path / "parallel"
    images_by_run: list[list[Path]] = []
    for work_dir, thread_count in ((serial_dir, "1"), (parallel_dir, "2")):
        work_dir.mkdir()
        completed = subprocess.run(
            (sys.executable, str(example_path)),
            cwd=work_dir,
            env={
                **os.environ,
                "MPLBACKEND": "Agg",
                "OMP_DYNAMIC": "FALSE",
                "OMP_NUM_THREADS": thread_count,
                "PYVISTA_OFF_SCREEN": "true",
                "QT_QPA_PLATFORM": "offscreen",
            },
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        assert completed.returncode == 0, (
            f"{example_path.name} failed with {thread_count} OpenMP threads.\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
        image_paths = sorted(
            path.relative_to(work_dir)
            for path in (work_dir / "pyvale-output").rglob("*")
            if path.is_file() and path.suffix.lower() in (".bmp", ".tiff")
        )
        assert image_paths, f"{example_path.name} produced no images."
        images_by_run.append(image_paths)

    serial_images, parallel_images = images_by_run
    assert serial_images == parallel_images
    for relative_path in serial_images:
        assert filecmp.cmp(
            serial_dir / relative_path,
            parallel_dir / relative_path,
            shallow=False,
        ), f"Render output differs between thread counts for {relative_path}"
