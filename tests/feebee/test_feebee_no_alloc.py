"""Verify Feebee intersection hot paths perform zero heap allocations."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest


def _find_eigen_include(repo_root: Path) -> Path | None:
    candidates = [
        repo_root / "build" / "_deps" / "eigen-src",
        Path("/usr/include/eigen3"),
        Path("/usr/local/include/eigen3"),
    ]
    for path in candidates:
        if (path / "Eigen" / "Dense").is_file():
            return path
    return None


def test_feebee_hot_path_zero_allocations(tmp_path: Path) -> None:
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("No C++ compiler found")

    repo_root = Path(__file__).resolve().parents[2]
    eigen_inc = _find_eigen_include(repo_root)
    if eigen_inc is None:
        pytest.skip("Eigen3 headers not found")

    feebee_cpp = repo_root / "src" / "pyvale" / "feebee" / "cpp"
    exe = tmp_path / "test_feebee_no_alloc"
    cmd = [
        compiler,
        "-std=c++20",
        "-O2",
        "-UNDEBUG",
        "-DEIGEN_RUNTIME_NO_MALLOC",
        f"-I{feebee_cpp}",
        f"-I{eigen_inc}",
        str(Path(__file__).with_suffix(".cpp")),
        str(feebee_cpp / "rtrayintersection.cpp"),
        str(feebee_cpp / "rtcolorsampling.cpp"),
        "-o",
        str(exe),
    ]
    build = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert build.returncode == 0, f"Build failed:\n{build.stderr}"

    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    run = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
    assert run.returncode == 0, f"Allocation check failed:\n{run.stderr}"
