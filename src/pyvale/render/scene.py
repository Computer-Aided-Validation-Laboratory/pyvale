# ============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 Sceptical Rabbit (Lloyd Fletcher)
# ============================================================================
"""Concrete scene input for three dimensional and planar renderers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import riley

from .camera import Camera
from .light import Light

if TYPE_CHECKING:
    from pyvale.feebee.rtcamera import Camera as FeebeeCamera


@dataclass(slots=True)
class Scene3D:
    """A complete three dimensional rendering request.

    Parameters
    ----------
    meshes : list[object]
        Meshes accepted by the selected backend.
    cameras : list[Camera | riley.Camera | FeebeeCamera]
        Perspective cameras in the common format or the selected backend's
        native format. Native ``riley.Camera``
        instances are passed through to the Riley renderer unchanged.
    lights : list[Light] or None, optional
        Explicit scene lights. ``None`` leaves lighting to the backend.
    """

    meshes: list[object]
    cameras: list[Camera | riley.Camera | FeebeeCamera]
    lights: list[Light] | None = None


__all__ = ["Scene3D"]
