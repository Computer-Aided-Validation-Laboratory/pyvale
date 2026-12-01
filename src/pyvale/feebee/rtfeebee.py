# ================================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2026 The Computer Aided Validation Team
# ================================================================================
"""Mappings from Feebee options to raytracer backend integer codes."""

from pyvale.render.feebee import (
    EFeebeeMaterialType,
    EFeebeeShading,
    EFeebeeTextureSampler,
)

MATERIAL_TYPE_CODES: dict[EFeebeeMaterialType, int] = {
    EFeebeeMaterialType.DIFFUSE: 1,
    EFeebeeMaterialType.SPECULAR: 2,
    EFeebeeMaterialType.REFRACTIVE: 3,
    EFeebeeMaterialType.UNLIT: 4,
}

SHADING_CODES: dict[EFeebeeShading, int] = {
    EFeebeeShading.FLAT: 0,
    EFeebeeShading.BLENDED: 1,
    EFeebeeShading.ANGLE_AVERAGED: 2,
}

TEXTURE_SAMPLER_CODES: dict[EFeebeeTextureSampler, int] = {
    EFeebeeTextureSampler.NEAREST_NEIGHBOUR: 0,
    EFeebeeTextureSampler.LANCZOS_2: 1,
    EFeebeeTextureSampler.LANCZOS_3: 2,
    EFeebeeTextureSampler.CATMULL_ROM: 3,
    EFeebeeTextureSampler.MITCHELL_NETRAVALI: 4,
    EFeebeeTextureSampler.BSPLINE: 5,
    EFeebeeTextureSampler.QUINTIC_SPLINE: 6,
}


def material_type_to_int(material_type: EFeebeeMaterialType) -> int:
    """Return the backend code for a Feebee material transport model."""
    return MATERIAL_TYPE_CODES[material_type]


def shading_to_int(shading: EFeebeeShading) -> int:
    """Return the backend code for a Feebee normal interpolation method."""
    return SHADING_CODES[shading]


def texture_sampler_to_int(texture_sampler: EFeebeeTextureSampler) -> int:
    """Return the backend code for a Feebee texture filter."""
    return TEXTURE_SAMPLER_CODES[texture_sampler]
