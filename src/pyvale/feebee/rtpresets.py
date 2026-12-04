# ================================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ================================================================================

import numpy as np

from pyvale.render.feebee import FeebeeMaterial

# ================================================================================
# MATERIAL PRESETS
# ================================================================================

# Notes: FeebeeMaterial does not perform physical validity checks, but RTMesh -
# where it is applied - does.

# Data sources:
# [1] https://physicallybased.info
# [2] Old Mitsuba documentation: https://www.mitsuba-renderer.org/releases/0.4.5/documentation.pdf chapter 8\

# Nb4: for more accurate data, we could also use https://refractiveindex.info/
# but this is when we get to things like wavelengths, etc.

class MaterialPresets:
    """
    Contains Feebee material presets for convenient use. The material transport
    model still needs to be specified at the surface.
    """

    AIR = FeebeeMaterial(colour=np.array([1.000,1.000,1.000]), refractive_index=1.000277) # [2]
    ALUMINUM = FeebeeMaterial(colour=np.array([0.916,0.923,0.924])) # [1]
    BRASS = FeebeeMaterial(colour=np.array([0.910,0.778,0.423])) # [1]
    COPPER = FeebeeMaterial(colour=np.array([0.932, 0.623, 0.522])) # [1]
    CONCRETE = FeebeeMaterial(colour=np.array([0.510,0.510,0.510]), refractive_index=1.500) # [1]
    DIAMOND = FeebeeMaterial(colour=np.array([1.000,1.000,1.000]), refractive_index=1.348) # [1]
    GLASS_BOROSILICATE = FeebeeMaterial(colour=np.array([0.988,0.992,0.985]), refractive_index=1.520)  # [1]
    GLASS_SODA_LIME = FeebeeMaterial(colour=np.array([0.984,0.995,0.995]), refractive_index=1.520) # Accounts for about 90% of the glass made; [1]
    # The original source red channel is 1.059. Clip it to Feebee's normalised RGB range, i.e 1.0.
    # Otherwise, set_surface() treats the whole triplet as 8-bit RGB and divides all three channels by 255.
    GOLD = FeebeeMaterial(colour=np.array([1.000, 0.773, 0.307])) # [1]
    HONEY_LIQUID = FeebeeMaterial(colour=np.array([0.831,0.571,0.037]), refractive_index=1.504) # [1]
    ICE = FeebeeMaterial(colour=np.array([0.973, 0.995, 1.000]), refractive_index=1.310) # [1]
    IRON = FeebeeMaterial(colour=np.array([0.530,0.513,0.494])) # [1]
    LEAD = FeebeeMaterial(colour=np.array([0.626,0.640,0.693])) # [1]
    MUSOU_BLACK = FeebeeMaterial(colour=np.array([0.006,0.006,0.006]), refractive_index=1.500) # The paint, [1]
    OFFICE_PAPER = FeebeeMaterial(colour=np.array([0.794,0.834,0.884]), refractive_index=1.500) # [1]
    PEARL = FeebeeMaterial(colour=np.array([0.800,0.750,0.700]), refractive_index=1.680) # [1]
    PLASTIC_ACRYLIC = FeebeeMaterial(colour=np.array([1.000,1.000,1.000]), refractive_index=1.490) # [1]
    PLASTIC_PC = FeebeeMaterial(colour=np.array([1.000,1.000,1.000]), refractive_index=1.585) # [1]
    PLASTIC_PET = FeebeeMaterial(colour=np.array([1.000,1.000,1.000]), refractive_index=1.575) # [1]
    PLASTIC_PP = FeebeeMaterial(colour=np.array([1.000,1.000,1.000]), refractive_index=1.492) # [1]
    PLASTIC_PUR = FeebeeMaterial(colour=np.array([1.000,1.000,1.000]), refractive_index=1.600) # [1]
    PLASTIC_PVC = FeebeeMaterial(colour=np.array([1.000,1.000,1.000]), refractive_index=1.542) # [1]
    SOAP_BUBBLE = FeebeeMaterial(colour=np.array([1.000,1.000,1.000]), refractive_index=1.000) # [1]
    STAINLESS_STEEL = FeebeeMaterial(colour=np.array([0.669,0.639,0.598])) # [1]
    TUNGSTEN = FeebeeMaterial(colour=np.array([0.537,0.536,0.519])) # [1]
    WATER = FeebeeMaterial(colour=np.array([0.969,0.996,0.997]), refractive_index=1.333) # [1]
