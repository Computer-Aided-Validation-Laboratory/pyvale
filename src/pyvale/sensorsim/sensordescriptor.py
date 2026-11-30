
# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from dataclasses import dataclass

import numpy as np

import pyvale.geomops as _geom


@dataclass(slots=True)
class SensorDescriptor:
    name: str = "Measured Value"

    units: str = r"-"

    time_units: str = r"s"

    symbol: str = r"m"

    tag: str = "S"

    components: tuple[str,...] | None = None


    def create_label(self, comp_ind: int | None = None) -> str:
        label = ""
        if self.name != "":
            label = label + rf"{self.name} "


        symbol = rf"${self.symbol}$ "
        if comp_ind is not None and self.components is not None:
            symbol = rf"${self.symbol}_{{{self.components[comp_ind]}}}$ "
        if symbol != "":
            label = label + symbol

        if self.units != "":
            label = label + rf" [${self.units}$]"

        return label

    def create_label_flat(self, comp_ind: int | None = None) -> str:
        label = ""
        if self.name != "":
            label = label + rf"{self.name} "


        symbol = rf"${self.symbol}$ "
        if comp_ind is not None and self.components is not None:
            symbol = rf"${self.symbol}_{{{self.components[comp_ind]}}}$ "
        if symbol != "":
            label = label + symbol

        if self.units != "":
            label = label + " " + rf"[${self.units}$]"

        return label

    def create_sensor_tags(self,n_sensors: int) -> list[str]:
        z_width = int(np.log10(n_sensors))+1

        sensor_names = list()
        for ss in range(n_sensors):
            num_str = f"{ss+1}".zfill(z_width)
            sensor_names.append(f"{self.tag}{num_str}")

        return sensor_names


class DescriptorFactory:
    @staticmethod
    def temperature() -> SensorDescriptor:
        descriptor = SensorDescriptor(name="Temp.",
                                      symbol="T",
                                      units=r"^{\circ}C",
                                      tag="TC")
        return descriptor

    @staticmethod
    def scalar() -> SensorDescriptor:
        descriptor = SensorDescriptor(name="scalar",
                                      symbol="scal.",
                                      units=r"units",
                                      tag="S")
        return descriptor


    @staticmethod
    def displacement() -> SensorDescriptor:
        descriptor = SensorDescriptor(name="Disp.",
                                      symbol="u",
                                      units=r"mm",
                                      tag="DS",
                                      components=("x","y","z"))
        return descriptor

    @staticmethod
    def vector() -> SensorDescriptor:
        descriptor = SensorDescriptor(name="vector",
                                      symbol="vect.",
                                      units=r"unit",
                                      tag="V",
                                      components=("x","y","z"))
        return descriptor

    @staticmethod
    def strain(spatial_dims: _geom.EDim = _geom.EDim.THREED) -> SensorDescriptor:
        descriptor = SensorDescriptor(name="Strain",
                                      symbol=r"\varepsilon",
                                      units=r"-",
                                      tag="SG")

        if spatial_dims == _geom.EDim.TWOD:
            descriptor.components = ("xx","yy","xy")
        else:
            descriptor.components = ("xx","yy","zz","xy","yz","xz")

        return descriptor

    @staticmethod
    def tensor(spatial_dims: _geom.EDim = _geom.EDim.THREED) -> SensorDescriptor:
        descriptor = SensorDescriptor(name="tensor",
                                      symbol=r"tens.",
                                      units=r"unit",
                                      tag="T")

        if spatial_dims == _geom.EDim.TWOD:
            descriptor.components = ("xx","yy","xy")
        else:
            descriptor.components = ("xx","yy","zz","xy","yz","xz")

        return descriptor
