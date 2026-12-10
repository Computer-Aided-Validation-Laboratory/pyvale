# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import dataclasses
from typing import Any, TypeVar

import numpy as np

from pyvale.dataio.simdata import SimData


def print_dataclass_fields(in_data: Any) -> None:
    print(f"Data class fields for: {type(in_data)}")
    for field in dataclasses.fields(in_data):
        if not field.name.startswith("__"):
            print(f"    {field.name}: {field.type}")
    print()


def print_sim_data(sim_data: SimData) -> None:
    print()
    if sim_data.time is not None:
        print(f"{sim_data.time.shape=}")
    print()

    if sim_data.coords is not None:
        print(f"{sim_data.coords.shape=}")
    print()

    def print_dict(in_dict: dict | None) -> None:
        if in_dict is None:
            print("    None\n")
            return

        print(f"keys={in_dict.keys()}")
        for kk in in_dict:
            print(f"    {kk}.shape={in_dict[kk].shape}")

        print()

    print("sim_data.connect")
    print_dict(sim_data.connect)
    print("sim_data.node_vars")
    print_dict(sim_data.node_vars)
    print("sim_data.elem_vars")
    print_dict(sim_data.elem_vars)
    print("sim_data.glob_vars")
    print_dict(sim_data.glob_vars)


def print_dimensions(sim_data: SimData) -> None:
    print(80 * "-")
    print("SimData Dimensions:")
    print(
        f"x [min,max] = [{np.min(sim_data.coords[:, 0])},"
        + f"{np.max(sim_data.coords[:, 0])}]"
    )
    print(
        f"y [min,max] = [{np.min(sim_data.coords[:, 1])},"
        + f"{np.max(sim_data.coords[:, 1])}]"
    )
    print(
        f"z [min,max] = [{np.min(sim_data.coords[:, 2])},"
        + f"{np.max(sim_data.coords[:, 2])}]"
    )
    print(f"t [min,max] = [{np.min(sim_data.time)},{np.max(sim_data.time)}]")
    print(80 * "-")


_SimDataInput = TypeVar("_SimDataInput", SimData, list[SimData])


def scale_nodal_fields(
    scale: float,
    sim_data: _SimDataInput,
    *,
    field_keys: tuple[str, ...],
) -> _SimDataInput:
    simulations = sim_data if isinstance(sim_data, list) else [sim_data]
    scaled_fields = []
    for simulation in simulations:
        node_vars = simulation.node_vars
        if node_vars is None:
            if field_keys:
                raise KeyError(field_keys[0])
            continue
        scaled_fields.append(
            (node_vars, {key: node_vars[key] * scale for key in field_keys})
        )
    for node_vars, fields in scaled_fields:
        node_vars.update(fields)
    return sim_data
