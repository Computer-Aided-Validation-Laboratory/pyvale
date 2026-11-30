# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from collections.abc import Mapping
from pathlib import Path

import numpy as np


def save_exp_sim_data(
    save_file: Path, exp_data: Mapping[tuple[str, ...], np.ndarray]
) -> None:
    arrays: dict[str, np.ndarray] = {}
    flat_keys: list[str] = []
    key_lengths: list[int] = []
    for key, values in exp_data.items():
        archive_key = "-".join(key)
        if archive_key in arrays or archive_key in (
            "keys",
            "key_lens",
            "allow_pickle",
            "file",
        ):
            raise ValueError(f"Experiment key {key!r} collides in the archive format.")
        if values.dtype.hasobject:
            raise ValueError(
                f"Experiment array {key!r} must not contain Python objects."
            )
        arrays[archive_key] = values
        flat_keys.extend(key)
        key_lengths.append(len(key))

    arrays["keys"] = np.array(flat_keys, dtype="U")
    arrays["key_lens"] = np.array(key_lengths, dtype=np.intp)
    np.savez(save_file, **arrays, allow_pickle=False)


def load_exp_sim_data(load_file: Path) -> dict[tuple[str, ...], np.ndarray]:
    exp_data: dict[tuple[str, ...], np.ndarray] = {}
    with np.load(load_file, allow_pickle=False) as archive:
        flat_keys = archive["keys"]
        start = 0
        for key_length in archive["key_lens"]:
            stop = start + int(key_length)
            key = tuple(str(part) for part in flat_keys[start:stop])
            exp_data[key] = archive["-".join(key)]
            start = stop
    return exp_data
