# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Versioned geometry selection recipes with NumPy geometry sidecars."""

import json
from dataclasses import asdict, dataclass
from enum import Enum
from hashlib import sha256
from numbers import Integral, Real
from pathlib import Path
from typing import TypeAlias, cast

import numpy as np
from scipy.spatial.transform import Rotation

from pyvale.dataio.simdata import EMeshType, SimData
from pyvale.geomops.coordinates import CoordSys
from pyvale.geomops.selection import (
    XYZ,
    CoordGenOpts,
    CoordGrid,
    CoordSelect,
    CoordSource,
    CylinderGrid,
    EElemBounds,
    ESelectOp,
    MeshOperation,
    MeshSelect,
    MeshSource,
    SelectCoordBounds,
    SelectCoords,
    SelectElemBounds,
    SelectElemIndices,
    SelectElemNormal,
    SelectNodeBounds,
    SelectNodeIndices,
    SphereGrid,
    _get_connectivity,
    _validate_points,
)

Selection: TypeAlias = MeshSelect | CoordSelect
JSONValue: TypeAlias = (
    str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
)
RecipeOperation: TypeAlias = MeshOperation | SelectCoords | SelectCoordBounds


@dataclass(slots=True)
class SelectionRecipe:
    selection: Selection
    generation: CoordGenOpts
    length_unit: str
    frame: str
    coords: np.ndarray
    rotations: tuple[Rotation, ...] | None
    reference_direction: XYZ

    def replay(self) -> tuple[np.ndarray, tuple[Rotation, ...] | None]:
        """Regenerate candidate coordinates and any requested frames."""
        return _generate(
            self.selection,
            self.generation,
            self.rotations is not None,
            self.reference_direction,
        )


def save_selection_recipe(
    path: Path,
    selection: Selection,
    *,
    length_unit: str,
    frame: str = "simulation_cartesian",
    generation: CoordGenOpts | None = None,
    include_rotations: bool = False,
    reference_direction: XYZ = (1.0, 0.0, 0.0),
) -> None:
    """Save JSON plus relative, fingerprinted geometry and candidate sidecars.

    Mesh sidecars contain geometry only. Connectivity stays in source block
    order. Quaternions use SciPy's scalar-last x, y, z, w convention.
    """
    path = Path(path)
    if not length_unit or not frame:
        raise ValueError("Specify a nonempty length unit and coordinate frame.")
    if isinstance(selection, CoordSelect) and generation is not None:
        raise ValueError(
            "Coordinate recipes set generation options on each mesh source."
        )
    generation = CoordGenOpts() if generation is None else generation
    coords, rotations = _generate(
        selection, generation, include_rotations, reference_direction
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    source_number = 0

    def save_binary(array: np.ndarray, suffix: str) -> dict[str, str]:
        sidecar = path.with_name(f"{path.stem}.{suffix}.npy")
        np.save(sidecar, array, allow_pickle=False)
        return _file_reference(sidecar)

    def save_mesh(mesh: MeshSelect) -> JSONValue:
        nonlocal source_number
        source_number += 1
        sim_data = mesh.source
        sidecar = path.with_name(f"{path.stem}.source{source_number}.npz")
        arrays = {"coords": _validate_points(sim_data.coords)}
        for index, rows in enumerate((sim_data.connect or {}).values()):
            arrays[f"block_{index}"] = rows
        np.savez(sidecar, **arrays)  # pyright: ignore[reportArgumentType]
        mesh_type = None if sim_data.mesh_type is None else sim_data.mesh_type.value
        return _json_value(
            {
                "kind": "mesh",
                "geometry": _file_reference(sidecar),
                "spatial_dimensions": sim_data.num_spat_dims,
                "mesh_type": mesh_type,
                "blocks": list(sim_data.connect or {}),
                "operations": [_encode_operation(op) for op in mesh.operations],
            }
        )

    def save_coord_source(source: CoordSource) -> JSONValue:
        nonlocal source_number
        if isinstance(source, MeshSource):
            return _json_value(
                {
                    "kind": "mesh_source",
                    "mesh": save_mesh(source.selection),
                    "generation": asdict(source.generation),
                }
            )
        if isinstance(source, CoordGrid):
            return _json_value(
                {
                    "kind": "grid",
                    "settings": {
                        "counts": source.counts,
                        "x": source.x,
                        "y": source.y,
                        "z": source.z,
                        "coord_sys": _encode_coord_sys(source.coord_sys),
                    },
                }
            )
        if isinstance(source, (CylinderGrid, SphereGrid)):
            settings = {
                "radii": source.radii,
                "azimuth": source.azimuth,
                "degrees": source.degrees,
                "coord_sys": _encode_coord_sys(source.coord_sys),
            }
            if isinstance(source, CylinderGrid):
                settings["axial"] = source.axial
                kind = "cylinder_grid"
            else:
                settings["elevation"] = source.elevation
                kind = "sphere_grid"
            return _json_value({"kind": kind, "settings": settings})
        source_number += 1
        return _json_value(
            {
                "kind": "points",
                "coordinates": save_binary(
                    _validate_points(source), f"source{source_number}"
                ),
            }
        )

    recipe = (
        save_mesh(selection)
        if isinstance(selection, MeshSelect)
        else {
            "kind": "coords",
            "operations": [_encode_operation(op) for op in selection.operations],
            "sources": {
                name: save_coord_source(source)
                for name, source in selection.sources.items()
            },
        }
    )
    quaternion_ref = None
    if rotations is not None:
        quaternions = np.asarray(
            [rotation.as_quat() for rotation in rotations]
        ).reshape(-1, 4)
        quaternion_ref = {
            "order": "xyzw",
            **save_binary(quaternions, "candidate_rotations"),
        }
    payload = _json_value(
        {
            "version": 1,
            "length_unit": length_unit,
            "frame": frame,
            "selection": recipe,
            "generation": asdict(generation),
            "reference_direction": reference_direction,
            "candidate_coords": save_binary(coords, "candidate_coords"),
            "candidate_rotations": quaternion_ref,
        }
    )
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_selection_recipe(path: Path) -> SelectionRecipe:
    """Load a recipe and its validated geometry, coordinates and optional frames."""
    path = Path(path)
    payload = _object(json.loads(path.read_text(encoding="utf-8")))
    if type(payload.get("version")) is not int or payload["version"] != 1:
        raise ValueError("Unsupported selection recipe version.")

    def open_reference(value: JSONValue) -> Path:
        reference = _object(value)
        relative = reference["path"]
        fingerprint = reference["sha256"]
        if not isinstance(relative, str) or not isinstance(fingerprint, str):
            raise TypeError("Invalid geometry file reference.")
        sidecar = path.parent / relative
        if _file_reference(sidecar)["sha256"] != fingerprint:
            raise ValueError(f"Geometry fingerprint does not match: {sidecar}")
        return sidecar

    def load_mesh(data: dict[str, JSONValue]) -> MeshSelect:
        if data.get("kind") != "mesh":
            raise ValueError("Expected a mesh selection source.")
        block_names = data["blocks"]
        if (
            not isinstance(block_names, list)
            or any(not isinstance(block, str) for block in block_names)
            or len(set(block_names)) != len(block_names)
        ):
            raise ValueError("Mesh block names must be unique strings.")
        with np.load(open_reference(data["geometry"]), allow_pickle=False) as geometry:
            coords = _validate_points(geometry["coords"])
            connect = {
                str(name): geometry[f"block_{index}"]
                for index, name in enumerate(block_names)
            }
        dimensions = data["spatial_dimensions"]
        if type(dimensions) is not int or dimensions not in (2, 3):
            raise ValueError("Invalid mesh spatial dimensions.")
        mesh_type = None if data["mesh_type"] is None else EMeshType(data["mesh_type"])
        operations = _decode_operations(data["operations"])
        if not all(
            isinstance(
                op,
                (
                    SelectNodeIndices,
                    SelectNodeBounds,
                    SelectElemBounds,
                    SelectElemIndices,
                    SelectElemNormal,
                ),
            )
            for op in operations
        ):
            raise ValueError("Invalid operation for a mesh selection.")
        source = SimData(
            coords=coords,
            connect=connect or None,
            num_spat_dims=dimensions,
            mesh_type=mesh_type,
        )
        _get_connectivity(source, len(coords))
        return MeshSelect(
            source=source,
            operations=cast(tuple[MeshOperation, ...], operations),
        )

    def load_source(data: dict[str, JSONValue]) -> CoordSource:
        match data.get("kind"):
            case "mesh_source":
                return MeshSource(
                    load_mesh(_object(data["mesh"])),
                    _decode_generation(data["generation"]),
                )
            case "grid":
                return _decode_grid(data["settings"])
            case "cylinder_grid" | "sphere_grid":
                return _decode_curved_grid(
                    data["settings"], cylindrical=data["kind"] == "cylinder_grid"
                )
            case "points":
                return _validate_points(
                    np.load(open_reference(data["coordinates"]), allow_pickle=False)
                )
            case _:
                raise ValueError("Unknown coordinate source tag.")

    try:
        definition = _object(payload["selection"])
        if definition.get("kind") == "mesh":
            selection = load_mesh(definition)
        elif definition.get("kind") == "coords":
            operations = _decode_operations(definition["operations"])
            if not all(
                isinstance(op, (SelectCoords, SelectCoordBounds)) for op in operations
            ):
                raise ValueError("Invalid operation for a coordinate selection.")
            selection = CoordSelect(
                sources={
                    key: load_source(_object(value))
                    for key, value in _object(definition["sources"]).items()
                },
                operations=cast(
                    tuple[SelectCoords | SelectCoordBounds, ...], operations
                ),
            )
        else:
            raise ValueError("Unknown selection tag.")
        generation = _decode_generation(payload["generation"])
        length_unit, frame = payload["length_unit"], payload["frame"]
        if not isinstance(length_unit, str) or not length_unit:
            raise ValueError("Invalid length unit.")
        if not isinstance(frame, str) or not frame:
            raise ValueError("Invalid coordinate frame.")
        coordinates = _validate_points(
            np.load(open_reference(payload["candidate_coords"]), allow_pickle=False)
        )
        reference = np.asarray(payload["reference_direction"], dtype=np.float64)
        if (
            reference.shape != (3,)
            or not np.all(np.isfinite(reference))
            or not np.any(reference)
        ):
            raise ValueError("Invalid frame reference direction.")
        direction = (float(reference[0]), float(reference[1]), float(reference[2]))
        rotations = None
        if payload["candidate_rotations"] is not None:
            rotation_ref = _object(payload["candidate_rotations"])
            if rotation_ref["order"] != "xyzw":
                raise ValueError("Unknown quaternion component order.")
            quaternions = np.load(open_reference(rotation_ref), allow_pickle=False)
            if (
                quaternions.shape != (len(coordinates), 4)
                or not np.all(np.isfinite(quaternions))
                or not np.allclose(np.linalg.norm(quaternions, axis=1), 1.0)
            ):
                raise ValueError("Invalid candidate quaternions.")
            rotations = (
                tuple(Rotation.from_quat(quaternions)) if len(quaternions) else ()
            )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid selection recipe: {error}") from error
    return SelectionRecipe(
        selection,
        generation,
        length_unit,
        frame,
        coordinates,
        rotations,
        direction,
    )


def _generate(
    selection: Selection,
    generation: CoordGenOpts,
    include_rotations: bool,
    reference_direction: XYZ,
) -> tuple[np.ndarray, tuple[Rotation, ...] | None]:
    if isinstance(selection, CoordSelect):
        if include_rotations:
            return selection.gen_coord_frames(reference_direction=reference_direction)
        return selection.gen_coord_array(), None

    if include_rotations:
        return selection.gen_coord_frames(
            elem_nodes=generation.elem_nodes,
            elem_centres=generation.elem_centres,
            subdivisions=generation.subdivisions,
            reference_direction=reference_direction,
        )
    return selection.gen_coord_array(
        elem_nodes=generation.elem_nodes,
        elem_centres=generation.elem_centres,
        subdivisions=generation.subdivisions,
    ), None


def _file_reference(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Selection source file does not exist: {path}")
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": path.name, "sha256": digest.hexdigest()}


def _json_value(value: object) -> JSONValue:
    if isinstance(value, Enum):
        return _json_value(value.value)
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_value(element) for element in value]
    if isinstance(value, dict):
        return {str(key): _json_value(element) for key, element in value.items()}
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    raise TypeError(f"Unsupported JSON value {type(value).__name__}.")


def _object(value: object) -> dict[str, JSONValue]:
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object.")
    return cast(dict[str, JSONValue], value)


def _encode_operation(operation: RecipeOperation) -> JSONValue:
    return _json_value({"tag": type(operation).__name__, **asdict(operation)})


def _decode_generation(value: JSONValue) -> CoordGenOpts:
    options = _object(value)
    nodes, centres = options["elem_nodes"], options["elem_centres"]
    subdivisions = options["subdivisions"]
    if not isinstance(nodes, bool) or not isinstance(centres, bool):
        raise TypeError("Element generation flags must be Boolean.")
    if subdivisions is not None and (type(subdivisions) is not int or subdivisions < 1):
        raise ValueError("Invalid reference subdivision count.")
    return CoordGenOpts(
        elem_nodes=nodes, elem_centres=centres, subdivisions=subdivisions
    )


def _decode_grid(value: JSONValue) -> CoordGrid:
    settings = _object(value)
    counts = settings["counts"]
    if not isinstance(counts, list) or len(counts) != 3:
        raise ValueError("A coordinate grid requires three counts.")
    count_x, count_y, count_z = (_integer(item) for item in counts)
    if min(count_x, count_y, count_z) < 1:
        raise ValueError("Grid counts must be positive.")
    return CoordGrid(
        counts=(count_x, count_y, count_z),
        x=_interval(settings["x"]),
        y=_interval(settings["y"]),
        z=_interval(settings["z"]),
        coord_sys=_decode_coord_sys(settings.get("coord_sys")),
    )


def _decode_curved_grid(
    value: JSONValue, *, cylindrical: bool
) -> CylinderGrid | SphereGrid:
    settings = _object(value)
    radii = _number_list(settings["radii"])
    azimuth = _number_list(settings["azimuth"])
    degrees = settings["degrees"]
    if not isinstance(degrees, bool):
        raise ValueError("The grid degrees flag must be Boolean.")
    coord_sys = _decode_coord_sys(settings["coord_sys"])
    if cylindrical:
        return CylinderGrid(
            radii=radii,
            axial=_number_list(settings["axial"]),
            azimuth=azimuth,
            degrees=degrees,
            coord_sys=coord_sys,
        )
    return SphereGrid(
        radii=radii,
        elevation=_number_list(settings["elevation"]),
        azimuth=azimuth,
        degrees=degrees,
        coord_sys=coord_sys,
    )


def _encode_coord_sys(coord_sys: CoordSys | None) -> JSONValue:
    if coord_sys is None:
        return None
    return _json_value(
        {
            "origin": coord_sys.origin,
            "quaternion_xyzw": coord_sys.rotation_to_ref.as_quat(),
        }
    )


def _decode_coord_sys(value: JSONValue) -> CoordSys | None:
    if value is None:
        return None
    frame = _object(value)
    origin = _number_list(frame["origin"])
    quaternion = _number_list(frame["quaternion_xyzw"])
    if len(origin) != 3 or len(quaternion) != 4:
        raise ValueError("A coordinate frame requires an XYZ origin and a quaternion.")
    if not np.isclose(np.linalg.norm(quaternion), 1.0, rtol=0, atol=1e-12):
        raise ValueError("A coordinate frame quaternion must have unit norm.")
    return CoordSys(
        origin=(origin[0], origin[1], origin[2]),
        # Preserve the stored rotation bits so inclusive bounds replay exactly.
        rotation_to_ref=Rotation(np.asarray(quaternion), normalize=False),
    )


def _number_list(value: JSONValue) -> list[float]:
    if not isinstance(value, list) or not value:
        raise ValueError("Expected a nonempty array of numbers.")
    return [_number(item) for item in value]


def _decode_operations(value: JSONValue) -> tuple[RecipeOperation, ...]:
    if not isinstance(value, list):
        raise TypeError("Expected a list of selection operations.")
    operations: list[RecipeOperation] = []
    for item in value:
        data = _object(item)
        operation = ESelectOp(data["operation"])
        tag = data["tag"]
        match tag:
            case "SelectCoords":
                source = data["source"]
                if not isinstance(source, str):
                    raise TypeError("Coordinate source keys must be strings.")
                selected = SelectCoords(source=source, operation=operation)
            case "SelectNodeIndices" | "SelectElemIndices":
                raw_indices = data["indices"]
                if raw_indices is not None and not isinstance(raw_indices, list):
                    raise TypeError("Selection indices must be an array or null.")
                indices = (
                    None if raw_indices is None else tuple(map(_integer, raw_indices))
                )
                if tag == "SelectNodeIndices":
                    selected = SelectNodeIndices(indices=indices, operation=operation)
                else:
                    block = data["block"]
                    if block is not None and not isinstance(block, str):
                        raise TypeError("Element block names must be strings.")
                    selected = SelectElemIndices(
                        block=block, indices=indices, operation=operation
                    )
            case "SelectElemNormal":
                direction, degrees = data["direction"], data["degrees"]
                if not isinstance(direction, list) or len(direction) != 3:
                    raise ValueError(
                        "A surface normal direction must have three components."
                    )
                if not isinstance(degrees, bool):
                    raise TypeError("Surface normal degrees must be a Boolean.")
                x, y, z = map(_number, direction)
                selected = SelectElemNormal(
                    direction=(x, y, z),
                    angle_tol=_number(data["angle_tol"]),
                    degrees=degrees,
                    operation=operation,
                )
            case "SelectCoordBounds" | "SelectNodeBounds" | "SelectElemBounds":
                x = None if data["x"] is None else _interval(data["x"])
                y = None if data["y"] is None else _interval(data["y"])
                z = None if data["z"] is None else _interval(data["z"])
                if tag == "SelectCoordBounds":
                    selected = SelectCoordBounds(x=x, y=y, z=z, operation=operation)
                elif tag == "SelectNodeBounds":
                    selected = SelectNodeBounds(x=x, y=y, z=z, operation=operation)
                else:
                    selected = SelectElemBounds(
                        x=x,
                        y=y,
                        z=z,
                        operation=operation,
                        mode=EElemBounds(data["mode"]),
                    )
            case _:
                raise ValueError(f"Unknown selection operation tag {tag!r}.")
        operations.append(selected)
    return tuple(operations)


def _integer(value: JSONValue) -> int:
    if type(value) is not int:
        raise TypeError("Expected an integer.")
    return value


def _number(value: JSONValue) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError("Expected a number.")
    if not np.isfinite(value):
        raise ValueError("Expected a finite number.")
    return float(value)


def _interval(value: JSONValue) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise TypeError("A coordinate interval must contain two numbers.")
    lower, upper = map(_number, value)
    if lower > upper:
        raise ValueError("Coordinate limits must be ordered.")
    return lower, upper
