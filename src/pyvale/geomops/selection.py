# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Ordered, non-mutating recipes for selecting Cartesian coordinates."""

from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation

from pyvale.dataio.simdata import EMeshType, SimData
from pyvale.geomops.coordinates import (
    XYZ,
    CoordSys,
    gen_cartesian_pos_grid_inside,
    gen_cylinder_pos_grid,
    gen_sphere_pos_grid,
)
from pyvale.geomops.elements import (
    gen_reference_samples,
    get_reference_centre,
    get_reference_nodes,
    get_surface_areas,
    map_reference_points,
)

Interval: TypeAlias = tuple[float, float] | None


class ESelectOp(Enum):
    ADD = "add"
    EXCLUDE = "exclude"
    INTERSECT = "intersect"


class EElemBounds(Enum):
    CENTRE = "centre"
    ANY_NODE = "any_node"
    ALL_NODES = "all_nodes"


@dataclass(slots=True, kw_only=True)
class SelectNodeIndices:
    indices: tuple[int, ...] | None = None
    operation: ESelectOp = ESelectOp.ADD


@dataclass(slots=True, kw_only=True)
class SelectNodeBounds:
    x: Interval = None
    y: Interval = None
    z: Interval = None
    operation: ESelectOp = ESelectOp.ADD


@dataclass(slots=True, kw_only=True)
class SelectElemIndices:
    """Indices within a named block, or across flattened blocks in source order."""

    block: str | None = None
    indices: tuple[int, ...] | None = None
    operation: ESelectOp = ESelectOp.ADD


@dataclass(slots=True, kw_only=True)
class SelectElemBounds:
    x: Interval = None
    y: Interval = None
    z: Interval = None
    mode: EElemBounds = EElemBounds.CENTRE
    operation: ESelectOp = ESelectOp.ADD


@dataclass(slots=True, kw_only=True)
class SelectElemNormal:
    """Select by pointwise mapped normal at the parametric element centre."""

    direction: XYZ | np.ndarray
    angle_tol: float
    degrees: bool = True
    operation: ESelectOp = ESelectOp.ADD


MeshOperation: TypeAlias = (
    SelectNodeIndices
    | SelectNodeBounds
    | SelectElemIndices
    | SelectElemBounds
    | SelectElemNormal
)


@dataclass(slots=True, kw_only=True)
class CoordGenOpts:
    elem_nodes: bool = False
    elem_centres: bool = False
    subdivisions: int | None = None


@dataclass(slots=True, kw_only=True)
class MeshSelect:
    """Borrow a source mesh and apply independent node and element recipes.

    Open-surface orientation follows source winding. Use extract_surf_mesh
    on volume data to generate outward-oriented mounting surfaces.
    """

    source: SimData
    operations: tuple[MeshOperation, ...] = ()

    def get_masks(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        points = _validate_points(self.source.coords)
        blocks = _get_connectivity(self.source, len(points))
        nodes = np.zeros(len(points), dtype=bool)
        elements = {
            name: np.zeros(len(rows), dtype=bool) for name, rows in blocks.items()
        }
        for op in self.operations:
            if isinstance(op, SelectNodeIndices):
                _apply_mask(nodes, _index_mask(len(points), op.indices), op.operation)
                continue
            if isinstance(op, SelectNodeBounds):
                _apply_mask(
                    nodes, mask_coord_bounds(points, (op.x, op.y, op.z)), op.operation
                )
                continue
            if not isinstance(
                op, (SelectElemIndices, SelectElemBounds, SelectElemNormal)
            ):
                raise TypeError(f"Unsupported mesh operation {type(op).__name__}.")
            if not blocks:
                raise ValueError("Element selection requires mesh connectivity.")

            if isinstance(op, SelectElemIndices):
                if op.block is None:
                    sizes = [len(rows) for rows in blocks.values()]
                    mask = _index_mask(sum(sizes), op.indices)
                    offset = 0
                    for name, size in zip(blocks, sizes, strict=True):
                        _apply_mask(
                            elements[name], mask[offset : offset + size], op.operation
                        )
                        offset += size
                else:
                    if op.block not in blocks:
                        raise ValueError(f"Unknown element block {op.block!r}.")
                    for name, mask in elements.items():
                        selected = (
                            _index_mask(len(mask), op.indices)
                            if name == op.block
                            else np.zeros_like(mask)
                        )
                        _apply_mask(mask, selected, op.operation)
                continue

            direction = None
            threshold = 0.0
            if isinstance(op, SelectElemNormal):
                if self.source.mesh_type is not EMeshType.SURF:
                    raise ValueError("Normal selection requires a surface mesh.")
                direction = _normalise_direction(op.direction)
                angle = np.deg2rad(op.angle_tol) if op.degrees else op.angle_tol
                if not np.isfinite(angle) or not 0 <= angle <= np.pi:
                    raise ValueError(
                        "Normal angle tolerance must lie between zero and pi."
                    )
                threshold = np.cos(angle) - 8 * np.finfo(float).eps

            for name, rows in blocks.items():
                vertices = points[rows]
                if isinstance(op, SelectElemBounds) and op.mode in (
                    EElemBounds.ANY_NODE,
                    EElemBounds.ALL_NODES,
                ):
                    bounds = (op.x, op.y, op.z)
                    inside = mask_coord_bounds(vertices, bounds)
                    chosen = (
                        np.any(inside, axis=1)
                        if op.mode is EElemBounds.ANY_NODE
                        else np.all(inside, axis=1)
                    )
                else:
                    mesh_type = self.source.mesh_type
                    refs = get_reference_centre(mesh_type, rows.shape[1])
                    centres, cross = map_reference_points(
                        mesh_type,
                        vertices,
                        refs,
                        normals=isinstance(op, SelectElemNormal),
                    )
                    if isinstance(op, SelectElemNormal):
                        assert cross is not None and direction is not None
                        chosen = (_normalise_rows(cross[:, 0]) @ direction) >= threshold
                    else:
                        if op.mode is not EElemBounds.CENTRE:
                            raise ValueError("Unknown element bounds mode.")
                        chosen = mask_coord_bounds(centres[:, 0], (op.x, op.y, op.z))
                _apply_mask(elements[name], chosen, op.operation)
        return nodes, elements

    def gen_coord_array(
        self,
        *,
        elem_nodes: bool = False,
        elem_centres: bool = False,
        subdivisions: int | None = None,
    ) -> np.ndarray:
        """Generate nodes first, then mapped points in block and element order."""
        points, _ = self._generate(
            CoordGenOpts(
                elem_nodes=elem_nodes,
                elem_centres=elem_centres,
                subdivisions=subdivisions,
            ),
            normals=False,
        )
        return points

    def gen_coord_frames(
        self,
        *,
        elem_nodes: bool = False,
        elem_centres: bool = False,
        subdivisions: int | None = None,
        reference_direction: XYZ = (1.0, 0.0, 0.0),
    ) -> tuple[np.ndarray, tuple[Rotation, ...]]:
        """Generate site frames with local +Z normal and tangent-projected +X."""
        points, normals = self._generate(
            CoordGenOpts(
                elem_nodes=elem_nodes,
                elem_centres=elem_centres,
                subdivisions=subdivisions,
            ),
            normals=True,
        )
        assert normals is not None
        return points, _build_frames(normals, reference_direction)

    def _generate(
        self, options: CoordGenOpts, *, normals: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        subdivisions = options.subdivisions
        if subdivisions is not None and (
            not isinstance(subdivisions, Integral)
            or isinstance(subdivisions, bool)
            or subdivisions < 1
        ):
            raise ValueError("subdivisions must be a positive integer.")
        points = _validate_points(self.source.coords)
        blocks = _get_connectivity(self.source, len(points))
        if not blocks and (options.elem_nodes or options.elem_centres or subdivisions):
            raise ValueError(
                "Element coordinate generation requires mesh connectivity."
            )
        mesh_type = self.source.mesh_type
        if normals and (mesh_type is not EMeshType.SURF or not blocks):
            raise ValueError("Mounting frames require a surface mesh.")

        selected_nodes, selected_elems = self.get_masks()
        if options.elem_nodes:
            for name, rows in blocks.items():
                selected_nodes[rows[selected_elems[name]].ravel()] = True

        point_parts = [points[selected_nodes]]
        normal_parts = []
        if normals:
            normal_parts.append(
                _get_nodal_normals(points, blocks, selected_nodes)
                if np.any(selected_nodes)
                else np.empty((0, 3))
            )

        for name, rows in blocks.items():
            if not (options.elem_centres or subdivisions is not None):
                break
            selected = rows[selected_elems[name]]
            if not len(selected):
                continue
            count = rows.shape[1]
            references = []
            if options.elem_centres:
                references.append(get_reference_centre(mesh_type, count))
            if subdivisions is not None:
                references.append(gen_reference_samples(mesh_type, count, subdivisions))
            mapped, cross = map_reference_points(
                mesh_type, points[selected], np.concatenate(references), normals=normals
            )
            point_parts.append(mapped.reshape(-1, 3))
            if cross is not None:
                normal_parts.append(_normalise_rows(cross.reshape(-1, 3)))

        merged = np.concatenate(point_parts)
        first, inverse = _unique_indices(merged)
        if not normals:
            return merged[first], None

        directions = np.concatenate(normal_parts)
        _validate_coincident_normals(directions, first, inverse)
        return merged[first], directions[first]


@dataclass(slots=True, kw_only=True)
class CoordGrid:
    counts: tuple[int, int, int]
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]
    coord_sys: CoordSys | None = None


@dataclass(slots=True, kw_only=True)
class CylinderGrid:
    radii: ArrayLike
    axial: ArrayLike
    azimuth: ArrayLike
    degrees: bool = False
    coord_sys: CoordSys | None = None


@dataclass(slots=True, kw_only=True)
class SphereGrid:
    radii: ArrayLike
    elevation: ArrayLike
    azimuth: ArrayLike
    degrees: bool = False
    coord_sys: CoordSys | None = None


@dataclass(slots=True)
class MeshSource:
    selection: MeshSelect
    generation: CoordGenOpts = field(default_factory=CoordGenOpts)


@dataclass(slots=True, kw_only=True)
class SelectCoords:
    source: str
    operation: ESelectOp = ESelectOp.ADD


@dataclass(slots=True, kw_only=True)
class SelectCoordBounds:
    """Add matching points from registered sources, or filter the current selection."""

    x: Interval = None
    y: Interval = None
    z: Interval = None
    operation: ESelectOp = ESelectOp.INTERSECT


CoordSource: TypeAlias = np.ndarray | CoordGrid | CylinderGrid | SphereGrid | MeshSource


@dataclass(slots=True, kw_only=True)
class CoordSelect:
    """Apply an ordered recipe to named coordinate, grid and mesh sources."""

    sources: dict[str, CoordSource]
    operations: tuple[SelectCoords | SelectCoordBounds, ...] = ()

    def gen_coord_array(self) -> np.ndarray:
        return self._generate(normals=False)[0]

    def gen_coord_frames(
        self, *, reference_direction: XYZ = (1.0, 0.0, 0.0)
    ) -> tuple[np.ndarray, tuple[Rotation, ...]]:
        points, normals = self._generate(normals=True)
        assert normals is not None
        return points, _build_frames(normals, reference_direction)

    def _generate(self, *, normals: bool) -> tuple[np.ndarray, np.ndarray | None]:
        points = np.empty((0, 3))
        directions = np.empty((0, 3))
        for op in self.operations:
            if not isinstance(op.operation, ESelectOp):
                raise TypeError("Unknown coordinate selection operation.")
            add = op.operation is ESelectOp.ADD
            if isinstance(op, SelectCoordBounds):
                bounds = (op.x, op.y, op.z)
                if not add:
                    inside = mask_coord_bounds(points, bounds)
                    keep = inside if op.operation is ESelectOp.INTERSECT else ~inside
                    points = points[keep]
                    if normals:
                        directions = directions[keep]
                    continue

                point_parts = []
                direction_parts = []
                for source in self.sources.values():
                    source_points, source_normals = _sample_coord_source(
                        source, normals=normals
                    )
                    keep = mask_coord_bounds(source_points, bounds)
                    point_parts.append(source_points[keep])
                    if normals and np.any(keep):
                        if source_normals is None:
                            raise ValueError(
                                "Added points must provide surface normals."
                            )
                        direction_parts.append(source_normals[keep])
                if not point_parts:
                    mask_coord_bounds(
                        points, bounds
                    )  # Validate bounds with no sources.
                    continue
                new_points = np.concatenate(point_parts)
                new_directions = (
                    np.concatenate(direction_parts) if direction_parts else None
                )
            else:
                if not isinstance(op, SelectCoords) or op.source not in self.sources:
                    raise ValueError("SelectCoords requires a known coordinate source.")
                new_points, new_directions = _sample_coord_source(
                    self.sources[op.source], normals=normals and add
                )

            if add:
                if normals and new_directions is None and len(new_points):
                    raise ValueError(
                        "Every added coordinate source must provide surface normals."
                    )
                combined = np.concatenate((points, new_points))
                first, inverse = _unique_indices(combined)
                if normals and new_directions is not None:
                    combined_directions = np.concatenate((directions, new_directions))
                    _validate_coincident_normals(combined_directions, first, inverse)
                    directions = combined_directions[first]
                points = combined[first]
            else:
                row_dtype = np.dtype([("x", "f8"), ("y", "f8"), ("z", "f8")])
                current_rows = np.ascontiguousarray(points).view(row_dtype).ravel()
                target_rows = np.ascontiguousarray(new_points).view(row_dtype).ravel()
                inside = np.isin(current_rows, target_rows)
                keep = inside if op.operation is ESelectOp.INTERSECT else ~inside
                points = points[keep]
                if normals:
                    directions = directions[keep]
        return points, directions if normals else None


def _sample_coord_source(
    source: CoordSource,
    *,
    normals: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    if isinstance(source, MeshSource):
        return source.selection._generate(source.generation, normals=normals)
    if isinstance(source, CoordGrid):
        _validate_grid(source)
        return gen_cartesian_pos_grid_inside(
            source.counts, source.x, source.y, source.z, coord_sys=source.coord_sys
        ), None
    if isinstance(source, CylinderGrid):
        return gen_cylinder_pos_grid(
            radii=source.radii,
            axial=source.axial,
            azimuth=source.azimuth,
            degrees=source.degrees,
            coord_sys=source.coord_sys,
        ), None
    if isinstance(source, SphereGrid):
        return gen_sphere_pos_grid(
            radii=source.radii,
            elevation=source.elevation,
            azimuth=source.azimuth,
            degrees=source.degrees,
            coord_sys=source.coord_sys,
        ), None
    return _validate_points(source), None


def _validate_coincident_normals(
    normals: np.ndarray,
    first: np.ndarray,
    inverse: np.ndarray,
) -> None:
    canonical = np.empty(len(first), dtype=np.intp)
    canonical[inverse[first]] = first
    alignment = np.sum(normals * normals[canonical[inverse]], axis=1)
    if np.any(alignment < 1.0 - 1e-8):
        raise ValueError("Coincident samples have incompatible surface normals.")


def mask_coord_bounds(
    points: np.ndarray, bounds: tuple[Interval, Interval, Interval]
) -> np.ndarray:
    """Inclusive XYZ mask, preserving every input axis except the last."""
    mask = np.ones(points.shape[:-1], dtype=bool)
    for axis, interval in enumerate(bounds):
        if interval is None:
            continue
        lower, upper = interval
        if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
            raise ValueError("Bounds must be finite and ordered.")
        mask &= (points[..., axis] >= lower) & (points[..., axis] <= upper)
    return mask


def _validate_points(points: np.ndarray | None) -> np.ndarray:
    if points is None:
        raise ValueError("A source must provide coordinates.")
    coords = np.asarray(points, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
        raise ValueError("Coordinates must be finite with shape (n, 3).")
    return coords


def _validate_grid(grid: CoordGrid) -> None:
    if (
        any(
            not isinstance(count, Integral) or isinstance(count, bool) or count < 1
            for count in grid.counts
        )
        or len(grid.counts) != 3
    ):
        raise ValueError("Grid counts must contain three positive integers.")
    mask_coord_bounds(np.empty((0, 3)), (grid.x, grid.y, grid.z))


def _get_connectivity(source: SimData, num_nodes: int) -> dict[str, np.ndarray]:
    blocks = source.connect or {}
    for name, rows in blocks.items():
        if rows.ndim != 2 or not np.issubdtype(rows.dtype, np.integer):
            raise ValueError(f"Block {name!r} requires row-major integer connectivity.")
        if np.any(rows < 0) or np.any(rows >= num_nodes):
            raise ValueError(f"Block {name!r} contains an invalid node index.")
    return blocks


def _index_mask(size: int, indices: tuple[int, ...] | None) -> np.ndarray:
    if indices is None:
        return np.ones(size, dtype=bool)
    if any(
        not isinstance(index, Integral)
        or isinstance(index, bool)
        or not 0 <= index < size
        for index in indices
    ):
        raise ValueError("Selection contains an invalid index.")
    mask = np.zeros(size, dtype=bool)
    mask[np.asarray(indices, dtype=np.intp)] = True
    return mask


def _apply_mask(
    current: np.ndarray, selected: np.ndarray, operation: ESelectOp
) -> None:
    match operation:
        case ESelectOp.ADD:
            current |= selected
        case ESelectOp.EXCLUDE:
            current &= ~selected
        case ESelectOp.INTERSECT:
            current &= selected
        case _:
            raise ValueError("Unknown selection operation.")


def _unique_indices(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, first, inverse = np.unique(
        points, axis=0, return_index=True, return_inverse=True
    )
    return np.sort(first), inverse


def _normalise_direction(direction: XYZ | np.ndarray) -> np.ndarray:
    vector = np.asarray(direction, dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)) or not np.any(vector):
        raise ValueError("Direction must be a finite, nonzero XYZ vector.")
    scaled = vector / np.max(np.abs(vector))
    return scaled / np.linalg.norm(scaled)


def _normalise_rows(vectors: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(length <= 0) or not np.all(np.isfinite(length)):
        raise ValueError("Surface normals must be finite and nonzero.")
    return vectors / length


def _get_nodal_normals(
    points: np.ndarray, blocks: dict[str, np.ndarray], selected: np.ndarray
) -> np.ndarray:
    weighted = np.zeros_like(points)
    total_area = np.zeros(len(points))
    for rows in blocks.values():
        incident = rows[np.any(selected[rows], axis=1)]
        if not len(incident):
            continue
        vertices = points[incident]
        refs = get_reference_nodes(EMeshType.SURF, incident.shape[1])
        _, cross = map_reference_points(EMeshType.SURF, vertices, refs, normals=True)
        assert cross is not None
        areas = get_surface_areas(vertices)
        contributions = _normalise_rows(cross) * areas[:, None, None]
        np.add.at(weighted, incident.ravel(), contributions.reshape(-1, 3))
        np.add.at(
            total_area,
            incident.ravel(),
            np.broadcast_to(areas[:, None], incident.shape).ravel(),
        )

    selected_weights = weighted[selected]
    if np.any(np.linalg.norm(selected_weights, axis=1) <= 1e-12 * total_area[selected]):
        raise ValueError("A selected node has no unambiguous incident surface normal.")
    return _normalise_rows(selected_weights)


def _build_frames(
    normals: np.ndarray, reference_direction: XYZ
) -> tuple[Rotation, ...]:
    reference = _normalise_direction(reference_direction)
    if not len(normals):
        return ()
    tangent = reference - (normals @ reference)[:, None] * normals
    parallel = np.linalg.norm(tangent, axis=1) <= 1e-10
    fallback = np.eye(3)[np.argmin(np.abs(normals[parallel]), axis=1)]
    aligned = normals[parallel]
    tangent[parallel] = fallback - np.sum(fallback * aligned, axis=1)[:, None] * aligned
    x_axes = _normalise_rows(tangent)
    y_axes = np.cross(normals, x_axes)
    matrices = np.stack((x_axes, y_axes, normals), axis=2)
    return tuple(Rotation.from_matrix(matrices))
