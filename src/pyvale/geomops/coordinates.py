# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""Common geometry and coordinate operations."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, TypeAlias, TypeVar

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation

from pyvale.dataio.simdata import SimData
from pyvale.geomops.enums import Collapse2Dto3DError

if TYPE_CHECKING:
    from pyvale.render.mesh import Mesh3D


XYZ: TypeAlias = tuple[float, float, float]
GridCounts: TypeAlias = tuple[int, int, int]
GridLimits: TypeAlias = tuple[float, float]


@dataclass(frozen=True, slots=True, kw_only=True)
class CoordSys:
    """Rigid local Cartesian frame in reference Cartesian coordinates."""

    origin: XYZ
    rotation_to_ref: Rotation

    def __post_init__(self) -> None:
        origin = np.asarray(self.origin, dtype=np.float64)
        if origin.shape != (3,) or not np.all(np.isfinite(origin)):
            raise ValueError("The frame origin must contain three finite coordinates.")
        if not isinstance(self.rotation_to_ref, Rotation):
            raise TypeError("A coordinate frame requires a SciPy Rotation.")
        if not self.rotation_to_ref.single:
            raise ValueError("A coordinate frame requires a single rotation.")
        if not np.all(np.isfinite(self.rotation_to_ref.as_quat())):
            raise ValueError("The coordinate frame rotation must be finite.")

    @classmethod
    def from_axis_angle(
        cls, *, origin: XYZ, axis: ArrayLike, angle: float, degrees: bool = False
    ) -> CoordSys:
        """Rotate about a reference-frame axis by the given angle."""
        if not np.isfinite(angle):
            raise ValueError("The frame angle must be finite.")
        rotation = Rotation.from_rotvec(angle * _unit_direction(axis), degrees=degrees)
        return cls(origin=origin, rotation_to_ref=rotation)

    @classmethod
    def from_axes(
        cls, *, origin: XYZ, z_axis: ArrayLike, x_reference: ArrayLike
    ) -> CoordSys:
        """Align local +Z and project the +X reference into its normal plane."""
        z_direction = _unit_direction(z_axis)
        y_direction = np.cross(z_direction, _unit_direction(x_reference))
        y_norm = np.linalg.norm(y_direction)
        if y_norm <= 1e-12:
            raise ValueError("The Z axis and X reference must not be parallel.")
        y_direction /= y_norm
        x_direction = np.cross(y_direction, z_direction)
        return cls(
            origin=origin,
            rotation_to_ref=Rotation.from_matrix(
                np.column_stack((x_direction, y_direction, z_direction))
            ),
        )

    @classmethod
    def from_axis_points(
        cls, *, origin: XYZ, point_on_z_axis: ArrayLike, x_reference_point: ArrayLike
    ) -> CoordSys:
        """Construct a frame using two reference-frame points and the origin."""
        z_direction = np.asarray(point_on_z_axis, dtype=np.float64)
        x_direction = np.asarray(x_reference_point, dtype=np.float64)
        if z_direction.shape != (3,) or x_direction.shape != (3,):
            raise ValueError("Axis points must contain three coordinates.")
        return cls.from_axes(
            origin=origin,
            z_axis=z_direction - origin,
            x_reference=x_direction - origin,
        )

    def to_ref_points(self, points_local: ArrayLike) -> np.ndarray:
        """Map local XYZ points to the reference frame."""
        return self.rotation_to_ref.apply(points_local) + self.origin

    def to_local_points(self, points_ref: ArrayLike) -> np.ndarray:
        """Map reference XYZ points to the local frame."""
        points = np.asarray(points_ref, dtype=np.float64)
        if points.ndim not in (1, 2) or points.shape[-1] != 3:
            raise ValueError("Reference points must have shape (3,) or (n, 3).")
        return self.rotation_to_ref.apply(points - self.origin, inverse=True)


def _unit_direction(direction: ArrayLike) -> np.ndarray:
    vector = np.asarray(direction, dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError("A frame direction must contain three finite components.")
    scale = np.max(np.abs(vector))
    if scale == 0:
        raise ValueError("A frame direction must be nonzero.")
    scaled = vector / scale
    return scaled / np.linalg.norm(scaled)


def get_sim_dims(sim_data: SimData) -> dict[str, tuple[float, float]]:
    """Diagnostic function for extracting the dimensional limits in space and
    time from a SimData object. Useful for finding the spatial dimensions over
    which simulated sensors can be placed as well as the times over which they
    can sampled the underlying field.

    Parameters
    ----------
    sim_data : SimData
        Simulation data object containing the coordinates and time steps.

    Returns
    -------
    dict[str,tuple[float,float]]
        Dictionary of space and time coordinate limits keyed as 'x','y','z' for
        the spatial dimensions and 't' for time. The dictionary will return a
        tuple with the (min,max) of the given dimension.
    """
    sim_dims = {}
    sim_dims["x"] = (np.min(sim_data.coords[:, 0]), np.max(sim_data.coords[:, 0]))
    sim_dims["y"] = (np.min(sim_data.coords[:, 1]), np.max(sim_data.coords[:, 1]))
    sim_dims["z"] = (np.min(sim_data.coords[:, 2]), np.max(sim_data.coords[:, 2]))
    sim_dims["t"] = (np.min(sim_data.time), np.max(sim_data.time))
    return sim_dims


def centre_mesh_nodes(nodes: np.ndarray, spat_dim: int) -> np.ndarray:
    """A method to centre the nodes of a mesh around the origin.

    Parameters
    ----------
    nodes : np.ndarray
        An array containing the node locations of the mesh.
    spat_dim : int
        The spatial dimension of the mesh.

    Returns
    -------
    np.ndarray
        An array containing the mesh node locations, but centred around
        the origin.
    """
    max = np.max(nodes, axis=0)
    min = np.min(nodes, axis=0)
    middle = max - ((max - min) / 2)
    if spat_dim == 3:
        middle[2] = 0
    centred = np.subtract(nodes, middle)
    return centred


def get_deformed_nodes(
    timestep: int,
    render_mesh: Mesh3D,
) -> np.ndarray | None:
    """A method to obtain the deformed locations of all the nodes at a given
        timestep.

    Parameters
    ----------
    timestep : int
        The timestep at which to find the deformed nodes.
    render_mesh: render.Mesh3D
        A common render mesh with optional frame-major displacements.

    Returns
    -------
    np.ndarray | None
        An array containing the deformed values of all the components at
        each node location. Returns None if there are no deformation values.
    """
    if render_mesh.displacements is None:
        return None

    return render_mesh.coords + render_mesh.displacements[timestep]


_SimDataInput = TypeVar("_SimDataInput", SimData, list[SimData])


def scale_length_units(
    scale: float,
    sim_data: _SimDataInput,
    disp_keys: tuple[str, ...] | None = None,
) -> _SimDataInput:
    """Scale one simulation or a list of simulations in place.

    Scale coordinates and the named nodal displacement fields. Return the
    original SimData or list so callers can keep using the same objects.
    """
    simulations = sim_data if isinstance(sim_data, list) else [sim_data]
    for simulation in simulations:
        simulation.coords = simulation.coords * scale
        if disp_keys is not None:
            for cc in disp_keys:
                simulation.node_vars[cc] = simulation.node_vars[cc] * scale
    return sim_data


def coords_to_2D(coords_3d: np.ndarray) -> np.ndarray:
    """Collapses and input coordinate array with 3 spatial dimensions to have
    only 2 spatial dimensions. Useful for removing the axis that is zero for
    Delaunay triangulation.

    Parameters
    ----------
    coords_3d : np.ndarray
        Array of coordinates with shape=(num_points,coord[X,Y,Z]). Note that
        this is the same format as in a `SimData` object

    Returns
    -------
    np.ndarray
        A coordinate array for the 2D simulation with the zero axis removed.
        The array has shape (num_points,2) where the second axis represents the
        2D coords.

    Raises
    ------
    Collapse2Dto3DError
        Problem is either 3D or 1D, coordinates must have exactly one axis which
        is all zeros.
    """
    zero_axs = get_sim_zero_axs(coords_3d)
    num_zero_ax = np.sum(zero_axs)

    if num_zero_ax == 0:
        raise Collapse2Dto3DError(
            "No coordinate axis is close to zero, unable"
            "to collapse problem to 2D. Check coords in SimData object."
        )

    if num_zero_ax > 1:
        raise Collapse2Dto3DError(
            "Two coordinate axes are close to zero,"
            " problem is 1D cannot collapse problem to 2D. Check coords in "
            "SimData object."
        )

    ax_to_zero = np.argmax(zero_axs != 0)
    coords_2d = np.delete(coords_3d, ax_to_zero, axis=1)
    return coords_2d


def get_sim_zero_axs(coords_3d: np.ndarray) -> np.ndarray:
    """Helper function to extract which (if any) axis is all zeros in a
    coordinate array.

    Parameters
    ----------
    coords_3d : np.ndarray
        Array of coordinates with shape=(num_points,coord[X,Y,Z]). Note that
        this is the same format as in a `SimData` object

    Returns
    -------
    np.ndarray
        A 3 element array with '1' where the axis is zero and '0' everywhere
        else. The elements of the array nominally represent (X,Y,Z).
    """
    zero_axs = np.zeros((3,), dtype=np.uintp)
    for ii in range(coords_3d.shape[1]):
        if np.allclose(coords_3d[:, ii], 0):
            zero_axs[ii] = 1

    return zero_axs


def is_sim_2D(coords_3d: np.ndarray) -> bool:
    """Helper function that inspects a numpy array of coordinates and determines
    if one of the spatial axes is all zero to infer that the simulation is 2D.

    Parameters
    ----------
    coords_3d : np.ndarray
        Array of coordinates with shape=(num_points,coord[X,Y,Z]). Note that
        this is the same format as in a `SimData` object

    Returns
    -------
    bool
        True if the simulation has exactly one coordinate axis as all zero and
        False otherwise.
    """
    zero_axs = get_sim_zero_axs(coords_3d)

    return bool(np.sum(zero_axs) == 1)


def gen_cartesian_pos_grid_inside(
    num_sensors: GridCounts,
    x_lims: GridLimits,
    y_lims: GridLimits,
    z_lims: GridLimits,
    *,
    coord_sys: CoordSys | None = None,
) -> np.ndarray:
    """Function for creating a uniform grid of sensors inside the specified
    bounds and returning the positions in format that can be used to build a
    `SensorData` object.

    To create a line of sensors along the X axis set the number of sensors to 1
    for all the Y and Z axes and then set the upper and lower limits of the Y
    and Z axis to be the same value.

    To create a plane of sensors in the X-Y plane set the number of sensors in
    Z to 1 and set the upper and lower coordinates of the Z limit to the desired
    Z location of the plane. Then set the number of sensors in X and Y as
    desired along with the associated limits.

    Parameters
    ----------
    n_sens : tuple[int,int,int]
        Number of sensors to create in the X, Y and Z directions.
    x_lims : tuple[float, float]
        Limits of the X axis sensor locations.
    y_lims : tuple[float, float]
        Limits of the Y axis sensor locations.
    z_lims : tuple[float, float]
        Limits of the Z axis sensor locations.
    coord_sys : CoordSys | None
        Optional local frame for the grid bounds. Results use reference XYZ.

    Returns
    -------
    np.ndarray
        Array of sensor positions with shape=(num_sensors,3) where num_sensors
        is the product of integers in the num_sensors tuple. The columns are the
        X, Y and Z locations of the sensors.
    """
    sens_pos_x = np.linspace(x_lims[0], x_lims[1], num_sensors[0] + 2)[1:-1]
    sens_pos_y = np.linspace(y_lims[0], y_lims[1], num_sensors[1] + 2)[1:-1]
    sens_pos_z = np.linspace(z_lims[0], z_lims[1], num_sensors[2] + 2)[1:-1]

    return _cartesian_grid(sens_pos_x, sens_pos_y, sens_pos_z, coord_sys)


gen_pos_grid_inside = gen_cartesian_pos_grid_inside


def gen_cartesian_pos_grid(
    *,
    x: ArrayLike,
    y: ArrayLike,
    z: ArrayLike,
    coord_sys: CoordSys | None = None,
) -> np.ndarray:
    """Generate reference XYZ from explicit local Cartesian axis samples."""
    return _cartesian_grid(
        _grid_axis(x, "x"), _grid_axis(y, "y"), _grid_axis(z, "z"), coord_sys
    )


def _cartesian_grid(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, coord_sys: CoordSys | None
) -> np.ndarray:
    points = np.stack(np.meshgrid(x, y, z, indexing="xy"), axis=-1).reshape(-1, 3)
    return points if coord_sys is None else coord_sys.to_ref_points(points)


def gen_cylinder_pos_grid(
    *,
    radii: ArrayLike,
    axial: ArrayLike,
    azimuth: ArrayLike,
    degrees: bool = False,
    coord_sys: CoordSys | None = None,
) -> np.ndarray:
    """Generate reference XYZ for each radius, axial position and azimuth.

    Local +Z is the axis. Azimuth runs from local +X towards +Y, in radians
    by default. Azimuth varies fastest. Each input combination emits one row.
    """
    radius = _grid_axis(radii, "radii")
    if np.any(radius < 0):
        raise ValueError("Grid radii must be nonnegative.")
    height = _grid_axis(axial, "axial")
    angle = _grid_axis(azimuth, "azimuth")
    if degrees:
        angle = np.deg2rad(angle)
    points = np.empty((len(radius), len(height), len(angle), 3))
    points[..., 0] = radius[:, None, None] * np.cos(angle)
    points[..., 1] = radius[:, None, None] * np.sin(angle)
    points[..., 2] = height[None, :, None]
    points = points.reshape(-1, 3)
    return points if coord_sys is None else coord_sys.to_ref_points(points)


def gen_sphere_pos_grid(
    *,
    radii: ArrayLike,
    elevation: ArrayLike,
    azimuth: ArrayLike,
    degrees: bool = False,
    coord_sys: CoordSys | None = None,
) -> np.ndarray:
    """Generate reference XYZ for each radius, elevation and azimuth.

    Elevation is measured from local XY towards +Z. Azimuth runs from +X
    towards +Y and varies fastest. Angles are in radians by default. Each
    input combination emits one row, including coincident samples at poles.
    """
    radius = _grid_axis(radii, "radii")
    if np.any(radius < 0):
        raise ValueError("Grid radii must be nonnegative.")
    latitude = _grid_axis(elevation, "elevation")
    angle = _grid_axis(azimuth, "azimuth")
    if degrees:
        latitude = np.deg2rad(latitude)
        angle = np.deg2rad(angle)
    if np.any(np.abs(latitude) > np.pi / 2):
        raise ValueError("Elevation must be between -90 and 90 degrees.")
    planar_radius = radius[:, None, None] * np.cos(latitude)[None, :, None]
    points = np.empty((len(radius), len(latitude), len(angle), 3))
    points[..., 0] = planar_radius * np.cos(angle)
    points[..., 1] = planar_radius * np.sin(angle)
    points[..., 2] = radius[:, None, None] * np.sin(latitude)[None, :, None]
    points[:, np.abs(latitude) == np.pi / 2, :, :2] = 0.0
    points = points.reshape(-1, 3)
    return points if coord_sys is None else coord_sys.to_ref_points(points)


def gen_cylinder_pos_grid_inside(
    num_sensors: GridCounts,
    radial_lims: GridLimits,
    axial_lims: GridLimits,
    azimuth_lims: GridLimits,
    *,
    degrees: bool = False,
    coord_sys: CoordSys | None = None,
) -> np.ndarray:
    """Sample cylindrical bounds with counts ordered as radius, axial, azimuth.

    Samples exclude both bounds on each varying axis. Equal limits give a fixed
    coordinate. A full azimuth interval uses the same interior-spacing rule.
    """
    if min(radial_lims) < 0:
        raise ValueError("Grid radii must be nonnegative.")
    radii, axial, azimuth = _grid_interior(
        num_sensors, (radial_lims, axial_lims, azimuth_lims)
    )
    return gen_cylinder_pos_grid(
        radii=radii, axial=axial, azimuth=azimuth, degrees=degrees, coord_sys=coord_sys
    )


def gen_sphere_pos_grid_inside(
    num_sensors: GridCounts,
    radial_lims: GridLimits,
    elevation_lims: GridLimits,
    azimuth_lims: GridLimits,
    *,
    degrees: bool = False,
    coord_sys: CoordSys | None = None,
) -> np.ndarray:
    """Sample spherical bounds with counts ordered as radius, elevation, azimuth.

    Samples exclude both bounds on each varying axis. Equal limits give a fixed
    coordinate. A full azimuth interval uses the same interior-spacing rule.
    """
    if min(radial_lims) < 0:
        raise ValueError("Grid radii must be nonnegative.")
    if max(map(abs, elevation_lims)) > (90.0 if degrees else np.pi / 2):
        raise ValueError("Elevation must be between -90 and 90 degrees.")
    radii, elevation, azimuth = _grid_interior(
        num_sensors, (radial_lims, elevation_lims, azimuth_lims)
    )
    return gen_sphere_pos_grid(
        radii=radii,
        elevation=elevation,
        azimuth=azimuth,
        degrees=degrees,
        coord_sys=coord_sys,
    )


def _grid_axis(samples: ArrayLike, axis_name: str) -> np.ndarray:
    axis = np.asarray(samples, dtype=np.float64)
    if axis.ndim != 1 or not axis.size or not np.all(np.isfinite(axis)):
        raise ValueError(
            f"Grid {axis_name} must be a nonempty 1D array of finite values."
        )
    return axis


def _grid_interior(
    counts: GridCounts, limits: tuple[GridLimits, GridLimits, GridLimits]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(counts) != 3 or any(
        not isinstance(count, Integral) or isinstance(count, bool) or count < 1
        for count in counts
    ):
        raise ValueError("Grid counts must contain three positive integers.")
    for lower, upper in limits:
        if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
            raise ValueError("Grid limits must be finite and ordered.")
    first, second, third = (
        np.linspace(lower, upper, int(count) + 2)[1:-1]
        for count, (lower, upper) in zip(counts, limits, strict=True)
    )
    return first, second, third
