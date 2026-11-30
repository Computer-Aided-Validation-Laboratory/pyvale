Geometry selection and sensor mounting
======================================

Use ``pyvale.geomops`` to prepare candidate positions before running SensorOpt.
The shared mesh, coordinate and unit-scaling tools are also provided here,
including ``extract_surf_mesh``, ``enforce_mesh_convention``,
``gen_pos_grid_inside``, ``filter_points_in_mesh`` and ``EDim``.

Selection
---------

A ``MeshSelect`` borrows a ``SimData`` and applies a tuple of operations.
Node and element masks start empty. ``ADD``, ``EXCLUDE`` and ``INTERSECT``
operate in order. Selecting elements leaves the explicit node mask unchanged.
An element block operation uses indices local to the named block. Without a
block name, indices follow the row order of successive connectivity blocks.

``SelectElemBounds`` checks mapped parametric centres, any node, or all
nodes. Bounds are inclusive. Checking the nodes of a curved element gives a
node-based eligibility rule. Use ``SelectElemNormal`` on surface meshes to
test the mapped centre normal against a direction and angular tolerance.

.. code-block:: python

   import pyvale.geomops as geom

   surface = geom.extract_surf_mesh(sim_data)
   selection = geom.MeshSelect(
       source=surface,
       operations=(
           geom.SelectElemNormal(direction=(0.0, 0.0, 1.0), angle_tol=20.0),
           geom.SelectElemBounds(x=(20.0, 40.0), operation=geom.ESelectOp.EXCLUDE),
       ),
   )
   coords, frames = selection.gen_coord_frames(elem_centres=True)

``gen_coord_array()`` returns owning XYZ coordinates. Explicit nodes and
nodes from selected elements are emitted in source node order. Element
centres and subsamples follow in block and element order, with exact duplicate
positions retaining their first occurrence.

Sampling supports VTK-ordered TRI3, TRI6, QUAD4, QUAD8 and QUAD9 surface cells,
and TET4, TET10, HEX8, HEX20 and HEX27 volume cells. Convert legacy mesh node
orders before reference sampling. ``subdivisions=n`` divides each reference
axis into ``n`` intervals and includes the endpoints. Simplex samples are
the integer lattice points with sum at most ``n``. Tensor-product samples
use the full lattice. Mapping these points with the element shape functions
gives isoparametric samples whose physical spacing can vary.

Mounting frames
---------------

On an open mesh, winding defines the normal. Use the outward skin from
``extract_surf_mesh()`` for volume boundaries. Surface frames align local
+Z with the oriented shape-function normal and local +X with the supplied
reference direction projected onto the tangent plane. If the reference
direction is nearly parallel to the normal, the least aligned Cartesian axis
provides the fallback direction. The +Y axis completes a right-handed frame.

Explicit or element-derived nodes use area-weighted nodal normals from the
full surface adjacency. Areas are estimated with five-point Gaussian
quadrature per reference axis. Centres and subsamples use pointwise normals.
Degenerate mappings, ambiguous weighted normals, and coincident samples with
incompatible normals are rejected. At a sharp edge, use either one nodal frame
or move the parametric sample inside the face when a face-specific frame is
needed.

Pass the frame tuple as ``DesignSpace.site_frames={"strain": frames}`` in
the same order as the candidate positions. With site frames present,
``DesignSpace.angles`` supplies local rotations about +Z. SensorOpt composes
the frame and local rotation in that order and returns world-frame rotations in
``SensorData.angles``. This works with jointly searched sites or a fixed layout.

Mixed sources and recipes
-------------------------

Use ``CoordSelect`` for named sources that include XYZ arrays, ``CoordGrid``
and ``MeshSource`` entries. Add or subtract sources with ``SelectCoords``.
Apply final coordinate bounds with ``SelectCoordBounds`` regardless of where
the points originated. An ADD bounds operation selects matching points from
all registered sources. Use XYZ-only output for mixtures that include sources
without surface normals.

``save_selection_recipe()`` writes a versioned JSON recipe and relative
NumPy sidecars. The source mesh sidecars contain coordinates and connectivity
only. Set the length unit and coordinate frame when exporting. The exported
coordinates retain their site order. Optional quaternion arrays use
scalar-last ``(x, y, z, w)`` order. ``load_selection_recipe()`` verifies
file fingerprints; call ``replay()`` to regenerate the exported coordinates
and frames from the recipe. Keep the JSON and sidecars together. Index recipes
depend on the original mesh's row and block order.

``plot_coord_selection()`` and ``plot_mesh_selection()`` return PyVista
plotters. Provide an existing plotter to compose views. For volume meshes,
the selection plot shows shaded cell regions and can clip the displayed
geometry with a plane.

Run the examples with::

   python -m pyvale.examples.geomops.ex01_mixed_selection
   python -m pyvale.examples.geomops.ex02_curved_surface_mounting

Reproducible virtual experiments
--------------------------------

Set ``seed=42`` on ``ExperimentSimulator`` for explicit reproducibility across
sequential, ALL and SPLIT runs. Each scenario, array and virtual experiment combination
gets its own random stream. With no seed, the run draws entropy once.
The simulator copies mutable array and error state for each trial. Custom
errors should keep their mutable state on the error instance and implement
``reseed()`` for all their RNGs.

SensorOpt uses separate physics and measurement streams. Repeating the same
candidate within a run uses the same measurement streams. Reordering candidate
evaluation leaves those streams unchanged; input scenario and array order is
part of the reproducibility contract. Use a fresh experiment with an independent
seed when assessing uncertainty for the final design.
