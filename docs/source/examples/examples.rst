.. _examples_all:

Examples
========

Choose a module to explore its examples. Each collection starts with a
quickstart and progresses to more detailed workflows.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Basic Sensor Simulation

      Build virtual sensor arrays, model measurement uncertainty and run
      repeated experiments.

      +++

      :doc:`Basic examples <examples_basics_sensorsim>`

   .. grid-item-card:: Sensor Optimisation

      Design sensor placement, sampling times and gauge orientations, then
      compare layouts under measurement and physics uncertainty.

      +++

      :doc:`Sensor optimisation examples <examples_sensoropt>`

   .. grid-item-card:: DIC

      Define regions of interest, analyse 2D and stereo images, and calculate
      displacement and strain.

      +++

      :doc:`DIC examples <examples_dic>`

   .. grid-item-card:: Render 3D

      Generate synthetic camera images with Riley or Blender. Configure
      scenes, cameras and imaging effects, and control texture mapping.

      +++

      :doc:`Rendering examples <examples_render3d>` ·
      :doc:`UV mapping examples <examples_renderuvs>`

   .. grid-item-card:: Virtual Fields Method

      .. image:: /_static/vfm_yield_strength.png
         :alt: Identified yield strength in four slices of a synthetic tensile specimen
         :height: 145px
         :align: center
         :target: examples_vfm.html

      Identify homogeneous and spatially varying material properties from
      a synthetic tensile experiment.

      +++

      :doc:`VFM examples <examples_vfm>`

   .. grid-item-card:: Validation

      Compare simulation predictions with experimental measurements and
      analyse uncertainty in validation metrics.

      +++

      :doc:`Validation examples <examples_valid>`

   .. grid-item-card:: Extended Sensor Simulation

      Explore custom data and more detailed error models.

      +++

      :doc:`Extended examples <examples_ext_sensorsim>`

   .. grid-item-card:: Mooseherder

      Use Rabbit FEM and Mooseherder to run simulations, generate meshes,
      orchestrate parameter sweeps and fit simulation parameters.

      +++

      :doc:`Simulation examples <examples_mooseherder>`

   .. grid-item-card:: Data I/O

      Load experimental sensor traces and probabilistic simulation samples.

      +++

      :doc:`Data I/O examples <examples_dataio>`

.. toctree::
   :hidden:
   :maxdepth: 2

   examples_basics_sensorsim
   examples_sensoropt
   examples_dic
   examples_render3d
   examples_vfm
   examples_valid
   examples_ext_sensorsim
   examples_mooseherder
   examples_dataio
