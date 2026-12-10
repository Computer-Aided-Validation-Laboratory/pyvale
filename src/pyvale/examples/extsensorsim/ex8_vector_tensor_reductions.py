# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Vector and tensor measurement channels
======================================

Report derived displacement and strain channels on the plate with a hole.
Apply acquisition perturbations to the array, and noise to individual readings.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

import pyvale.data as dataset
import pyvale.dataio as io
import pyvale.geomops as geom
import pyvale.mooseherder as mh
import pyvale.sensorsim as sens

# %%
# 1. Load the plate and define the two source fields
# -------------------------------------------------

data_path: Path = dataset.mechanical_2d_path()
sim_data: io.SimData = mh.ExodusLoader(data_path).load_all_sim_data()
displacement_field: sens.FieldVector = sens.FieldVector(
    sim_data, comp_keys=("disp_x", "disp_y"), spatial_dims=geom.EDim.TWOD
)
strain_field: sens.FieldTensor = sens.FieldTensor(
    sim_data,
    norm_comp_keys=("strain_xx", "strain_yy"),
    dev_comp_keys=("strain_xy",),
    spatial_dims=geom.EDim.TWOD,
)

# %%
# 2. Report magnitude only, or combine it with a signed projection
# --------------------------------------------------------------

displacement_data = sens.SensorData(
    positions=np.array([[25.0, 30.0, 0.0], [75.0, 120.0, 0.0]])
)
magnitude_sensor = sens.SensorsPoint(
    displacement_data,
    displacement_field,
    sens.DescriptorFactory.displacement(),
    channels=(sens.EVecReduce.MAGNITUDE,),
)
# This scatter is specified in millimetres of reported displacement magnitude.
magnitude_sensor.set_error_chain([sens.ErrRandGen(sens.GenNormal(std=1e-4, seed=123))])
magnitude_measurements: np.ndarray = magnitude_sensor.sim_measurements()

displacement_sensors = sens.SensorsPoint(
    displacement_data,
    displacement_field,
    sens.DescriptorFactory.displacement(),
    channels=(
        sens.EVecReduce.MAGNITUDE,
        sens.VecProjection(direction=(1.0, 1.0), name="diagonal_displacement"),
    ),
)
displacement_sensors.set_error_chain(
    [
        sens.ErrOnChannels(
            channels=("diagonal_displacement",),
            errors=(sens.ErrRandGen(sens.GenNormal(std=2e-4, seed=456)),),
        ),
    ]
)
displacement_measurements: np.ndarray = displacement_sensors.sim_measurements()

# %%
# 3. Mix raw and derived tensor channels with channel-specific errors
# -----------------------------------------------------------------

strain_data = sens.SensorData(
    positions=np.array([[35.0, 75.0, 0.0], [65.0, 75.0, 0.0]])
)
strain_sensors = sens.SensorsPoint(
    strain_data,
    strain_field,
    sens.DescriptorFactory.strain(geom.EDim.TWOD),
    channels=(
        "strain_yy",
        sens.ETensReduce.PRINCIPAL_MAX,
        sens.ETensReduce.PRINCIPAL_MIN,
        sens.ETensReduce.PRINCIPAL_VALUES,
        sens.ETensReduce.TRACE,
        sens.ETensReduce.MEAN_NORMAL,
        sens.ETensReduce.DEVIATORIC_MAGNITUDE,
    ),
)
# A mounting offset changes the field sampled by all the reported channels.
mounting_error = sens.ErrFieldData(
    pos_offset_xyz=np.array([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]])
)
strain_sensors.set_error_chain(
    [
        sens.ErrSysField(strain_field, mounting_error),
        sens.ErrSysOffset(offset=2e-6),
        sens.ErrOnChannels(
            channels=("strain_yy",),
            errors=(sens.ErrRandGen(sens.GenNormal(std=5e-6, seed=789)),),
        ),
        sens.ErrOnChannels(
            channels=(sens.ETensReduce.PRINCIPAL_MAX,),
            errors=(sens.ErrRandGen(sens.GenNormal(std=8e-6, seed=987)),),
        ),
    ]
)

strain_measurements: np.ndarray = strain_sensors.sim_measurements()
print(f"Magnitude-only measurement shape: {magnitude_measurements.shape}")
print(f"Displacement channels: {displacement_sensors.get_channel_keys()}")
print(f"Strain channels: {strain_sensors.get_channel_keys()}")

# %%
# 4. Show the sensor positions and selected reported time traces
# -------------------------------------------------------------

output_path: Path = Path.cwd() / "pyvale-output" / "ext_ex8_vector_tensor_reductions"
output_path.mkdir(parents=True, exist_ok=True)

# Maps show the source field. Time traces show the selected instrument channels.
for name, array, component in (
    ("displacement", displacement_sensors, "disp_x"),
    ("strain", strain_sensors, "strain_yy"),
):
    plotter: pv.Plotter = sens.plot_point_sensors_on_sim(
        array,
        component,
        vis_opts=sens.VisOptsSimSensors(
            interactive=False, show_edges=False, sens_label_font_size=14
        ),
    )
    plotter.screenshot(output_path / f"{name}_sensor_locations.png")
    plotter.close()

for array, channel in (
    (magnitude_sensor, "magnitude"),
    (displacement_sensors, "diagonal_displacement"),
    (strain_sensors, "strain_yy"),
    (strain_sensors, "principal_max"),
):
    figure, _ = sens.plot_time_traces(array, comp_key=channel)
    figure.savefig(output_path / f"{channel}_traces.png", dpi=160)
    plt.close(figure)
