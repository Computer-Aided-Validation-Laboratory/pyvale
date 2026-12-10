# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

"""
Analytic thermomechanical block (3D)
=================================

Apply thermocouples and strain gauges to a heated block under bending.
The field functions are evaluated directly at each sensor and sample time.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pyvista as pv

import pyvale.geomops as geom
import pyvale.sensorsim as sens

# %%
# 1. Define the field functions and their domain
# ----------------------------------------------

reference_temperature: float = 20.0  # Degrees Celsius
thermal_expansion: float = 12e-6  # Strain per degree Celsius
poisson_ratio: float = 0.3
duration: float = 8.0  # Seconds
default_times: npt.NDArray[np.float64] = np.linspace(0.0, duration, 33)
bounds: sens.FieldSampleBounds = sens.FieldSampleBounds(
    x=(0.0, 100.0), y=(0.0, 60.0), z=(0.0, 30.0), time=(0.0, duration)
)


def evaluate_temperature(
    points: npt.NDArray[np.float64], times: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return temperature with shape (point, 1, time)."""
    temperature_rise = (
        15.0 + 0.4 * points[:, 0] + 0.2 * points[:, 1] + 0.3 * points[:, 2]
    )
    heating = 1.0 - np.exp(-times / 2.0)
    temperature = reference_temperature + temperature_rise[:, None] * heating

    return temperature[:, None, :]


def evaluate_strain(
    points: npt.NDArray[np.float64], times: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return normal strains followed by tensor shear strains."""
    temperature = evaluate_temperature(points, times)[:, 0, :]
    expansion = thermal_expansion * (temperature - reference_temperature)

    # A prescribed bending strain varies linearly through the width.
    bending = 400e-6 * (points[:, 1, None] / 30.0 - 1.0) * (times / duration)
    axial = expansion + bending
    transverse = expansion - poisson_ratio * bending
    shear = np.zeros_like(axial)

    return np.stack((axial, transverse, transverse, shear, shear, shear), axis=1)


# %%
# 2. Build thermocouples and strain gauges from the analytic samplers
# ------------------------------------------------------------------

temperature_field: sens.FieldScalar = sens.FieldScalar(
    sens.FieldSampleAnalytic(
        evaluate=evaluate_temperature,
        default_times=default_times,
        num_components=1,
        bounds=bounds,
    ),
    comp_key="temperature",
    spatial_dims=geom.EDim.THREED,
)
strain_field: sens.FieldTensor = sens.FieldTensor(
    sens.FieldSampleAnalytic(
        evaluate=evaluate_strain,
        default_times=default_times,
        num_components=6,
        bounds=bounds,
    ),
    norm_comp_keys=("strain_xx", "strain_yy", "strain_zz"),
    dev_comp_keys=("strain_xy", "strain_xz", "strain_yz"),
    spatial_dims=geom.EDim.THREED,
)

# Two thermocouples are embedded. The strain gauges sit on the top face.
thermocouples: sens.SensorsPoint = sens.SensorsPoint(
    sens.SensorData(
        positions=np.array(
            [[22.0, 15.0, 30.0], [50.0, 34.0, 18.0], [80.0, 42.0, 26.0]]
        ),
        sample_times=np.linspace(0.0, duration, 27),
    ),
    temperature_field,
    sens.DescriptorFactory.temperature(),
)
strain_gauges: sens.SensorsPoint = sens.SensorsPoint(
    sens.SensorData(
        positions=np.array([[22.0, 12.0, 30.0], [58.0, 25.0, 30.0], [82.0, 46.0, 30.0]])
    ),
    strain_field,
    sens.DescriptorFactory.strain(geom.EDim.THREED),
)

thermocouples.set_error_chain([sens.ErrRandGen(sens.GenNormal(std=0.25, seed=123))])
strain_gauges.set_error_chain([sens.ErrRandGen(sens.GenNormal(std=5e-6, seed=456))])
temperature_measurements: np.ndarray = thermocouples.sim_measurements()
strain_measurements: np.ndarray = strain_gauges.sim_measurements()

# %%
# 3. Plot the field, sensor locations and acquired time traces
# ------------------------------------------------------------

# Geometry is used only to draw the field. It is never attached to the samplers.
display_grid: pv.StructuredGrid = pv.StructuredGrid(
    *np.meshgrid(
        np.linspace(0.0, 100.0, 41),
        np.linspace(0.0, 60.0, 25),
        np.linspace(0.0, 30.0, 13),
        indexing="ij",
    )
)
output_path: Path = Path.cwd() / "pyvale-output" / "ext_ex6b_analytic_thermmech3d"
output_path.mkdir(parents=True, exist_ok=True)

plot_inputs: dict[str, tuple[sens.SensorsPoint, str]] = {
    "temperature": (thermocouples, "temperature"),
    "axial_strain": (strain_gauges, "strain_xx"),
}
for name, (array, component) in plot_inputs.items():
    plotter: pv.Plotter = sens.plot_point_sensors_on_field(
        array,
        component,
        display_grid=display_grid,
        sample_time=6.23,
        opacity=0.55,
        vis_opts=sens.VisOptsSimSensors(
            interactive=False,
            camera_position="iso",
            show_edges=False,
            sens_label_font_size=14,
            sens_point_size=12.0,
        ),
    )
    plotter.screenshot(output_path / f"{name}_sensor_locations.png")
    plotter.close()

    figure, _ = sens.plot_time_traces(array, comp_key=component)
    figure.savefig(output_path / f"{name}_traces.png", dpi=160)
    plt.close(figure)
