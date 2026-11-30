from pathlib import Path

import numpy as np

import pyvale.data as dataset
import pyvale.geomops as geom
import pyvale.mooseherder as mh
import pyvale.sensoropt as opt
import pyvale.sensorsim as sens
from pyvale.dataio import SimData

STRAIN_NORMAL = ("strain_xx", "strain_yy", "strain_zz")
STRAIN_SHEAR = ("strain_xy", "strain_xz", "strain_yz")
SENSOR_SCALES = {"temperature": 40.0, "strain": 250e-6}


def load_monoblock_cases(*, include_perturbed: bool = False) -> dict[str, SimData]:
    paths = dataset.thermomechanical_3d_experiment_paths()
    names = ("nominal", "perturbed") if include_perturbed else ("nominal",)
    return {
        name: geom.scale_length_units(
            scale=1000.0,
            sim_data=mh.ExodusLoader(path).load_all_sim_data(),
            disp_keys=("disp_x", "disp_y", "disp_z"),
        )
        for name, path in zip(names, paths[: len(names)], strict=True)
    }


def build_mounting_lines(num_points: int) -> dict[str, np.ndarray]:
    # Two exposed lines on the monoblock at z = 12 mm. Columns are world XYZ.
    y_positions = np.linspace(3.0, 30.0, num_points)
    return {
        key: np.column_stack(
            (np.full(num_points, x), y_positions, np.full(num_points, 12.0))
        )
        for key, x in (("temperature", 12.5), ("strain", 9.4))
    }


def build_monoblock_arrays(
    case: SimData, installed: dict[str, np.ndarray], sample_times: np.ndarray
) -> dict[str, sens.SensorsPoint]:
    return {
        "temperature": sens.SensorsPoint(
            sens.SensorData(
                positions=installed["temperature"], sample_times=sample_times
            ),
            sens.FieldScalar(case, "temperature", geom.EDim.THREED),
            sens.DescriptorFactory.temperature(),
        ),
        "strain": sens.SensorsPoint(
            sens.SensorData(positions=installed["strain"], sample_times=sample_times),
            sens.FieldTensor(case, STRAIN_NORMAL, STRAIN_SHEAR, geom.EDim.THREED),
            sens.DescriptorFactory.strain(geom.EDim.THREED),
            channels=("strain_yy",),
        ),
    }


def build_monoblock_objectives(
    targets: dict[str, np.ndarray],
    sample_times: np.ndarray,
    *,
    reduction: opt.EvalStrat | None = None,
) -> tuple[opt.ObjTerm, ...]:
    return tuple(
        opt.ObjTerm(
            label=component,
            objective=opt.ObjFieldRecon(
                target_positions=targets[key],
                target_times=sample_times,
                reference_field=component,
                sensor_keys=(key,),
                component_index=0,
            ),
            normalisation=opt.ObjNormAffine(gain=1.0 / SENSOR_SCALES[key]),
            eval_strat=reduction,
        )
        for key, component in (("temperature", "temperature"), ("strain", "strain_yy"))
    )


def save_monoblock_layout_image(
    array: sens.SensorsPoint,
    layouts: dict[str, sens.SensorData],
    path: Path,
) -> None:
    plotter = sens.plot_sim_mesh(
        array.get_field().get_sim_data(),
        geom.EDim.THREED.value,
        vis_opts=sens.VisOptsSimSensors(
            interactive=False, show_edges=False, window_size_px=(800, 600)
        ),
    )
    try:
        for key, colour in (("temperature", "orange"), ("strain", "royalblue")):
            points = layouts[key].positions
            assert points is not None
            plotter.add_points(
                points,
                color=colour,
                render_points_as_spheres=True,
                point_size=16,
            )
        plotter.camera_position = "iso"
        plotter.screenshot(path)
    finally:
        plotter.close()
