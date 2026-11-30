# ==============================================================================
# . the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from .camera import CameraBasic2D
from .cameratools import CameraTools
from .enums import (
    EExpSimKeys,
    ETimeInterp,
)
from .errordriftcalc import (
    DriftConstant,
    DriftLinear,
    DriftPolynomial,
    IDriftCalculator,
)
from .errorintegrator import (
    ErrIntegrator,
    ErrIntOpts,
    ErrOnChannels,
)
from .errorrand import (
    ErrRandGen,
    ErrRandGenPercent,
)
from .errorsimulator import (
    EErrDep,
    EErrType,
    IErrSimulator,
)
from .errorsyscalib import ErrSysCalibration
from .errorsysdep import (
    ERoundMethod,
    ErrSysDigitisation,
    ErrSysRoundOff,
    ErrSysSaturation,
)
from .errorsysfield import (
    ErrFieldData,
    ErrSysField,
)
from .errorsysindep import (
    ErrSysGen,
    ErrSysGenPercent,
    ErrSysOffset,
    ErrSysOffsetPercent,
)
from .exceptions import (
    ExpSimError,
    VisError,
)
from .experimentsimio import (
    load_exp_sim_data,
    save_exp_sim_data,
)
from .experimentsimulator import (
    EExpSimPara,
    ExperimentSimulator,
    ExpSimSaveKeys,
)
from .experimentstats import (
    ExpSimStats,
    calc_exp_sim_stats,
    calc_sensor_array_stats,
)
from .field import (
    IField,
    build_sim_data_sampler,
)
from .fieldconverter import simdata_to_pyvista_interp
from .fieldinterpmesh import FieldInterpMesh
from .fieldinterppoints import FieldInterpPoints
from .fieldsampleanalytic import (
    FieldSampleAnalytic,
    FieldSampleBounds,
)
from .fieldsampler import sample_field_with_sensor_data
from .fieldsamplerinterface import (
    FieldFunc,
    IFieldSampler,
    interp_to_sample_time,
)
from .fieldscalar import FieldScalar
from .fieldtensor import FieldTensor
from .fieldtransform import (
    transform_tensor_2d,
    transform_tensor_2d_batch,
    transform_tensor_3d,
    transform_tensor_3d_batch,
    transform_vector_2d,
    transform_vector_2d_batch,
    transform_vector_3d,
    transform_vector_3d_batch,
    validate_rotation_planar_2d,
)
from .fieldvector import FieldVector
from .generatorsrandom import (
    GenBeta,
    GenChiSquare,
    GenDirichlet,
    GenExponential,
    GenF,
    GenGamma,
    GenLogNormal,
    GenNormal,
    GenStandardT,
    GenTriangular,
    GenUniform,
    IGenRandom,
)
from .integratortype import EIntSpatialType
from .sensorarray import (
    ISensorArray,
    copy_sensor_array,
    resolve_sample_times,
)
from .sensorchannels import (
    ChannelSelector,
    ETensReduce,
    EVecReduce,
    SensorChannel,
    VecProjection,
)
from .sensordata import SensorData
from .sensordescriptor import (
    DescriptorFactory,
    SensorDescriptor,
)
from .sensorlayoutio import (
    load_sensor_layout,
    save_sensor_layout,
)
from .sensorspoint import SensorsPoint
from .sensortools import print_measurements
from .simtools import (
    print_dataclass_fields,
    print_dimensions,
    print_sim_data,
    scale_nodal_fields,
)
from .visualexpplotter import plot_exp_traces
from .visualimagedef import ImageDefDiags
from .visualimages import (
    plot_field_image,
    plot_measurement_image,
)
from .visualopts import (
    EAnimationType,
    EExpVisBounds,
    EExpVisCentre,
    EImageType,
    PlotOptsGeneral,
    TraceOptsExperiment,
    TraceOptsSensor,
    VisOptsAnimation,
    VisOptsImageSave,
    VisOptsSimSensors,
)
from .visualsimanimator import animate_sim_with_sensors
from .visualsimsensors import (
    add_sensor_points_nom,
    add_sensor_points_pert,
    add_sim_field,
    plot_point_sensors_on_field,
    plot_point_sensors_on_sim,
    plot_sim_data,
    plot_sim_mesh,
)
from .visualtools import (
    create_pv_plotter,
    get_colour_lims,
    save_pv_image,
    set_animation_writer,
)
from .visualtraceanimator import animate_trace_with_sensors
from .visualtraceplotter import plot_time_traces

__all__ = [
    "CameraBasic2D",
    "CameraTools",
    "ChannelSelector",
    "DescriptorFactory",
    "DriftConstant",
    "DriftLinear",
    "DriftPolynomial",
    "EAnimationType",
    "EErrDep",
    "EErrType",
    "EExpSimKeys",
    "EExpSimPara",
    "EExpVisBounds",
    "EExpVisCentre",
    "EImageType",
    "EIntSpatialType",
    "ERoundMethod",
    "ETensReduce",
    "ETimeInterp",
    "EVecReduce",
    "ErrFieldData",
    "ErrIntOpts",
    "ErrIntegrator",
    "ErrOnChannels",
    "ErrRandGen",
    "ErrRandGenPercent",
    "ErrSysCalibration",
    "ErrSysDigitisation",
    "ErrSysField",
    "ErrSysGen",
    "ErrSysGenPercent",
    "ErrSysOffset",
    "ErrSysOffsetPercent",
    "ErrSysRoundOff",
    "ErrSysSaturation",
    "ExpSimError",
    "ExpSimSaveKeys",
    "ExpSimStats",
    "ExperimentSimulator",
    "FieldFunc",
    "FieldInterpMesh",
    "FieldInterpPoints",
    "FieldSampleAnalytic",
    "FieldSampleBounds",
    "FieldScalar",
    "FieldTensor",
    "FieldVector",
    "GenBeta",
    "GenChiSquare",
    "GenDirichlet",
    "GenExponential",
    "GenF",
    "GenGamma",
    "GenLogNormal",
    "GenNormal",
    "GenStandardT",
    "GenTriangular",
    "GenUniform",
    "IDriftCalculator",
    "IErrSimulator",
    "IField",
    "IFieldSampler",
    "IGenRandom",
    "ISensorArray",
    "ImageDefDiags",
    "PlotOptsGeneral",
    "SensorChannel",
    "SensorData",
    "SensorDescriptor",
    "SensorsPoint",
    "TraceOptsExperiment",
    "TraceOptsSensor",
    "VecProjection",
    "VisError",
    "VisOptsAnimation",
    "VisOptsImageSave",
    "VisOptsSimSensors",
    "add_sensor_points_nom",
    "add_sensor_points_pert",
    "add_sim_field",
    "animate_sim_with_sensors",
    "animate_trace_with_sensors",
    "build_sim_data_sampler",
    "calc_exp_sim_stats",
    "calc_sensor_array_stats",
    "copy_sensor_array",
    "create_pv_plotter",
    "get_colour_lims",
    "interp_to_sample_time",
    "load_exp_sim_data",
    "load_sensor_layout",
    "plot_exp_traces",
    "plot_field_image",
    "plot_measurement_image",
    "plot_point_sensors_on_field",
    "plot_point_sensors_on_sim",
    "plot_sim_data",
    "plot_sim_mesh",
    "plot_time_traces",
    "print_dataclass_fields",
    "print_dimensions",
    "print_measurements",
    "print_sim_data",
    "resolve_sample_times",
    "sample_field_with_sensor_data",
    "save_exp_sim_data",
    "save_pv_image",
    "save_sensor_layout",
    "scale_nodal_fields",
    "set_animation_writer",
    "simdata_to_pyvista_interp",
    "transform_tensor_2d",
    "transform_tensor_2d_batch",
    "transform_tensor_3d",
    "transform_tensor_3d_batch",
    "transform_vector_2d",
    "transform_vector_2d_batch",
    "transform_vector_3d",
    "transform_vector_3d_batch",
    "validate_rotation_planar_2d",
]
