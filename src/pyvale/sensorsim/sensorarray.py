# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Self, TypeVar

import numpy as np

from pyvale.sensorsim.errorintegrator import ErrIntegrator, _copy_error_integrator
from pyvale.sensorsim.field import IField
from pyvale.sensorsim.fieldsamplerinterface import IFieldSampler
from pyvale.sensorsim.fieldscalar import FieldScalar
from pyvale.sensorsim.fieldtensor import FieldTensor
from pyvale.sensorsim.fieldvector import FieldVector
from pyvale.sensorsim.sensordata import SensorData
from pyvale.sensorsim.sensordescriptor import DescriptorFactory, SensorDescriptor


# TODO: when cameras, line, area and volume sensors are implemented this will
# need to be refactored.
class ISensorArray(ABC):
    @abstractmethod
    def get_sensor_data(self) -> SensorData:
        ...

    @abstractmethod
    def set_sensor_data(self, sensor_data: SensorData) -> None:
        ...

    @abstractmethod
    def set_field_sampler(self, sampler: IFieldSampler) -> None:
        ...

    @abstractmethod
    def new_unrun(self, *, sensor_data: SensorData, field: IField) -> Self:
        ...

    @abstractmethod
    def get_error_integrator(self) -> ErrIntegrator | None:
        ...

    @abstractmethod
    def set_error_integrator(self, integrator: ErrIntegrator | None) -> None:
        ...

    @abstractmethod
    def get_channel_keys(self) -> tuple[str, ...]:
        ...

    @abstractmethod
    def get_measurement_shape(self) -> tuple[int, int, int]:
        ...

    @abstractmethod
    def get_field(self) -> IField:
        ...

    @abstractmethod
    def get_truth(self) -> np.ndarray:
        ...

    @abstractmethod
    def get_errors_systematic(self) -> np.ndarray | None:
        ...

    @abstractmethod
    def get_errors_random(self) -> np.ndarray | None:
        ...

    @abstractmethod
    def get_errors_total(self) -> np.ndarray | None:
        ...

    @abstractmethod
    def sim_measurements(self) -> np.ndarray:
        ...

    @abstractmethod
    def get_measurements(self) -> np.ndarray:
        ...


def _resolve_sensor_descriptor(
    field: IField, descriptor: SensorDescriptor | None
) -> SensorDescriptor:
    if descriptor is not None:
        return descriptor

    if isinstance(field, FieldScalar):
        return DescriptorFactory.scalar()

    if isinstance(field, FieldVector):
        return DescriptorFactory.vector()

    if isinstance(field, FieldTensor):
        return DescriptorFactory.tensor(field.get_spatial_dims())

    return SensorDescriptor()


def resolve_sample_times(sensor_data: SensorData, field: IField) -> np.ndarray:
    if sensor_data.sample_times is not None:
        return sensor_data.sample_times

    return field.get_time_steps()


def _get_measurement_shape(
    sensor_data: SensorData, field: IField, *, num_channels: int | None = None
) -> tuple[int, int, int]:
    positions = sensor_data.positions
    if positions is None or positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("Sensor positions must have shape (num_sensors, 3).")

    sample_times = resolve_sample_times(sensor_data, field)
    if sample_times.ndim != 1:
        raise ValueError("Sensor sample times must be one-dimensional.")

    if num_channels is None:
        num_channels = len(field.get_all_components())

    return len(positions), num_channels, len(sample_times)


def _prepare_array_configuration(
    *,
    sensor_data: SensorData,
    field: IField,
    previous_field: IField,
    error_integrator: ErrIntegrator | None,
    num_channels: int | None = None,
) -> tuple[SensorData, ErrIntegrator | None]:
    measurement_shape = _get_measurement_shape(sensor_data, field, num_channels=num_channels)
    updated_data = deepcopy(sensor_data)

    if error_integrator is not None:
        if field is not previous_field:
            error_integrator = _copy_error_integrator(
                error_integrator,
                sensor_data=updated_data,
                measurement_shape=measurement_shape,
                field_memo={id(previous_field): field},
            )
        else:
            error_integrator.set_sensor_data(
                updated_data, measurement_shape=measurement_shape
            )

    return updated_data, error_integrator


_SensorArrayT = TypeVar("_SensorArrayT", bound=ISensorArray)


def copy_sensor_array(
    array: _SensorArrayT,
    *,
    sensor_data: SensorData | None = None,
    sampler: IFieldSampler | None = None,
    seed: int | None = None,
) -> _SensorArrayT:
    original_field = array.get_field()
    field = original_field if sampler is None else original_field.with_sampler(sampler)

    if sensor_data is None:
        sensor_data = array.get_sensor_data()
    working = array.new_unrun(sensor_data=sensor_data, field=field)

    integrator = array.get_error_integrator()
    if integrator is not None:
        working_integrator = _copy_error_integrator(
            integrator,
            sensor_data=sensor_data,
            measurement_shape=working.get_measurement_shape(),
            field_memo={id(original_field): field},
        )

        if seed is not None:
            working_integrator.reseed_error_chain(seed)

        working.set_error_integrator(working_integrator)

    return working
