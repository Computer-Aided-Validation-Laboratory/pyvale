# ==============================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ==============================================================================

import copy
from typing import Self

import numpy as np

from pyvale.sensorsim.errorintegrator import ErrIntegrator, ErrIntOpts, ErrOnChannels
from pyvale.sensorsim.errorsimulator import IErrSimulator
from pyvale.sensorsim.field import IField
from pyvale.sensorsim.fieldsampler import sample_field_with_sensor_data
from pyvale.sensorsim.fieldsamplerinterface import IFieldSampler
from pyvale.sensorsim.sensorarray import (
    ISensorArray,
    _get_measurement_shape,
    _prepare_array_configuration,
    _resolve_sensor_descriptor,
)
from pyvale.sensorsim.sensorchannels import (
    ChannelSelector,
    SensorChannel,
    _SensorChannels,
)
from pyvale.sensorsim.sensordata import SensorData
from pyvale.sensorsim.sensordescriptor import SensorDescriptor


class SensorsPoint(ISensorArray):
    __slots__ = (
        "_channel_spec",
        "_channels",
        "_descriptor",
        "_error_integrator",
        "_field",
        "_measurements",
        "_sensor_data",
        "_truth",
    )

    def __init__(
        self,
        sensor_data: SensorData,
        field: IField,
        descriptor: SensorDescriptor | None = None,
        *,
        channels: tuple[SensorChannel, ...] | None = None,
    ) -> None:
        self._sensor_data = copy.deepcopy(sensor_data)
        self._field = field
        self._channel_spec = channels
        self._channels = None if channels is None else _SensorChannels(field, channels)
        self._error_integrator = None

        self._descriptor = _resolve_sensor_descriptor(field, descriptor)

        self._truth = None
        self._measurements = None

    def get_descriptor(self) -> SensorDescriptor:
        return self._descriptor

    def get_sensor_data(self) -> SensorData:
        return copy.deepcopy(self._sensor_data)

    def set_sensor_data(self, sensor_data: SensorData) -> None:
        self._apply_configuration(sensor_data=sensor_data, field=self._field)

    def set_field_sampler(self, sampler: IFieldSampler) -> None:
        field = self._field.with_sampler(sampler)
        self._apply_configuration(sensor_data=self._sensor_data, field=field)

    def _apply_configuration(self, *, sensor_data: SensorData, field: IField) -> None:
        updated_data, error_integrator = _prepare_array_configuration(
            sensor_data=sensor_data,
            field=field,
            previous_field=self._field,
            error_integrator=self._error_integrator,
            num_channels=len(self.get_channel_keys()),
        )

        self._sensor_data = updated_data
        self._field = field
        self._error_integrator = error_integrator
        self._truth = None
        self._measurements = None

    def new_unrun(self, *, sensor_data: SensorData, field: IField) -> Self:
        return type(self)(
            sensor_data=sensor_data,
            field=field,
            descriptor=copy.deepcopy(self._descriptor),
            channels=self._channel_spec,
        )

    def get_measurement_shape(self) -> tuple[int, int, int]:
        return _get_measurement_shape(
            self._sensor_data, self._field, num_channels=len(self.get_channel_keys())
        )

    def get_channel_keys(self) -> tuple[str, ...]:
        if self._channels is None:
            return self._field.get_all_components()

        return self._channels.keys

    def get_channel_index(self, channel: ChannelSelector) -> int:
        if not isinstance(channel, str):
            keys = (
                () if self._channels is None else self._channels.groups.get(channel, ())
            )
            if len(keys) != 1:
                raise ValueError(f"{channel!r} does not identify one reported channel.")
            channel = keys[0]

        return self.get_channel_keys().index(channel)

    def get_channel_label(self, channel: ChannelSelector) -> str:
        key = self.get_channel_keys()[self.get_channel_index(channel)]
        component_keys = self._field.get_all_components()
        if key in component_keys:
            return self._descriptor.create_label(component_keys.index(key))

        label = key.replace("_", " ").capitalize()
        if self._descriptor.units:
            label += rf" [${self._descriptor.units}$]"
        return label

    def sample_channels(self, sensor_data: SensorData) -> np.ndarray:
        values = sample_field_with_sensor_data(self._field, sensor_data)
        if self._channels is not None:
            values = self._channels.apply(values)

        return values

    def get_field(self) -> IField:
        return self._field

    def calc_truth(self) -> np.ndarray:
        self._truth = self.sample_channels(self._sensor_data)

        return self._truth

    def get_truth(self) -> np.ndarray:
        if self._truth is None:
            self._truth = self.calc_truth()

        return self._truth

    def get_error_integrator(self) -> ErrIntegrator | None:
        return self._error_integrator

    def set_error_integrator(self, integrator: ErrIntegrator | None) -> None:
        self._error_integrator = integrator
        self._measurements = None

    def set_error_chain(
        self,
        err_chain: list[IErrSimulator | ErrOnChannels] | None,
        err_int_opts: ErrIntOpts | None = None,
    ) -> None:
        integrator = None
        if err_chain is not None:
            integrator = ErrIntegrator(
                err_chain,
                self._sensor_data,
                self.get_measurement_shape(),
                err_int_opts,
                channel_keys=self.get_channel_keys(),
                channel_groups=None
                if self._channels is None
                else self._channels.groups,
            )

        self.set_error_integrator(integrator)

    def get_errors_systematic(self) -> np.ndarray | None:
        if self._error_integrator is None:
            return None

        return self._error_integrator.get_errs_systematic()

    def get_errors_random(self) -> np.ndarray | None:
        if self._error_integrator is None:
            return None

        return self._error_integrator.get_errs_random()

    def get_errors_total(self) -> np.ndarray | None:
        if self._error_integrator is None:
            return None

        return self._error_integrator.get_errs_total()

    def sim_measurements(self) -> np.ndarray:
        truth = self.get_truth()
        if self._error_integrator is None:
            self._measurements = truth
        else:
            project = None if self._channels is None else self._channels.apply
            errors = self._error_integrator.calc_errors_from_chain(
                truth, project_channels=project
            )
            self._measurements = truth + errors

        return self._measurements

    def get_measurements(self) -> np.ndarray:
        if self._measurements is None:
            self._measurements = self.sim_measurements()

        return self._measurements
