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
from pyvale.sensorsim.sensorchannels import ChannelSelector, SensorChannel, _SensorChannels
from pyvale.sensorsim.sensordata import SensorData
from pyvale.sensorsim.sensordescriptor import SensorDescriptor


class SensorsPoint(ISensorArray):
    """A class for creating arrays of point sensors applied to a simulated
    physical field. Examples include: thermocouples used to measure temperature
    (a scalar field) or strain gauges used to measure strain (a tensor field).
    Implements the ISensorArray interface.

    This class uses the `pyvale` sensor measurement simulation model. Here a
    measurement is taken as: measurement = truth + random errors + systematic
    errors. The truth value for each sensor is interpolated from the physical
    field (an implementation of the `IField` interface, nominally a
    `FieldScalar`, `FieldVector` or `FieldTensor` object).

    The random and systematic errors are calculated by a user specified error
    integrator (`ErrIntegrator` class). This class contains a chain of different
    types of user selected errors (implementations of the `IErrSimulator`
    interface). Further information can be found in the `ErrIntegrator` class
    and in implementations of the `IErrSimulator` interface.

    In `pyvale`, function and methods with `sim` or `calc` in their name will 
    cause probability distributions to be resampled and any additional 
    calculations, such as interpolation, to be performed. Functions and methods 
    with `get` in the name will directly return the previously calculated values 
    without any computationally intensive calculations.

    Calling the class method `sim_measurements()` will create and return an
    array of simulated sensor measurements with the following shape=(num_sensors
    ,num_field_component,num_time_steps). When calling `sim_measurements()` all
    sensor errors that are based on probability distributions are resampled and
    any required interpolations are performed (e.g. a random perturbation of the
    sensor positions requiring interpolation at the perturbed sensor location).

    Calling the class method `get_measurements()` just returns the previously
    calculated set of sensor measurements without resampling of probability.
    Distributions.

    Without an error integrator this class can be used for interpolating
    simulated physical fields quickly using finite element shape functions or 
    mesh-free linear interpolation based on Delaunay triangulation.
    """

    __slots__ = ("_field","_descriptor","_sensor_data","_truth","_measurements",
                 "_error_integrator", "_channel_spec", "_channels")

    def __init__(self,
                 sensor_data: SensorData,
                 field: IField,
                 descriptor: SensorDescriptor | None = None,
                 *,
                 channels: tuple[SensorChannel, ...] | None = None,
                 ) -> None:
        """
        Parameters
        ----------
        sensor_data : SensorData
            Specifies sensor array parameters including: positions, sample times
            , angles, and area averaging. See the `SensorData` dataclass for
            details.
        field : IField
            The simulated physical field that the sensors will samples from.
            This is normally a `FieldScalar`, `FieldVector` or `FieldTensor`.
        descriptor : SensorDescriptor | None, optional
            Contains descriptive information about the sensor array for display
            and visualisations, by default None.
        channels : tuple[SensorChannel, ...] | None, optional
            Ordered raw component names and reductions to report. By default,
            report every field component in field order.
        """
        self._sensor_data = copy.deepcopy(sensor_data)
        self._field = field
        self._channel_spec = channels
        self._channels = None if channels is None else _SensorChannels(field, channels)
        self._error_integrator = None

        self._descriptor = _resolve_sensor_descriptor(field, descriptor)

        self._truth = None
        self._measurements = None

    def get_descriptor(self) -> SensorDescriptor:
        """Gets the sensor descriptor data class which contains a series of
        strings used to describe the sensor array.

        Returns
        -------
        SensorDescriptor
            Data class containing strings used to describe the sensor array for
            visualisations and plots.
        """
        return self._descriptor

    def get_sensor_data(self) -> SensorData:
        """Return a copy of the nominal sensor configuration."""
        return copy.deepcopy(self._sensor_data)

    def set_sensor_data(self, sensor_data: SensorData) -> None:
        """Apply a nominal configuration and clear outputs from the old layout."""
        self._apply_configuration(sensor_data=sensor_data, field=self._field)

    def set_field_sampler(self, sampler: IFieldSampler) -> None:
        """Install a replacement field and refresh measurement and error state."""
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
        """Construct a point or camera array with fresh simulation state."""
        return type(self)(
            sensor_data=sensor_data,
            field=field,
            descriptor=copy.deepcopy(self._descriptor),
            channels=self._channel_spec,
        )

    def get_measurement_shape(self) -> tuple[int, int, int]:
        """Return the (sensor, channel, time) measurement shape."""
        return _get_measurement_shape(
            self._sensor_data, self._field, num_channels=len(self.get_channel_keys())
        )

    def get_channel_keys(self) -> tuple[str, ...]:
        """Return the reported channel names in measurement array order."""
        if self._channels is None:
            return self._field.get_all_components()

        return self._channels.keys

    def get_channel_index(self, channel: ChannelSelector) -> int:
        """Look up a single reported channel. Use names for grouped outputs."""
        if not isinstance(channel, str):
            keys = () if self._channels is None else self._channels.groups.get(channel, ())
            if len(keys) != 1:
                raise ValueError(f"{channel!r} does not identify one reported channel.")
            channel = keys[0]

        return self.get_channel_keys().index(channel)

    def get_channel_label(self, channel: ChannelSelector) -> str:
        """Return the descriptor label for a reported measurement channel."""
        key = self.get_channel_keys()[self.get_channel_index(channel)]
        component_keys = self._field.get_all_components()
        if key in component_keys:
            return self._descriptor.create_label(component_keys.index(key))

        label = key.replace("_", " ").capitalize()
        if self._descriptor.units:
            label += rf" [${self._descriptor.units}$]"
        return label

    def sample_channels(self, sensor_data: SensorData) -> np.ndarray:
        """Evaluate nominal channels after rotation and spatial averaging."""
        values = sample_field_with_sensor_data(self._field, sensor_data)
        if self._channels is not None:
            values = self._channels.apply(values)

        return values

    def get_field(self) -> IField:
        """Gets a reference to the physical field that this sensor array
        is applied to.

        Returns
        -------
        IField
            Reference to an `IField` interface.
        """
        return self._field


    def calc_truth(self) -> np.ndarray:
        """Calculates the ground truth sensor values by interpolating the
        simulated physical field using the sensor array parameters in the
        `SensorData` object.

        Returns
        -------
        np.ndarray
            Array of ground truth sensor values. shape=(num_sensors,
            num_field_components,num_time_steps).
        """
        self._truth = self.sample_channels(self._sensor_data)

        return self._truth

    def get_truth(self) -> np.ndarray:
        """Gets the ground truth sensor values that were calculated previously.
        If the ground truth values have not been calculated then
        `calc_truth()` is called first.

        Returns
        -------
        np.ndarray
            Array of ground truth sensor values. shape=(num_sensors,
            num_field_components,num_time_steps).
        """
        if self._truth is None:
            self._truth = self.calc_truth()

        return self._truth

    def get_error_integrator(self) -> ErrIntegrator | None:
        """Gets the error integrator allowing the user to interpret error
        sources in the error chain and to separate random and systematic error
        contributions.

        Returns
        -------
        ErrIntegrator | None
            The error integrator.
        """
        return self._error_integrator

    def set_error_integrator(self, integrator: ErrIntegrator | None) -> None:
        self._error_integrator = integrator
        self._measurements = None

    def set_error_chain(self,
                        err_chain: list[IErrSimulator | ErrOnChannels] | None,
                        err_int_opts: ErrIntOpts | None = None) -> None:
        """Sets the error chain that will be used to calculate the sensor
        array measurement errors when `sim_measurements()` is called. See the
        `ErrIntegrator` class for further details as to how errors are 
        calculated.

        Parameters
        ----------
        err_chain : list[IErrSimulator] | None
            Chain of user defined errors that will be evaluated in order as part
            of the sensor simulation. Set to None to remove error calculation
            and perform direct interpolation of the simulation to the virtual
            sensor locations.
        err_int_opts : ErrIntOpts | None, optional
            Sets the options of virtual sensor error integration, by default
            None. If None default options are used.
        """
        integrator = None
        if err_chain is not None:
            integrator = ErrIntegrator(
                err_chain,
                self._sensor_data,
                self.get_measurement_shape(),
                err_int_opts,
                channel_keys=self.get_channel_keys(),
                channel_groups=None if self._channels is None else self._channels.groups,
            )

        self.set_error_integrator(integrator)

    def get_errors_systematic(self) -> np.ndarray | None:
        """Gets the systematic error array from the previously calculated sensor
        measurements. Returns None is no error integrator has been specified.

        Returns
        -------
        np.ndarray | None
            Array of systematic errors for this sensor array. shape=(num_sensors
            ,num_field_components,num_time_steps). Returns None if no error
            integrator has been set.
        """
        if self._error_integrator is None:
            return None

        return self._error_integrator.get_errs_systematic()

    def get_errors_random(self) -> np.ndarray | None:
        """Gets the random error array from the previously calculated sensor
        measurements. Returns None is no error integrator has been specified.

        Returns
        -------
        np.ndarray | None
            Array of random errors for this sensor array. shape=(num_sensors
            ,num_field_components,num_time_steps). Returns None if no error
            integrator has been set.
        """
        if self._error_integrator is None:
            return None

        return self._error_integrator.get_errs_random()

    def get_errors_total(self) -> np.ndarray | None:
        """Gets the total error array from the previously calculated sensor
        measurements. Returns None is no error integrator has been specified.

        Returns
        -------
        np.ndarray | None
            Array of total errors for this sensor array. shape=(num_sensors
            ,num_field_components,num_time_steps). Returns None if no error
            integrator has been set.
        """
        if self._error_integrator is None:
            return None

        return self._error_integrator.get_errs_total()

    def sim_measurements(self) -> np.ndarray:
        """Calculates a set of sensor measurements using the specified sensor
        array parameters and the error intergator if specified. Calculates
        measurements as: measurement = truth + systematic errors + random errors
        . The truth is calculated once and is interpolated from the input
        simulation field. The errors are calculated based on the user specified
        error chain in the error integrator object. If no error integrator is
        specified then only the truth is returned.

        Returns
        -------
        np.ndarray
            Array of sensor measurements including any simulated random and
            systematic errors if an error integrator is specified. shape=(
            num_sensors,num_field_components,num_time_steps).
        """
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
        """Returns the current set of simulated measurements if theses have been
        calculated. If these have not been calculated then 'sim_measurements()'
        is called and a set of measurements in then returned.

        Returns
        -------
        np.ndarray
            Array of sensor measurements including any simulated random and
            systematic errors if an error integrator is specified. shape=(
            num_sensors,num_field_components,num_time_steps).
        """
        if self._measurements is None:
            self._measurements = self.sim_measurements()

        return self._measurements
