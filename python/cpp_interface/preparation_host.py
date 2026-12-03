"""Pack preparation callbacks and release their native results."""
from collections.abc import Callable
from contextlib import contextmanager
import ctypes as ct
import threading
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from tm1.data_types.compute_config import Sco2NuConfig
from tm1.run_control.run_warnings import RangeRecord, current_warnings, range_diagnostics
from ._native_diagnostics import native_error
from . import _native_preparation_case as abi, _native_properties
from ._native_values import TOPOLOGIES, borrow_text, read_text
from .stage_libraries import BoundLibrary, preparation_library


class _Operation(NamedTuple):
    call: Callable[..., int]
    result_type: type
    version: int


class _Bindings:
    def __init__(self, path, *, volume=False):
        self.owner = path if isinstance(path, BoundLibrary) else preparation_library.load(path)
        self.operations = {}
        self.releases = {}
        if volume:
            self._bind_volume()
        else:
            self._bind_plane()

    def _add(self, key, symbol, source, result, version):
        call = self.owner.bind(symbol, [ct.POINTER(source),
            ct.POINTER(abi._Options), ct.POINTER(abi._Callbacks), ct.POINTER(result),
            ct.POINTER(abi._Failure), ct.POINTER(ct.c_char), abi._S])
        self.operations[key] = _Operation(call, result, version)

    def _bind_volume(self):
        from . import _native_preparation_3d as layout
        for family, source, flow, full in layout.FAMILIES:
            for name, suffix, result in (
                    ('prepare_inlet_mass_capacities', 'capacities', flow),
                    ('resolve_inlet_flow', 'resolve_flow', flow),
                    ('prepare_flow_case', 'prepare_case', full)):
                self._add((source, name), f'tpmshx_preparation_3d_{family}_{suffix}_v1', source, result, 1)
            for result, suffix in ((flow, 'flow'), (full, 'case')):
                self.releases[result] = self.owner.bind(
                    f'tpmshx_preparation_3d_{family}_{suffix}_release_v1', [ct.POINTER(result)], None)

    def _bind_plane(self):
        for family, source, flow, full in (
                ('uniform', abi._UniformInput, abi._UniformFlow, abi._UniformCase),
                ('continuous', abi._ContinuousInput, abi._ContinuousFlow, abi._ContinuousCase),
                ('zoned', abi._ZonedInput, abi._ZonedFlow, abi._ZonedCase),
                ('sigmoid', abi._SigmoidInput, abi._SigmoidFlow, abi._SigmoidCase)):
            for name, suffix, result in (
                    ('prepare_inlet_mass_capacities', 'capacities', flow),
                    ('resolve_inlet_flow', 'resolve_flow', flow),
                    ('prepare_flow_case', 'prepare_case', full)):
                self._add((family, name), f'tpmshx_preparation_2d_{family}_{suffix}_v1', source, result, 1)
            for result, suffix in ((flow, 'flow'), (full, 'case')):
                self.releases[result] = self.owner.bind(
                    f'tpmshx_preparation_2d_{family}_{suffix}_release_v1', [ct.POINTER(result)], None)
        self._add(('stripe', 'prepare_flow_case'), 'tpmshx_preparation_2d_stripe_prepare_case_v1',
                  abi._ZonedInput, abi._StripeCase, 1)
        self.releases[abi._StripeCase] = self.owner.bind(
            'tpmshx_preparation_2d_stripe_case_release_v1', [ct.POINTER(abi._StripeCase)], None)


_BINDINGS_LOCK = threading.Lock()
_PLANE_BINDINGS: _Bindings | None = None
_VOLUME_BINDINGS: _Bindings | None = None


def _bindings(path):
    global _PLANE_BINDINGS
    owner = preparation_library.load(path)
    with _BINDINGS_LOCK:
        if _PLANE_BINDINGS is not None and _PLANE_BINDINGS.owner is owner:
            return _PLANE_BINDINGS
        created = _Bindings(owner)
        _PLANE_BINDINGS = created
        return created


def _sample(value, shape):
    def extreme(name):
        if not value.have_finite:
            return None
        index = tuple(int(item) for item in np.unravel_index(getattr(value, name + '_index'), shape))
        return getattr(value, name), index
    return dict(minimum=extreme('minimum'), maximum=extreme('maximum'),
                **{name: getattr(value, name) for name in ('low', 'high', 'size', 'nonfinite')})


def _range_record(value, bounds_list):
    shape = tuple(value.shape[:value.rank])
    try:
        source = tuple([read_text(item) for item in value.source[:value.source_count]])
        context = tuple([read_text(getattr(value, name)) for name in ('side', 'stage', 'layout')])
    except StopIteration as problem:
        # The scalar inlet exposes the exception chain from these two original iterators.
        raise RuntimeError('generator raised StopIteration') from problem
    bounds = list(value.bounds) if bounds_list else tuple(value.bounds)
    record = RangeRecord(read_text(value.label), read_text(value.quantity), read_text(value.unit),
                         bounds, **_sample(value.sample, shape), last=_sample(value.last, shape))
    return (*source, shape, context), record


def _check_status(operation, status, error, failure, water_error, chi_error=None):
    if not status:
        return
    side = 'AB'[failure.side] if failure.kind and failure.side < 2 else None
    route = next((f'full_{dimension}' for dimension in ('2d', '3d')
                  if operation.startswith(f'tpmshx_preparation_{dimension}_')), 'inlet')
    causes = []
    for item in failure.causes[:failure.cause_count]:
        message = item.message.decode('utf-8', errors='replace')
        cause = native_error('preparation', operation, status, message, kind=item.kind, nested=True,
                             side=side, water_error=water_error)
        causes.append(cause)
    text = error.value.decode('utf-8', errors='replace')
    host_error = chi_error if status != 2 and failure.kind == 5 else None
    problem = native_error('preparation', operation, status, text, problem=host_error,
                           kind=failure.kind, side=side, route=route,
                           side_status='available' if side is not None else 'not_recorded',
                           observations=range_diagnostics(current_warnings() or {}, route),
                           causes=[item.diagnostic for item in causes], water_error=water_error)
    for outer, inner in zip([problem, *causes], causes):
        outer.__cause__ = inner
    raise problem


def _callback_bridge(validate_host_input, observe_range=None, observe_notice=None, observe_event=None, *,
                     validate_grid_stage=False):
    """Own callbacks and preserve their first exception across the C boundary."""
    callback_errors = []

    def event(_context, pointer):
        try:
            item = pointer.contents
            if observe_event is not None:
                logger = read_text(item.logger) if item.kind == 0 else ''
                message = read_text(item.message) if item.kind in (0, 1, 2) else ''
                observe_event(item.kind, logger, message, item.floating_event, _native_properties._floating_events)
            return 0
        except BaseException as problem:
            callback_errors.append(problem)
            return 1

    def callback(signature, function):
        def dispatch(_context, *arguments):
            try:
                function(*arguments)
                return 0
            except BaseException as problem:
                callback_errors.append(problem)
                return 1
        return signature(dispatch)

    def observe(cached, value, bounds_list, have_scalar, scalar):
        if observe_range is not None:
            observe_range(*_range_record(value.contents, bool(bounds_list)), bool(cached), scalar if have_scalar else None)

    def notice(kind, side, value, message):
        if observe_notice is not None:
            observe_notice(kind, side, value, read_text(message))

    callbacks = abi._Callbacks(
        3, ct.sizeof(abi._Callbacks), None, int(bool(validate_grid_stage)),
        abi._EventFunction(event),
        callback(abi._HostFunction, validate_host_input) if validate_host_input is not None else abi._HostFunction(),
        callback(abi._RangeFunction, observe) if observe_range is not None else abi._RangeFunction(),
        callback(abi._NoticeFunction, notice) if observe_notice is not None else abi._NoticeFunction(),
    )
    return callbacks, callback_errors


def operation(name, source, options, validate_host_input, water_error, observe_range=None, observe_notice=None,
              observe_event=None, *, chi_error=None, load_table=None):
    kind = type(source)
    if kind is abi._UniformInput:
        family = 'uniform'
    elif kind is abi._ContinuousInput:
        family = 'continuous'
    elif kind is abi._SigmoidInput:
        family = 'sigmoid'
    elif kind is abi._ZonedInput:
        family = 'stripe' if name == 'prepare_flow_case' and source.kind == 0 else 'zoned'
    else:
        raise TypeError(f'unsupported 2D preparation input type {kind.__name__}')
    bindings = _bindings(preparation_library.path())
    key = (family, name)
    bridge = _callback_bridge(validate_host_input, observe_range, observe_notice,
        observe_event, validate_grid_stage=validate_host_input is not None)
    if kind is abi._SigmoidInput and load_table is not None:
        source.defer_default_lut = True
        return _sigmoid_result(bindings, key, source, options, bridge, water_error, chi_error, load_table)
    return _owned_result(bindings, key, (source,), options, bridge, water_error, chi_error)


@contextmanager
def _sigmoid_result(bindings, key, source, options, bridge, water_error, chi_error, load_table):
    with _owned_result(bindings, key, (source,), options, bridge, water_error, chi_error) as initial:
        if not initial.prefix:
            yield initial
            return
        from ._native_values import borrow_array, copy_array
        table = load_table(TOPOLOGIES[source.input.topology], initial.lut_resolution,
                           copy_array(initial.lut.cell_mm), copy_array(initial.lut.wall_mm), bindings.owner.loaded)
        try:
            axes = table.axis(0, False), table.axis(1, False)
            porosity, area = table.arrays()
            keepalive = []
            resumed = type(source)(source.abi_version, ct.sizeof(source))
            resumed.input.abi_version, resumed.input.struct_size = source.input.abi_version, ct.sizeof(source.input)
            resumed.prefix = initial.prefix
            resumed.lut = abi._LUTView(
                borrow_array(axes[0], keepalive),
                borrow_array(axes[1], keepalive),
                borrow_array(porosity, keepalive),
                borrow_array(area, keepalive),
                *table.fast_flags,
            )
            resumed.lut_topology = table.topology
            resumed.lut_resolution = table.resolution
            with _owned_result(bindings, key, (resumed,), None, bridge, water_error, chi_error) as result:
                yield result
        finally:
            table.close()


def _volume_bindings(path):
    global _VOLUME_BINDINGS
    owner = preparation_library.load(path)
    with _BINDINGS_LOCK:
        if _VOLUME_BINDINGS is not None and _VOLUME_BINDINGS.owner is owner:
            return _VOLUME_BINDINGS
        created = _Bindings(owner, volume=True)
        _VOLUME_BINDINGS = created
        return created


def volume_operation(name, source, options, validate_host_input, policy, water_error):
    bindings = _volume_bindings(preparation_library.path())
    bridge = _callback_bridge(validate_host_input, observe_range=policy.observe_range, observe_notice=policy.observe_notice,
                              observe_event=policy.observe_event)
    return _owned_result(bindings, (type(source), name), (source,), options, bridge, water_error, policy.chi_error)


@contextmanager
def _owned_result(bindings, key, inputs, options, bridge, water_error, chi_error):
    """Keep the callbacks and borrowed arrays alive until the consumer finishes."""
    call, result_type, version = bindings.operations[key]
    result = result_type(version, ct.sizeof(result_type))
    failure, error = abi._Failure(2, ct.sizeof(abi._Failure)), ct.create_string_buffer(4096)
    callbacks, callback_errors = bridge
    try:
        status = call(*map(ct.byref, inputs), ct.byref(options) if options is not None else None, ct.byref(callbacks),
                      ct.byref(result), ct.byref(failure), error, len(error))
        if callback_errors:
            raise callback_errors[0]
        _check_status(call.__name__, status, error, failure, water_error, chi_error)
        yield result
    finally:
        bindings.releases[result_type](ct.byref(result))


def pack_nu(target, settings, keepalive):
    target.mode = settings.mode == 'experimental'
    for index, value in enumerate((settings.alpha_D, settings.alpha_G)):
        target.have_alpha[index] = value is not None
        target.alpha[index] = value or 0.
    for name in ('parameter_version', 'source', 'applicability'):
        setattr(target, name, borrow_text(getattr(settings, name), keepalive))


def validate_saved_resources(case, settings):
    """Check the saved model roles and return the resources in solver order."""
    from tm1.data_types.model_refs import ModelRef

    roles = case.metadata['model_roles']
    names = ('fluid_A', 'fluid_B', 'geometry', 'darcy_forchheimer')
    if set(roles) != set(names) or sorted(roles.values()) != list(range(len(case.model_refs))):
        raise ValueError(f"{case.grid['dimension']}D model roles must account for every recorded resource")
    recorded_settings = case.parameters['sco2_nu'] if case.grid['dimension'] == 3 else vars(settings)
    resources = []
    for index, role in enumerate(names):
        ref = case.model_refs[roles[role]]
        if not isinstance(ref, ModelRef):
            raise TypeError('model resource must be a ModelRef')
        params = ref.parameters
        if index < 2:
            if set(params) - {'fluid', 'sco2_nu'} or 'fluid' not in params:
                raise ValueError('fluid model requires fluid and optional sco2_nu parameters')
            fluid = params['fluid']
            if (ref.name == 'co2_fluid') != (fluid == 'co2'):
                raise ValueError('CO2 requires its versioned fluid resource')
            try:
                normalized = fluid.strip().lower()
            except AttributeError:
                normalized = None
            if normalized not in ('air', 'co2', 'sco2', 'water'):
                raise ValueError(f"unknown fluid {fluid!r}; known: ['air', 'co2', 'sco2', 'water']")
            if params['sco2_nu'] != recorded_settings:
                raise ValueError(f'prepared Nu settings and fluid {"AB"[index]} resource disagree')
            selection = Sco2NuConfig(**params['sco2_nu']).validate()
            resources.append((ref.name, ref.version, normalized, selection))
        elif index == 2:
            if params:
                raise ValueError('geometry resource takes no fixed parameters')
            resources.append((ref.name, ref.version, None, None))
        elif index == 3:
            if set(params) != {'topology'}:
                raise ValueError('Darcy-Forchheimer resource requires topology')
            resources.append((ref.name, ref.version, params['topology'], None))
    return resources


_GEOMETRY_FIELDS = tuple(name for name, _ in abi._GeometryCache._fields_)
_INLET_FIELDS = ('rho', 'mu', 'k_f', 're', 'nu', 'permeability_m2', 'forchheimer_per_m',
                 'pressure_gradient_Pa_m', 'surface_transfer_W_m2K', 'fluid_conductivity_W_mK')


def _read_fields(value, names):
    return tuple([getattr(value, name) for name in names])


def geometry_scalars(value):
    return _read_fields(value, _GEOMETRY_FIELDS)


def property_scalars(value):
    return (*_read_fields(value, _INLET_FIELDS), value.solid_conductivity_W_mK)


def fixed_record(value):
    """Copy fixed ABI records to Python values. Pointers require an explicit extent."""
    if isinstance(value, abi._Text):
        return read_text(value)
    if isinstance(value, ct.Array):
        return tuple([fixed_record(item) for item in value])
    if isinstance(value, ct.Structure):
        return SimpleNamespace(**{name: fixed_record(getattr(value, name)) for name, _ in value._fields_})
    if isinstance(value, (float, int)):
        return value
    raise TypeError(f'unsupported fixed preparation field {type(value).__name__}')


def model_evidence(value, settings):
    """Copy the active model evidence before native release."""
    nu = SimpleNamespace(mode=settings.mode, model_version=read_text(value.sco2_nu_model_version))
    if settings.mode:
        nu.alpha = tuple(settings.alpha)
        nu.interpretation = read_text(value.sco2_nu_interpretation)
        for name in ('parameter_version', 'source', 'applicability'):
            setattr(nu, name, read_text(getattr(settings, name)))
    else:
        nu.coefficients = [(name, tuple(row)) for name, row in zip(TOPOLOGIES, value.sco2_nu_coefficients, strict=True)]
    co2 = fixed_record(value.co2) if value.co2.active else None
    return nu, co2


def drag_evidence(value, extra, extension):
    """Copy one D-F evidence record and its variable-length calibration table."""
    selection = fixed_record(extra.selection) if extra.have_selection and extra.selection.scope else None
    calibration = [(read_text(item.key), read_text(item.value))
                   for item in extra.calibration[:extra.calibration_count]]
    details = SimpleNamespace(application_scope=read_text(extra.application_scope), fluid=read_text(extra.fluid),
                              calibration=calibration, selection=selection)
    return fixed_record(value), details, fixed_record(extension) if extension is not None else None
