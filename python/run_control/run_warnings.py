"""Run-local closure warnings, independent of Python's global warning filters."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace

import warnings

import numpy as np

from tm1.cpp_interface._native_values import reject_boolean

from .diagnostics import diagnostic_record


_current = ContextVar('run_warnings', default=None)
_cache_records = ContextVar('cached_warnings', default=None)
_range_context = ContextVar('range_context', default=('unbound', 'unbound', 'source'))


@contextmanager
def range_context(*, side=None, stage=None, layout=None):
    """Override supplied labels, retaining enclosing side/stage for nested sources."""
    token = _range_context.set(tuple(
        old if new is None else new
        for old, new in zip(_range_context.get(), (side, stage, layout))))
    try:
        yield
    finally:
        _range_context.reset(token)


@dataclass(frozen=True)
class RangeRecord:
    """Finite extrema and one worst snapshot, never accumulated cell counts."""
    label: str
    quantity: str
    unit: str
    bounds: tuple
    minimum: tuple | None  # (value, source-array index); None if all nonfinite
    maximum: tuple | None
    low: int
    high: int
    size: int
    nonfinite: int  # peak count in a single observation of this same shape
    last: dict | None = None

    def merged(self, other):
        minimum = self.minimum
        maximum = self.maximum
        if other.minimum is not None and (minimum is None or other.minimum[0] < minimum[0]):
            minimum = other.minimum
        if other.maximum is not None and (maximum is None or other.maximum[0] > maximum[0]):
            maximum = other.maximum
        # Keys include shape: equal fractions retain the first joined snapshot.
        worst = other if other.low + other.high > self.low + self.high else self
        return replace(worst, minimum=minimum, maximum=maximum,
                       nonfinite=max(self.nonfinite, other.nonfinite), last=other.last)


def record_range(source, values, bounds, *, label, quantity, unit, collect):
    """Collect source values before the floor. Return whether this run owns the notices."""
    records, cached = _current.get(), _cache_records.get()
    if records is None and cached is None:
        return False
    array = np.asarray(reject_boolean(values), dtype=float)
    if not array.size:
        return records is not None
    lo, hi = bounds
    sample = collect(array, lo, hi)
    minimum = maximum = None
    if sample.have_finite:
        minimum = (sample.minimum, tuple(int(i) for i in np.unravel_index(sample.minimum_index, array.shape)))
        maximum = (sample.maximum, tuple(int(i) for i in np.unravel_index(sample.maximum_index, array.shape)))
    value = RangeRecord(label, quantity, unit, bounds, minimum, maximum,
                        sample.low, sample.high, sample.size, sample.nonfinite)
    return record_sample((*source, array.shape, _range_context.get()), value)


def record_sample(key, value):
    """Store the same detached sample for a native or Python observer."""
    records, cached = _current.get(), _cache_records.get()
    value = replace(value, last={name: getattr(value, name) for name in _SAMPLE_FIELDS})
    if cached is not None:
        source = key[:-1]
        previous = cached.get(source)
        cached[source] = value if previous is None else previous.merged(value)
    if records is not None:
        previous = records.get(key)
        records[key] = value if previous is None else previous.merged(value)
    return records is not None



_SAMPLE_FIELDS = ('minimum', 'maximum', 'low', 'high', 'size', 'nonfinite')


def range_observations(records, *, last=False):
    """Copy source bounds and either aggregate or last-call observations."""
    rows = []
    for key, value in records.items():
        if not isinstance(value, RangeRecord):
            continue
        shape, (side, stage, layout) = key[-2:]
        sample = value.last if last else {name: getattr(value, name) for name in _SAMPLE_FIELDS}
        rows.append(dict(source=key[:-2], side=side, stage=stage, layout=layout,
                         shape=shape, quantity=value.quantity, unit=value.unit,
                         bounds=value.bounds, captured=sample is not None,
                         **({} if sample is None else sample)))
    return rows


def _range_message(key, value):
    shape, (side, stage, layout) = key[-2:]
    sample = 'scalar' if not shape else f'array{shape}'
    return (
        f'{value.label}: {value.quantity} source range {value.bounds} {value.unit}; '
        f'view={key[0]}, side={side}, stage={stage}, layout={layout}, sample={sample}; '
        f'finite extrema across observations: min={value.minimum}, max={value.maximum} '
        '(value, index); '
        f'worst single snapshot: low={value.low}, high={value.high}, '
        f'outside={value.low + value.high}/{value.size} '
        f'({(value.low + value.high) / value.size:.2%} of sampled values); '
        f'peak nonfinite in one snapshot={value.nonfinite}/{value.size} '
        '(not classified inside range).'
    )


_RANGE_CODES = {
    'T': ('property.temperature_range', '_K'),
    'Re': ('nu.re_range', ''),
    'Pr': ('nu.pr_range', ''),
    'inlet u': ('df.extrapolation', '_m_s'),
    'cell length': ('geometry.fit_range', '_mm'),
    'wall thickness': ('geometry.fit_range', '_mm'),
}


def range_diagnostics(records, route):
    """Copy bound source samples before the native error or result is released."""
    rows = []
    for key, value in records.items():
        if not isinstance(value, RangeRecord):
            continue
        code, suffix = _RANGE_CODES[value.quantity]
        shape, (side, stage, layout) = key[-2:]

        def sample(data):
            result = {name: data[name] for name in ('low', 'high', 'size', 'nonfinite')}
            for name in ('minimum', 'maximum'):
                extreme = data[name]
                result[name + suffix] = None if extreme is None else extreme[0]
                result[name + '_index'] = None if extreme is None else extreme[1]
            result['finite_status'] = 'available' if data['minimum'] is not None else 'no_finite_samples'
            return result

        outside = bool(value.low or value.high or value.nonfinite)
        details = dict(route=route, stage=stage, side=side, layout=layout, source=key[:-2], shape=shape,
                       severity='warning' if outside else 'observation', quantity=value.quantity,
                       unit=value.unit if suffix else '1', last=sample(value.last) if value.last is not None else None,
                       last_status='available' if value.last is not None else 'not_recorded',
                       **sample(vars(value)))
        details['bounds' + suffix] = value.bounds
        rows.append(diagnostic_record(code, _range_message(key, value) if outside else '', details))
    return tuple(rows)


def warning_messages(records):
    """Return the warning texts as a list of strings (the ComputeResult/UI/export contract).

    A list, not a generator: Quick Design results store it and cross the loky process boundary.
    """
    messages = []
    for key, value in records.items():
        if not isinstance(value, RangeRecord):
            messages.append(value)
            continue
        if not (value.low or value.high or value.nonfinite):
            continue
        messages.append(_range_message(key, value))
    return messages


def current_warnings():
    return _current.get()


@contextmanager
def warning_scope(records):
    """Install a run/worker's dict, or None for standalone warning behavior."""
    token = _current.set(records)
    try:
        yield records
    finally:
        _current.reset(token)


def record_warning(key, message):
    """True means this run owns the warning, including an already-seen key."""
    cached = _cache_records.get()
    if cached is not None:
        cached.setdefault(key, message)
    records = _current.get()
    if records is None:
        return False
    records.setdefault(key, message)
    return True


@contextmanager
def cache_warning_records(records):
    """Inside lru_cache, retain source notices even on a standalone cache miss.

    Recording here does not take ownership: standalone warning emission and
    its once-per-session registries still run at their original call sites.
    """
    token = _cache_records.set(records)
    try:
        yield records
    finally:
        _cache_records.reset(token)


def merge_warnings(target, sources, *, bind_context=False):
    """Merge workers in join order; bind unowned cache facts only on replay."""
    if target is not None:
        for source in sources:
            for key, value in source.items():
                if isinstance(value, RangeRecord):
                    if bind_context:
                        key = (*key, _range_context.get())
                    previous = target.get(key)
                    target[key] = value if previous is None else previous.merged(value)
                else:
                    target.setdefault(key, value)


def captured_scope_notes(case, records):
    """Keep complete host notices and callback records in their original order."""
    return tuple(dict.fromkeys((*case.metadata.get('notices', ()),
        *(value for key, value in records.items() if key[0] == 'nu-evidence'))))


def replay_sco2_notices(notices, stage):
    for side, raw in zip('AB', notices):
        if raw is not None:
            message = raw.decode()
            if not record_warning(('nu-evidence', 'sco2', side, stage), message):
                warnings.warn(message, stacklevel=2)
