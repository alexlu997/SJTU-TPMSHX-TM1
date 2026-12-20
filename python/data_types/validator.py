from __future__ import annotations
from dataclasses import dataclass
from decimal import Context, Decimal, InvalidOperation, MAX_EMAX, MAX_PREC, MIN_EMIN
import math
from numbers import Integral
from typing import Any, Dict, List, Literal, Optional, Tuple, cast
import numpy as np
from tm1.model_configs.df_domain import TRAIN_L_NODES, TRAIN_T_NODES
from tm1.model_configs.units import CELSIUS_ZERO_K

@dataclass
class Warning:
    code: str; message: str; severity: str = 'warn'
    def __str__(self) -> str: return f'[{self.severity}] {self.code}: {self.message}'  # pragma: no cover
def validate_geometry(L_dom: float, H_dom: float, Lz_dom: Optional[float], L_cell_mm: float, t_mm: float,
                      ks: float = 16.0, is_3d: bool = False) -> List[Warning]:
    for name, v in (('L_dom', L_dom), ('H_dom', H_dom), ('L_cell_mm', L_cell_mm), ('t_mm', t_mm), ('ks', ks)):
        if v is None or v <= 0: raise ValueError(f'{name} must be > 0, got {v}')
    if is_3d and (Lz_dom is None or Lz_dom <= 0): raise ValueError(f'3D mode requires Lz_dom > 0, got {Lz_dom}')
    out: List[Warning] = []
    if (gw := geometry_extrapolation_warning(L_cell_mm, t_mm)) is not None: out.append(gw)
    L_min_mm = min(L_dom, H_dom, *((Lz_dom,) if is_3d and Lz_dom is not None else ())) * 1000.0
    if L_cell_mm > L_min_mm:
        out.append(Warning('cell_larger_than_domain',
                           f'TPMS cell {L_cell_mm} mm exceeds smallest domain extent {L_min_mm:.1f} mm — '
                           'domain holds < 1 cell, closures invalid.', severity='error'))
    return out
def geometry_extrapolation_warning(L_cell_mm: float, t_mm: float) -> Optional[Warning]:
    L_tr, t_tr = TRAIN_L_NODES, TRAIN_T_NODES
    if L_tr[0] <= L_cell_mm <= L_tr[-1] and t_tr[0] <= t_mm <= t_tr[-1]: return None
    return Warning('geometry_extrapolation',
                   f'Fixed geometry/D-F: (L={L_cell_mm}, t={t_mm}) outside CFD grid '
                   f'[{L_tr[0]}, {L_tr[-1]}] × [{t_tr[0]}, {t_tr[-1]}] mm. '
                   'Nu correlations and experimental corrections have separate applicability limits.')
def compute_volumetric_htc(A_0: float, H_sf: float) -> float:
    if A_0 < 0 or H_sf < 0: raise ValueError(f'A_0={A_0}, H_sf={H_sf} must both be >= 0')
    return float(A_0) * float(H_sf)
_INLET_WALL = {0: 'left', 1: 'right', 2: 'bottom', 3: 'top', 4: 'front', 5: 'back'}
_OUTLET_WALL = {0: 'right', 1: 'left', 2: 'top', 3: 'bottom', 4: 'back', 5: 'front'}
_CROSS_AXES = {0: ('Y', 'Z'), 1: ('Y', 'Z'), 2: ('X', 'Z'), 3: ('X', 'Z'), 4: ('X', 'Y'), 5: ('X', 'Y')}
def wall_for_dir(d: int, role: str = 'inlet') -> str:
    if d not in _INLET_WALL: raise ValueError(f'unknown direction {d}, expected 0-5')
    if role == 'inlet': return _INLET_WALL[d]
    if role == 'outlet': return _OUTLET_WALL[d]
    raise ValueError(f"role must be 'inlet' or 'outlet', got {role!r}")
def cross_axes_for_dir(d: int) -> Tuple[str, str]:
    if d not in _CROSS_AXES: raise ValueError(f'unknown direction {d}, expected 0-5')
    return _CROSS_AXES[d]

def validate_pipe_config(cfg: Dict[str, object], L_dom: float, H_dom: float,
                         Lz_dom: Optional[float] = None, is_3d: bool = False) -> List[Warning]:
    out: List[Warning] = []
    d = cfg.get('dir', 0)
    if isinstance(d, bool) or not isinstance(d, Integral):
        return [Warning('pipe_bad_dir', f"pipe direction {cfg.get('dir')!r} is not an integer", severity='error')]
    d = cast(int, d)
    if d not in _CROSS_AXES: return [Warning('pipe_bad_dir', f'pipe direction {d} not in 0..5', severity='error')]
    if not is_3d and d in (4, 5): return [Warning('pipe_bad_dir', f'2D pipe direction {d} must be in 0..3', severity='error')]
    def _check_port(io: str, raw_c: object, raw_w: object, limit: float, suffix: str, desc: str, range_desc: str) -> None:
        try: ctr, w = float(cast(Any, raw_c)), float(cast(Any, raw_w))
        except (TypeError, ValueError):
            out.append(Warning(f'pipe_{io}{suffix}_invalid', f'{io} {desc}centre and width must be finite numbers', severity='error'))
            return
        if not math.isfinite(ctr) or not math.isfinite(w):
            out.append(Warning(f'pipe_{io}{suffix}_invalid', f'{io} {desc}centre and width must be finite numbers', severity='error'))
        elif w <= 0:
            out.append(Warning(f'pipe_{io}{suffix}_w_nonpos', f'{io}{suffix}_w = {w} must be > 0', severity='error'))
        elif ctr - w / 2 < 0 or ctr + w / 2 > limit:
            out.append(Warning(f'pipe_{io}{suffix}_out_of_domain',
                               f'{io}{suffix}_ctr ± {io}{suffix}_w/2 = [{ctr - w/2:.3g}, {ctr + w/2:.3g}] m '
                               f'leaves {range_desc} [0, {limit:.3g}].', severity='error'))
    cross1_len = H_dom if d in (0, 1) else L_dom
    cross2_len = H_dom if d in (4, 5) else (Lz_dom if is_3d and Lz_dom is not None else None)
    for io in ('in', 'out'):
        _check_port(io, cfg.get(f'{io}_ctr', 0.0), cfg.get(f'{io}_w', 0.0), cross1_len, '', '', 'the cross-axis range')
    if not is_3d and any(cfg.get(n) is not None for n in ('in_z_ctr', 'in_z_w', 'out_z_ctr', 'out_z_w')):
        out.append(Warning('pipe_cross2_in_2d', 'second-cross-axis port fields are only valid in 3D', severity='error'))
    if is_3d and cross2_len is not None:
        range_desc = f'{_CROSS_AXES[d][1]}-range'
        for io in ('in', 'out'):
            zc, zw = cfg.get(f'{io}_z_ctr'), cfg.get(f'{io}_z_w')
            if zc is None and zw is None: continue
            if zc is None or zw is None:
                out.append(Warning(f'pipe_{io}_z_incomplete', f'{io} second-cross-axis centre and width must be set together', severity='error'))
            else:
                _check_port(io, zc, zw, cross2_len, '_z', 'second-cross-axis ', range_desc)
    return out
def _dec_table(entries: Dict[str, Tuple[str, str]]) -> Dict[str, Tuple[Decimal, Decimal]]:
    return {k: (Decimal(m), Decimal(d)) for k, (m, d) in entries.items()}
_UNIT_LENGTH_DEC = _dec_table({'m': ('1', '1'), 'cm': ('1', '100'), 'mm': ('1', '1000'), 'μm': ('1', '1000000'),
                               'um': ('1', '1000000'), 'in': ('0.0254', '1'), 'inch': ('0.0254', '1'), 'ft': ('0.3048', '1')})
_UNIT_PRESSURE_DEC = _dec_table({'pa': ('1', '1'), 'kpa': ('1000', '1'), 'mpa': ('1000000', '1'), 'bar': ('100000', '1'),
                                 'mbar': ('100', '1'), 'psi': ('6894.757', '1'), 'atm': ('101325', '1'),
                                 'torr': ('133.322', '1'), 'mmhg': ('133.322', '1')})
_UNIT_SPEED_DEC = _dec_table({'m/s': ('1', '1'), 'cm/s': ('1', '100'), 'mm/s': ('1', '1000'), 'km/h': ('1', '3.6'),
                              'kph': ('1', '3.6'), 'mph': ('0.44704', '1'), 'ft/s': ('0.3048', '1')})
_UNIT_MASS_FLOW_DEC = _dec_table({'kg/s': ('1', '1'), 'g/s': ('1', '1000'), 'kg/min': ('1', '60'),
                                  'g/min': ('1', '60000'), 'kg/h': ('1', '3600'), 'g/h': ('1', '3600000')})
_UNIT_CONDUCTIVITY_DEC = _dec_table({'W/(mK)': ('1', '1'), 'W/m/K': ('1', '1'), 'W/mK': ('1', '1'),
                                     'kW/(mK)': ('1000', '1'), 'kW/m/K': ('1000', '1'), 'kW/mK': ('1000', '1')})
_UNIT_FAMILIES = {'length': (_UNIT_LENGTH_DEC, 'm'), 'pressure': (_UNIT_PRESSURE_DEC, 'pa'),
                  'speed': (_UNIT_SPEED_DEC, 'm/s'), 'mass_flow': (_UNIT_MASS_FLOW_DEC, 'kg/s')}
_CELSIUS_ZERO_DEC = Decimal(str(CELSIUS_ZERO_K))
TempUnit = Literal['K', 'C']
EXACT_CONTEXT = Context(prec=MAX_PREC, Emax=MAX_EMAX, Emin=MIN_EMIN)
def convert_temp_decimal(value: Decimal, from_unit: TempUnit, to_unit: TempUnit) -> Decimal:
    if from_unit == to_unit: return value
    return EXACT_CONTEXT.add(value, _CELSIUS_ZERO_DEC) if from_unit == 'C' else EXACT_CONTEXT.subtract(value, _CELSIUS_ZERO_DEC)
def temp_text_to_kelvin(text: str, unit: TempUnit) -> Decimal:
    raw = str(text).strip()
    float(raw)
    try: return convert_temp_decimal(Decimal(raw), unit, 'K')
    except InvalidOperation as exc: raise ValueError(f"could not convert string to float: {raw!r}") from exc
def kelvin_to_display(kelvin, unit: TempUnit):
    return np.subtract(kelvin, CELSIUS_ZERO_K, dtype=np.float64) if unit == 'C' else kelvin

def parse_unit_decimal(raw_text: str, unit_text: str, family: str, target_unit: Optional[str] = None,
                       temp_unit: TempUnit = 'K') -> Optional[Decimal]:
    try: dec = Decimal(str(raw_text).strip())
    except (InvalidOperation, ValueError): return None
    if not dec.is_finite(): return None
    u = unit_text.strip().lower().replace('·', '')
    if family in _UNIT_FAMILIES or family == 'conductivity':
        if family == 'conductivity':
            table, u = _UNIT_CONDUCTIVITY_DEC, unit_text.strip().replace(' ', '').replace('·', '')
            target = (target_unit or 'W/(m·K)').replace(' ', '').replace('·', '')
        else:
            table, default_target = _UNIT_FAMILIES[family]
            target = (target_unit or default_target).lower()
        if u not in table or target not in table: return None
        (sm, sd), (dm, dd) = table[u], table[target]
        num, den = dec * sm * dd, sd * dm
        return num if den == 1 else num / den
    if family == 'temp':
        if u in ('k', 'kelvin'): return convert_temp_decimal(dec, 'K', temp_unit)
        if u in ('c', '°c', 'celsius', 'degc'): return convert_temp_decimal(dec, 'C', temp_unit)
        if u in ('f', '°f', 'fahrenheit', 'degf'):
            return convert_temp_decimal((dec - Decimal('32')) * Decimal('5') / Decimal('9') + _CELSIUS_ZERO_DEC, 'K', temp_unit)
        return None
    raise ValueError(f"unknown family {family!r}")
def parse_unit_value(value: float, unit_text: str, family: str, target_unit: Optional[str] = None,
                     temp_unit: TempUnit = 'K') -> Optional[float]:
    converted = parse_unit_decimal(repr(float(value)), unit_text, family, target_unit=target_unit, temp_unit=temp_unit)
    return None if converted is None else float(converted)
def format_unit_value(value: float, family: str) -> str:
    if family == 'count': return f"{int(round(value))}"
    return f"{value:.6g}" if abs(value) >= 1000 or abs(value) < 0.01 else f"{value:.4g}"
