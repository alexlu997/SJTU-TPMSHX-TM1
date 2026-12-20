from __future__ import annotations
import math

_GATE_REASON_LABELS = {
    'execution': '计算未完成', 'convergence': '数值收敛未通过', 'physical': '物理台账未通过',
    'applicability': '关联式适用范围未通过', 'metrics': '性能指标不完整',
    'model_scope': '模型适用性未核实', 'full_solve': '缺少完整求解',
    'calibration_transfer': '含标定迁移（非严格设计合格）', 'speed_extrapolation': '含标定速度外推（非严格设计合格）',
}
_GENERIC_APPLICABILITY_REASONS = frozenset({'关联式适用范围未通过', '关联式适用范围未核实'})
_RANGE_SOURCE_LABELS = {'nu_raw': 'Nu（原始输入）', 'nu': 'Nu（计算输入）', 'water': '水', 'air': '空气'}
_PASSED_RANGE_STATUSES = frozenset({'within_original', 'within_margin'})
_RANGE_PROBLEM_LABELS = {'outside_limit': '超范围', 'invalid': '样本无效', 'unavailable': '未核实', 'domain_rule_required': '未核实'}

def _finite(v) -> bool: return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
def preset_display(name): return str(name).replace("Shanghai", "默认算例") if name else name
def _format_range_source(source) -> str: return ' '.join(_RANGE_SOURCE_LABELS.get(item, item) for item in source)
def _with_count(items: list[str]) -> str: return f"{items[0]}（共 {len(items)} 项）" if len(items) > 1 else items[0]

def display_number(text, scale=1.0):
    try: value = float(text) * scale
    except (TypeError, ValueError): return str(text)
    if not math.isfinite(value): return str(text)
    if value != 0 and (abs(value) >= 1e6 or abs(value) < 1e-3): return f"{value:.5e}"
    return str(int(value)) if value.is_integer() and abs(value) < 1e6 else f"{value:.6g}"

def duration(seconds):
    try: s = float(seconds)
    except (TypeError, ValueError): return '—'
    if s < 60: return f"{s:.1f}s"
    if s < 3600: return f"{int(s // 60)}m{int(s % 60):02d}s"
    return f"{int(s // 3600)}h{int((s % 3600) // 60):02d}m"

def recorded_elapsed_s(result) -> float | None:
    if result is None: return None
    diag = getattr(result, "diagnostics", None)
    if isinstance(diag, dict) and _finite(ws := diag.get("wall_time_s")): return float(ws)
    meta = getattr(result, "metadata", None)
    timings = meta.get("timings_s") if isinstance(meta, dict) else None
    if isinstance(timings, dict):
        if _finite(total := timings.get("total")): return float(total)
        phases = [float(timings[k]) for k in ("prepare", "solve", "postprocess") if _finite(timings.get(k))]
        if len(phases) == 3: return sum(phases)
    return None

def claim_reasons(claims) -> list[str]:
    reasons: list[str] = []
    design, ranges = claims['design'], claims['ranges']
    for key in design['reasons']:
        if key == 'physical' and design['gates'][key] is None: reasons.append('物理台账未核实')
        elif key != 'applicability': reasons.append(_GATE_REASON_LABELS.get(key, key))
        else:
            added = False
            for row in ranges:
                if row['status'] in _PASSED_RANGE_STATUSES: continue
                text = f"{row['side']} 侧 {_format_range_source(row['source'])} {row['quantity']} {_RANGE_PROBLEM_LABELS[row['status']]}"
                b = (row['observed_min'], row['observed_max'], row['allowed_min'], row['allowed_max'])
                if all(v is not None for v in b): text += f"（实际 {b[0]:.6g}–{b[1]:.6g}；允许 {b[2]:.6g}–{b[3]:.6g}）"
                reasons.append(text); added = True
            if not added and (gate := design['gates']['applicability']) is not True:
                reasons.append('关联式适用范围未核实' if gate is None else _GATE_REASON_LABELS[key])
    return list(dict.fromkeys(reasons))

def warning_strip_summary(summary: dict) -> str:
    claims = summary.get('claims')
    reasons = claim_reasons(claims) if claims is not None else []
    if specific := [r.split('（实际 ')[0].strip() for r in reasons if r.strip() and r.strip() not in _GENERIC_APPLICABILITY_REASONS]:
        return _with_count(specific)
    if claims is not None and claims['extrapolated']:
        if extrap_items := list(dict.fromkeys(
            f"{row['side']} 侧 {_format_range_source(row['source'])} {row['quantity']} 裕度内外推"
            for row in claims['ranges'] if row['extrapolated']
        )):
            return _with_count(extrap_items)
    if summary.get('envelope_valid') is False: return "压缩性包络超出适用范围"
    warnings = [str(w).strip() for w in (summary.get('warnings') or []) if str(w).strip()]
    if not warnings: return "请核查诊断详情"
    first_raw, lower = warnings[0], warnings[0].lower()
    base = next((msg for matched, msg in (
        ('[water nu' in lower, "水侧 Nu 关联式超出适用范围"),
        ('[nu extrap]' in lower, "空气侧 Nu 关联式外推"),
        (any(k in lower for k in ('air_cp', 'air_mu', 'air_k')), "空气物性超出拟合温区"),
        ('water' in lower and ('range' in lower or 'extrap' in lower), "水物性或关联式超出适用范围"),
        ('sco2' in lower or 'co2' in lower, "CO₂ 物性或关联式存在提示"),
    ) if matched), None)
    if base is None:
        if any('\u4e00' <= ch <= '\u9fff' for ch in first_raw):
            base = first_raw.split('（')[0].strip()
            if len(base) > 36: base = base[:35] + '…'
        else:
            base = f"存在 {len(warnings)} 条计算提示，请查看诊断"
    return f"{base}（共 {len(warnings)} 项）" if (len(warnings) > 1 and '共 ' not in base and '条计算提示' not in base) else base
