from __future__ import annotations
import math
from pathlib import Path
import pandas as pd

from tm1.file_io.file_set import staged_files
from .select import pareto_tags

def cid(d) -> str: return f"{d.topo}_l{d.l:g}_t{d.t:g}"
def _H_mm(d): return round((d.height if getattr(d, "height", 0.0) else d.s) * 1e3, 2)
def warning_text(d) -> str:
    return '\n'.join(f"[算例 {pc['case']}] {m}" for pc in getattr(d, 'percase', []) for m in pc.get('warnings', []))
def _round_re(v): return round(v) if math.isfinite(v) else v

def summary_rows(results, tags) -> list:
    return [dict(
        构型=cid(d), 拓扑=d.topo, l_mm=d.l, t_mm=d.t, 布置=d.arrangement, 可行=("是" if d.feasible else "否"),
        W_mm=round(d.s * 1e3, 2), H_mm=_H_mm(d), Lx_mm=round(d.Lx * 1e3, 2), V_L=round(d.V * 1e3, 4),
        重量_kg=round(d.weight, 4), dP热_max=round(d.dP_hot_max, 4), dP冷_max=round(d.dP_cold_max, 4),
        Re热_max=_round_re(getattr(d, "Re_hot_max", 0.0)), Re冷_max=_round_re(getattr(d, "Re_cold_max", 0.0)),
        验证=getattr(d, "validity", ""), 警告=warning_text(d), 备注=d.reason, 失败代码=d.code or '',
        标记=",".join(tags.get(id(d), []))) for d in results]

def detail_rows(results) -> list:
    return [dict(
        构型=cid(d), 算例=pc["case"], 热流体=pc["hot_fluid"], 冷流体=pc["cold_fluid"],
        热侧出口_K=round(pc["T_air_out"], 2), 冷侧出口_K=round(pc["T_cold_out"], 2),
        热侧绝对压损_Pa=round(pc["dP_hot_pa"], 1), 热侧相对压损_pct=round(pc["dP_hot_frac"] * 100, 3),
        冷侧绝对压损_Pa=round(pc["dP_cold_pa"], 1), 冷侧相对压损_pct=round(pc["dP_cold_frac"] * 100, 3),
        换热量_kW=round(pc["Q_W"] / 1e3, 3), Re热=_round_re(pc["Re_hot"]), Re冷=_round_re(pc["Re_cold"]),
        数值收敛=(pc.get('run_status') or {}).get('converged', 'unknown'),
        终验='; '.join(pc.get('acceptance_reasons', [])),
        终验代码='; '.join(rec['code'] for rec in pc.get('acceptance_records', ())),
        警告='\n'.join(pc.get('warnings', [])), 热侧换热量_W=pc['Q_W'], 冷侧换热量_W=pc.get('Q_cold_W'),
        能量不平衡_rel=pc.get('energy_imbalance_rel'),
        能量诊断状态=pc.get('energy_imbalance_status', 'insufficient_data'),
        能量诊断原因=pc.get('energy_imbalance_reason', '未提供能量不平衡诊断'))
        for d in results for pc in d.percase]

def _fmt_grid(g) -> str:
    return '' if not g else (f"{g['Nx']}x{g['Ny']}x{g['Nz']}" if isinstance(g, dict) else 'x'.join(map(str, g)))
def _pct(v): return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(float(v) * 100.0, 4)
def _num(m, key, digits, scale=1.0):
    v = m.get(key)
    return None if not isinstance(v, (int, float)) else (round(v / scale, digits) if scale != 1.0 else round(v, digits))
def _fmt_drag_source(e) -> str:
    if not isinstance(e, dict) or not e: return ''
    c, s = e.get('campaign'), e.get('scope')
    return f'{c} / {s}' if c and s else str(c or s or e.get('mode') or '')
def _stage_reasons(cond) -> str:
    if not isinstance(cond, dict): return ''
    parts = ([str(cond['reason'])] if cond.get('reason') else []) + [
        str(x) for sec, key in (('constraints', 'violations'), ('eligibility', 'unapproved_rejects'))
        for x in (cond.get(sec) or {}).get(key) or ()]
    return '; '.join(dict.fromkeys(parts))
def _fmt_missing_metrics(coarse, fine) -> str:
    return '; '.join(f'{p}:{k}({v})' for p, c in (('粗网', coarse), ('细网', fine)) if isinstance(c, dict)
                     for k, v in (c.get('missing_metrics') or {}).items())

_V3D_METRIC_SPECS = (
    ('近似热侧Q_kW', 0, 'Q_W', 3, 1e3), ('粗网热侧Q_kW', 1, 'Q_hot_W', 3, 1e3),
    ('细网热侧Q_kW', 2, 'Q_hot_W', 3, 1e3), ('细网冷侧吸热_kW', 2, 'Q_cold_uptake_W', 3, 1e3),
    ('近似热侧压损_Pa', 0, 'dP_hot_Pa', 1, 1.0), ('粗网热侧压损_Pa', 1, 'dP_hot_Pa', 1, 1.0),
    ('细网热侧压损_Pa', 2, 'dP_hot_Pa', 1, 1.0), ('近似冷侧压损_Pa', 0, 'dP_cold_Pa', 1, 1.0),
    ('粗网冷侧压损_Pa', 1, 'dP_cold_Pa', 1, 1.0), ('细网冷侧压损_Pa', 2, 'dP_cold_Pa', 1, 1.0),
    ('粗网热出口_K', 1, 'T_out_hot_K', 3, 1.0), ('细网热出口_K', 2, 'T_out_hot_K', 3, 1.0),
    ('粗网冷出口_K', 1, 'T_out_cold_K', 3, 1.0), ('细网冷出口_K', 2, 'T_out_cold_K', 3, 1.0),
)

def verification_3d_rows(verification_3d) -> list:
    acc = verification_3d.get('accuracy_statement') or {}
    notes = {k: (acc.get(src) or {}).get('note_zh', '') for k, src in (
        ('空气侧精度说明', 'air_side'), ('水侧Q精度说明', 'water_side'), ('芯体口径声明', 'core_and_transfer_scope'))}
    policy = verification_3d.get('policy') or {}
    port_tpl = policy.get('port_template')
    port_label = port_tpl.get('kind', '') if isinstance(port_tpl, dict) else str(port_tpl or '')
    rec_track, rec_label, phys_val = (verification_3d.get('recommendation_track', 'none'),
                                      verification_3d.get('recommendation_label_zh', ''),
                                      verification_3d.get('physical_validation', 'not_established'))
    candidates = verification_3d.get('candidates') or []
    if not candidates:
        return [dict(推荐轨道=rec_track, 推荐标签=rec_label, 阻力口径=policy.get('df_mode', ''),
                     端口模板=port_label, 实物验证状态=phys_val, **notes)]
    rows = []
    for cand in candidates:
        approx_by = {pc['case']: pc for pc in (cand.get('approx') or {}).get('percase', ())}
        fine_by = {r['case']: r for r in (cand.get('fine_conditions') or ())}
        cmp_by = {r['case']: r for r in ((cand.get('fine_vs_coarse') or {}).get('per_case') or ())}
        gp = cand.get('grid_plan') or {}
        c_grid, f_grid = _fmt_grid(gp.get('coarse_grid')), _fmt_grid(gp.get('fine_grid'))
        cand_rej = '; '.join((cand.get('coarse_summary') or {}).get('unapproved_rejects') or ())
        for coarse in cand.get('coarse_conditions') or ():
            case_id = coarse['case']
            approx, fine = approx_by.get(case_id) or {}, fine_by.get(case_id)
            sources = (approx, coarse.get('metrics') or {}, (fine or {}).get('metrics') or {})
            c_con, f_con = coarse.get('constraints') or {}, (fine or {}).get('constraints') or {}
            el = ((fine or {}).get('eligibility') if fine is not None else coarse.get('eligibility')) or {}
            share, drag_src = el.get('low_re_heat_share') or {}, el.get('drag_sources') or {}
            c_detail = _stage_reasons(coarse)
            if cand_rej and cand_rej not in c_detail: c_detail = '; '.join(p for p in (c_detail, cand_rej) if p)
            rows.append(dict(
                三维排名=cand.get('rank_3d'), 初筛排名=cand.get('screening_rank'), 构型=cand.get('config_id', ''),
                算例=case_id, 热流体=coarse.get('hot_fluid', ''), 冷流体=coarse.get('cold_fluid', ''),
                阻力口径=coarse.get('df_mode', ''), 热侧A阻力来源=_fmt_drag_source(drag_src.get('A')),
                冷侧B阻力来源=_fmt_drag_source(drag_src.get('B')), 端口模板=port_label, 粗网=c_grid,
                细网=f_grid if fine is not None else '', 粗网状态=coarse.get('status', ''),
                细网状态=fine.get('status', '') if fine is not None else '未核',
                **{col: _num(sources[src_i], key, d, sc) for col, src_i, key, d, sc in _V3D_METRIC_SPECS},
                粗细五项最大差_pct=_pct((cmp_by.get(case_id) or {}).get('max_rel_diff')),
                粗网约束='通过' if c_con.get('passed') else '不通过', 粗网失败或拒因=c_detail,
                细网约束=('通过' if f_con.get('passed') else '不通过') if fine is not None else '未核',
                细网失败或拒因=_stage_reasons(fine) if fine is not None else '', 缺失指标原因=_fmt_missing_metrics(coarse, fine),
                细网最坏余量=_num(f_con, 'worst_margin_norm', 5), 严格设计资格='是' if el.get('design_eligible') else '否',
                研究准入='通过' if el.get('research_admitted') else '拒绝', 细网复核状态=cand.get('fine_check_status', ''),
                细网翻转原因='; '.join(cand.get('fine_flip_reasons') or ()), 候选轨道=cand.get('track', 'none'),
                总推荐轨道=rec_track, 总推荐标签=rec_label, 使用例外='; '.join(el.get('exceptions_used') or ()),
                热侧A低Re热量占比_pct=_pct(share.get('A')), 冷侧B低Re热量占比_pct=_pct(share.get('B')),
                迁移标志='; '.join(el.get('transfer_flags') or ()), 外推标志='; '.join(el.get('extrapolation_flags') or ()),
                粗网输入就绪耗时_s=round((coarse.get('timings_s') or {}).get('input_ready_s', 0.0), 3),
                细网输入就绪耗时_s=round(((fine or {}).get('timings_s') or {}).get('input_ready_s', 0.0), 3) if fine is not None else None,
                实物验证状态=coarse.get('experimental_validation', phys_val), **notes))
    return rows

def write_xlsx(path, results, *, partial=False, termination_reason='cancelled', verification_3d=None) -> tuple:
    tags = pareto_tags(results)
    if partial: tags = {k: [f'已完成候选内 {tag}' for tag in v] for k, v in tags.items()}
    df_s = pd.DataFrame(summary_rows(results, tags))
    if not df_s.empty: df_s = df_s.sort_values(["可行", "V_L"], ascending=[True, True])
    det = detail_rows(results)
    df_d = pd.DataFrame(det) if det else pd.DataFrame([{"提示": "无可行构型"}])
    df_v = pd.DataFrame(verification_3d_rows(verification_3d)) if verification_3d is not None else None
    if partial:
        label = f"{ {'cancelled': '已取消', 'failed': '失败中止'}[termination_reason] }：部分候选，不代表完整搜索最优"
        for frame in (df_s, df_d): frame['任务状态'] = label
    path = Path(path)
    with staged_files([path]) as stage, pd.ExcelWriter(stage / path.name, engine="openpyxl") as xw:
        for name, frame in (("构型汇总", df_s), ("算例明细", df_d), ("3D 复核对照", df_v)):
            if frame is not None: frame.to_excel(xw, sheet_name=name, index=False)
    return len(results), sum(d.feasible for d in results), len(det)
