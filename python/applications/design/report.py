"""设计结果 → 双 sheet Excel。CLI 与 UI 共用, 避免输出格式分叉。

构型汇总:  每构型一行 (含不可行) — 长宽高 + 重量 + dP 上限值。
算例明细:  构型 × 算例 每行 — 该算例各自的出口温/两侧压损/换热量/Re,
           明确对应输入 Excel 的具体算例 (而非 max-over-算例 的单值)。
"""
from __future__ import annotations
import math
from pathlib import Path
import pandas as pd

from tm1.file_io.file_set import staged_files
from .select import pareto_tags


def cid(d) -> str:
    """构型唯一标识, 如 Diamond_l7_t0.5。"""
    return f"{d.topo}_l{d.l:g}_t{d.t:g}"


def _H_mm(d):
    """矩形 (d.height>0) 取固定高; 方形回退 W=s。"""
    h = d.height if getattr(d, "height", 0.0) else d.s
    return round(h * 1e3, 2)

def warning_text(d) -> str:
    """Render final-case notices for the shared UI/CLI/export contract."""
    return '\n'.join(f"[算例 {pc['case']}] {message}"
                     for pc in getattr(d, 'percase', [])
                     for message in pc.get('warnings', []))


def _round_re(value):
    return round(value) if math.isfinite(value) else value


def summary_rows(results, tags) -> list:
    return [dict(
        构型=cid(d), 拓扑=d.topo, l_mm=d.l, t_mm=d.t, 布置=d.arrangement,
        可行=("是" if d.feasible else "否"),
        W_mm=round(d.s * 1e3, 2), H_mm=_H_mm(d),
        Lx_mm=round(d.Lx * 1e3, 2),
        V_L=round(d.V * 1e3, 4), 重量_kg=round(d.weight, 4),
        dP热_max=round(d.dP_hot_max, 4), dP冷_max=round(d.dP_cold_max, 4),
        Re热_max=_round_re(getattr(d, "Re_hot_max", 0.0)),
        Re冷_max=_round_re(getattr(d, "Re_cold_max", 0.0)),
        验证=getattr(d, "validity", ""),
        警告=warning_text(d),
        备注=d.reason, 失败代码=d.code or '',
        标记=",".join(tags.get(id(d), []))) for d in results]


def detail_rows(results) -> list:
    return [dict(
        构型=cid(d), 算例=pc["case"], 热流体=pc["hot_fluid"], 冷流体=pc["cold_fluid"],
        热侧出口_K=round(pc["T_air_out"], 2), 冷侧出口_K=round(pc["T_cold_out"], 2),
        热侧绝对压损_Pa=round(pc["dP_hot_pa"], 1),
        热侧相对压损_pct=round(pc["dP_hot_frac"] * 100, 3),
        冷侧绝对压损_Pa=round(pc["dP_cold_pa"], 1),
        冷侧相对压损_pct=round(pc["dP_cold_frac"] * 100, 3),
        换热量_kW=round(pc["Q_W"] / 1e3, 3),
        Re热=_round_re(pc["Re_hot"]), Re冷=_round_re(pc["Re_cold"]),
        数值收敛=(pc.get('run_status') or {}).get('converged', 'unknown'),
        终验='; '.join(pc.get('acceptance_reasons', [])),
        终验代码='; '.join(record['code'] for record in pc.get('acceptance_records', ())),
        警告='\n'.join(pc.get('warnings', [])),
        热侧换热量_W=pc['Q_W'], 冷侧换热量_W=pc.get('Q_cold_W'),
        能量不平衡_rel=pc.get('energy_imbalance_rel'),
        能量诊断状态=pc.get('energy_imbalance_status', 'insufficient_data'),
        能量诊断原因=pc.get('energy_imbalance_reason', '未提供能量不平衡诊断'))
        for d in results for pc in d.percase]


def _fmt_grid(grid_spec) -> str:
    if not grid_spec:
        return ''
    if isinstance(grid_spec, dict):
        return f"{grid_spec['Nx']}x{grid_spec['Ny']}x{grid_spec['Nz']}"
    return 'x'.join(str(v) for v in grid_spec)


def _pct(value):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return round(float(value) * 100.0, 4)


def _fmt_drag_source(entry) -> str:
    if not isinstance(entry, dict) or not entry:
        return ''
    campaign = entry.get('campaign')
    scope = entry.get('scope')
    mode = entry.get('mode')
    if campaign and scope:
        return f'{campaign} / {scope}'
    return str(campaign or scope or mode or '')


def _stage_reasons(cond) -> str:
    if not isinstance(cond, dict):
        return ''
    parts = []
    reason = cond.get('reason')
    if reason:
        parts.append(str(reason))
    for item in (cond.get('constraints') or {}).get('violations') or ():
        parts.append(str(item))
    for item in (cond.get('eligibility') or {}).get('unapproved_rejects') or ():
        parts.append(str(item))
    return '; '.join(dict.fromkeys(parts))


def _fmt_missing_metrics(coarse, fine) -> str:
    parts = []
    for prefix, cond in (('粗网', coarse), ('细网', fine)):
        if not isinstance(cond, dict):
            continue
        for name, detail in (cond.get('missing_metrics') or {}).items():
            parts.append(f'{prefix}:{name}({detail})')
    return '; '.join(parts)


def verification_3d_rows(verification_3d) -> list:
    """Flatten Top-K 3D verification and fine-grid check records into Excel comparison rows."""
    acc = verification_3d.get('accuracy_statement') or {}
    air_note = (acc.get('air_side') or {}).get('note_zh', '')
    water_note = (acc.get('water_side') or {}).get('note_zh', '')
    core_note = (acc.get('core_and_transfer_scope') or {}).get('note_zh', '')
    policy = verification_3d.get('policy') or {}
    port_tpl = policy.get('port_template')
    port_label = port_tpl.get('kind', '') if isinstance(port_tpl, dict) else str(port_tpl or '')
    rec_label = verification_3d.get('recommendation_label_zh', '')
    rec_track = verification_3d.get('recommendation_track', 'none')
    phys_val = verification_3d.get('physical_validation', 'not_established')

    candidates = verification_3d.get('candidates') or []
    if not candidates:
        return [dict(
            推荐轨道=rec_track,
            推荐标签=rec_label,
            阻力口径=policy.get('df_mode', ''),
            端口模板=port_label,
            实物验证状态=phys_val,
            空气侧精度说明=air_note,
            水侧Q精度说明=water_note,
            芯体口径声明=core_note,
        )]

    rows = []
    for cand in candidates:
        approx_by_case = {pc['case']: pc for pc in (cand.get('approx') or {}).get('percase', ())}
        fine_by_case = {row['case']: row for row in (cand.get('fine_conditions') or ())}
        cmp_by_case = {
            row['case']: row for row in ((cand.get('fine_vs_coarse') or {}).get('per_case') or ())
        }
        grid_plan = cand.get('grid_plan') or {}
        coarse_grid_str = _fmt_grid(grid_plan.get('coarse_grid'))
        fine_grid_str = _fmt_grid(grid_plan.get('fine_grid'))
        cand_coarse_rejects = '; '.join((cand.get('coarse_summary') or {}).get('unapproved_rejects') or ())
        for coarse in cand.get('coarse_conditions') or ():
            case_id = coarse['case']
            approx = approx_by_case.get(case_id) or {}
            fine = fine_by_case.get(case_id)
            c_met = coarse.get('metrics') or {}
            f_met = (fine or {}).get('metrics') or {}
            c_con = coarse.get('constraints') or {}
            f_con = (fine or {}).get('constraints') or {}
            f_el = (fine or {}).get('eligibility') or {}
            c_el = coarse.get('eligibility') or {}
            active_el = f_el if fine is not None else c_el
            share = active_el.get('low_re_heat_share') or {}
            drag_src = active_el.get('drag_sources') or {}
            cmp_row = cmp_by_case.get(case_id) or {}
            coarse_detail = _stage_reasons(coarse)
            if cand_coarse_rejects and cand_coarse_rejects not in coarse_detail:
                coarse_detail = '; '.join(p for p in (coarse_detail, cand_coarse_rejects) if p)
            rows.append(dict(
                三维排名=cand.get('rank_3d'),
                初筛排名=cand.get('screening_rank'),
                构型=cand.get('config_id', ''),
                算例=case_id,
                热流体=coarse.get('hot_fluid', ''),
                冷流体=coarse.get('cold_fluid', ''),
                阻力口径=coarse.get('df_mode', ''),
                热侧A阻力来源=_fmt_drag_source(drag_src.get('A')),
                冷侧B阻力来源=_fmt_drag_source(drag_src.get('B')),
                端口模板=port_label,
                粗网=coarse_grid_str,
                细网=fine_grid_str if fine is not None else '',
                粗网状态=coarse.get('status', ''),
                细网状态=(fine.get('status', '') if fine is not None else '未核'),
                近似热侧Q_kW=round(approx['Q_W'] / 1e3, 3) if isinstance(approx.get('Q_W'), (int, float)) else None,
                粗网热侧Q_kW=round(c_met['Q_hot_W'] / 1e3, 3) if isinstance(c_met.get('Q_hot_W'), (int, float)) else None,
                细网热侧Q_kW=round(f_met['Q_hot_W'] / 1e3, 3) if isinstance(f_met.get('Q_hot_W'), (int, float)) else None,
                细网冷侧吸热_kW=round(f_met['Q_cold_uptake_W'] / 1e3, 3) if isinstance(f_met.get('Q_cold_uptake_W'), (int, float)) else None,
                近似热侧压损_Pa=round(approx['dP_hot_Pa'], 1) if isinstance(approx.get('dP_hot_Pa'), (int, float)) else None,
                粗网热侧压损_Pa=round(c_met['dP_hot_Pa'], 1) if isinstance(c_met.get('dP_hot_Pa'), (int, float)) else None,
                细网热侧压损_Pa=round(f_met['dP_hot_Pa'], 1) if isinstance(f_met.get('dP_hot_Pa'), (int, float)) else None,
                近似冷侧压损_Pa=round(approx['dP_cold_Pa'], 1) if isinstance(approx.get('dP_cold_Pa'), (int, float)) else None,
                粗网冷侧压损_Pa=round(c_met['dP_cold_Pa'], 1) if isinstance(c_met.get('dP_cold_Pa'), (int, float)) else None,
                细网冷侧压损_Pa=round(f_met['dP_cold_Pa'], 1) if isinstance(f_met.get('dP_cold_Pa'), (int, float)) else None,
                粗网热出口_K=round(c_met['T_out_hot_K'], 3) if isinstance(c_met.get('T_out_hot_K'), (int, float)) else None,
                细网热出口_K=round(f_met['T_out_hot_K'], 3) if isinstance(f_met.get('T_out_hot_K'), (int, float)) else None,
                粗网冷出口_K=round(c_met['T_out_cold_K'], 3) if isinstance(c_met.get('T_out_cold_K'), (int, float)) else None,
                细网冷出口_K=round(f_met['T_out_cold_K'], 3) if isinstance(f_met.get('T_out_cold_K'), (int, float)) else None,
                粗细五项最大差_pct=_pct(cmp_row.get('max_rel_diff')),
                粗网约束='通过' if c_con.get('passed') else '不通过',
                粗网失败或拒因=coarse_detail,
                细网约束=('通过' if f_con.get('passed') else '不通过') if fine is not None else '未核',
                细网失败或拒因=_stage_reasons(fine) if fine is not None else '',
                缺失指标原因=_fmt_missing_metrics(coarse, fine),
                细网最坏余量=round(f_con['worst_margin_norm'], 5) if isinstance(f_con.get('worst_margin_norm'), (int, float)) else None,
                严格设计资格=('是' if active_el.get('design_eligible') else '否'),
                研究准入=('通过' if active_el.get('research_admitted') else '拒绝'),
                细网复核状态=cand.get('fine_check_status', ''),
                细网翻转原因='; '.join(cand.get('fine_flip_reasons') or ()),
                候选轨道=cand.get('track', 'none'),
                总推荐轨道=rec_track,
                总推荐标签=rec_label,
                使用例外='; '.join(active_el.get('exceptions_used') or ()),
                热侧A低Re热量占比_pct=_pct(share.get('A')),
                冷侧B低Re热量占比_pct=_pct(share.get('B')),
                迁移标志='; '.join(active_el.get('transfer_flags') or ()),
                外推标志='; '.join(active_el.get('extrapolation_flags') or ()),
                粗网输入就绪耗时_s=round((coarse.get('timings_s') or {}).get('input_ready_s', 0.0), 3),
                细网输入就绪耗时_s=round(((fine or {}).get('timings_s') or {}).get('input_ready_s', 0.0), 3) if fine is not None else None,
                实物验证状态=coarse.get('experimental_validation', phys_val),
                空气侧精度说明=air_note,
                水侧Q精度说明=water_note,
                芯体口径声明=core_note,
            ))
    return rows


def write_xlsx(path, results, *, partial=False, termination_reason='cancelled', verification_3d=None) -> tuple:
    """完整写好双 sheet (启用 3D 复核时附“3D 复核对照”sheet) 后发布，失败保留原报告；返回 (构型数, 可行数, 明细行数)。"""
    tags = pareto_tags(results)
    if partial:
        tags = {key: [f'已完成候选内 {tag}' for tag in value] for key, value in tags.items()}
    df_s = pd.DataFrame(summary_rows(results, tags))
    if not df_s.empty:
        df_s = df_s.sort_values(["可行", "V_L"], ascending=[True, True])
    det = detail_rows(results)
    df_d = pd.DataFrame(det) if det else pd.DataFrame([{"提示": "无可行构型"}])
    df_v = pd.DataFrame(verification_3d_rows(verification_3d)) if verification_3d is not None else None
    if partial:
        state = {'cancelled': '已取消', 'failed': '失败中止'}[termination_reason]
        for frame in (df_s, df_d):
            frame['任务状态'] = f'{state}：部分候选，不代表完整搜索最优'
    path = Path(path)
    with staged_files([path]) as stage:
        with pd.ExcelWriter(stage / path.name, engine="openpyxl") as xw:
            df_s.to_excel(xw, sheet_name="构型汇总", index=False)
            df_d.to_excel(xw, sheet_name="算例明细", index=False)
            if df_v is not None:
                df_v.to_excel(xw, sheet_name="3D 复核对照", index=False)
    return len(results), sum(d.feasible for d in results), len(det)
