"""快速设计 CLI 选项: auto (枚举选胞元) / fixed (指定胞元只定外形)。

applications/cli/design.py runs the route handler with these arguments.
"""
from __future__ import annotations
import argparse, math
from pathlib import Path

from . import record, sizing
from .verify_3d import MAX_APPROVED_LOW_RE_HEAT_SHARE
from .workflow import DEFAULT_ARRANGEMENT, DEFAULT_PROP_MODEL
from tm1.applications.cli.cli_options import add_run_control_arguments, run_control_from_args

def _parse_cell(s):           # "Diamond,7,0.5"
    topo, l, t = s.split(",")
    return dict(topology=topo, L_cell_mm=float(l), t_wall_mm=float(t))

def _parse_nodes(s):          # "Diamond,Gyroid:6,7:0.4,0.5"
    topo, ls, ts = s.split(":")
    return dict(topologies=topo.split(","),
                L_cell_mm=[float(x) for x in ls.split(",")],
                t_wall_mm=[float(x) for x in ts.split(",")])

def route_values(argv=None):
    """Parse the CLI options and return the validated quick_design.search arguments and the RunControl."""
    default_rho = str(sizing.RHO_S).removesuffix(".0")
    default_ks = str(sizing.K_STEEL).removesuffix(".0")
    ap = argparse.ArgumentParser(prog="main.py design", description="TPMS 快速设计 (单模块)")
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--mode", choices=["auto", "fixed"], default="auto",
                    help="fixed=baseline(固定 l,t); auto=优化(放开 l,t 枚举)")
    ap.add_argument("--cell", help="fixed 模式: topo,l,t")
    ap.add_argument("--nodes", help="auto 模式: topo:l:t 列表")
    ap.add_argument("--arrangement", choices=["cross", "counter"], default=DEFAULT_ARRANGEMENT,
                    help="流动布置: cross=交叉流(默认); counter=逆流")
    ap.add_argument("--refine", action="store_true",
                    help="auto 后对最优件做 warm-start 联合精修 (连续 l,t)")
    ap.add_argument("--rho-s", type=float, default=sizing.RHO_S,
                    help=f"固体材料密度 kg/m³ (默认 {default_rho} = 304 不锈钢)")
    ap.add_argument("--k-s", type=float, default=sizing.K_STEEL,
                    help=f"固体热导率 W/(m·K) (默认 {default_ks} = 304SS; 铝~150 铜~300)")
    ap.add_argument("--prop-model", choices=["const", "mean"], default=DEFAULT_PROP_MODEL,
                    help="mean=再按入口/出口均温更新物性求解一次(默认)；const=入口物性求解一次。"
                         "压降均用入口物性；水侧 Nu 的 Pr 均固定取 320 K / 0.2 MPa")
    ap.add_argument("--height", type=float, default=None,
                    help="矩形迎风固定高 H [mm] (默认不启用 = 方形迎风 s×s；须为有限正数)")
    ap.add_argument("--max-span-mm", type=float, default=None,
                    help="外包宽上限 s_max [mm] (默认 450 mm；支持米级如 2000)")
    ap.add_argument("--max-length-mm", type=float, default=None,
                    help="外包流向长上限 Lx_max [mm] (默认 450 mm；支持米级如 2000)")
    ap.add_argument("--df-mode", choices=["cfd_smooth", "experimental"], default="cfd_smooth",
                    help="快速设计压降阻力口径 (默认 cfd_smooth；experimental 仅对惯性项 cF 乘 3D 标定因子)")
    ap.add_argument("--jobs", type=int, default=-1,
                    help="auto 枚举并行进程数请求 (-1=全核, -2=留一核, 1=串行; joblib loky)；"
                         "实际进程数不超过 CPU 线程预算 (--cpu-threads, 默认至多 8)，"
                         "每个进程内候选得到 预算//进程数 的线程预算")
    ap.add_argument("--out", required=True)
    ap.add_argument("--record", default=None,
                    help="可选输出结构化记录路径（文件名须为 quick_design.json 以便 records.read_record 重开）")
    ap.add_argument("--verify-3d", action="store_true",
                    help="对可行 Top-K 候选执行 3D 复核与细网核对")
    ap.add_argument("--verify-top-k", type=int, default=3,
                    help="3D 复核候选数 Top-K (默认 3)")
    ap.add_argument("--verify-df-mode", choices=["cfd_smooth", "experimental"], default=None,
                    help="3D 复核单一阻力口径 (默认继承 --df-mode)")
    ap.add_argument("--verify-ports", choices=["full_open", "shanghai_staggered"], default="full_open",
                    help="3D 复核端口布置模板 (默认 full_open)")
    ap.add_argument("--verify-port-wall-refine", choices=["auto", "on", "off"], default="auto",
                    help="3D 复核端口壁面加密 (默认 auto: 自动核验米级首层比例)")
    ap.add_argument("--verify-no-fine-check", action="store_true",
                    help="跳过细网终验 (结果仅标为待核，不可作为正式或探索推荐)")
    ap.add_argument("--verify-allow-low-re-corners", action="store_true",
                    help="3D 复核研究开关: 允许低 Re 死角热负荷占比 <= 上限 (仅用于探索推荐)")
    ap.add_argument("--verify-max-low-re-heat-share", type=float, default=MAX_APPROVED_LOW_RE_HEAT_SHARE,
                    help="低 Re 死角单侧无符号热负荷占比上限 (0..0.05, 默认 0.05)")
    ap.add_argument("--verify-allow-df-speed-admission", action="store_true",
                    help="3D 复核研究开关: 允许准备窗内但超标定速度门的工况进入探索排名 (决策 1c-A)")
    add_run_control_arguments(ap)
    a = ap.parse_args(argv)
    if Path(a.xlsx).resolve() == Path(a.out).resolve():
        ap.error(f'output overlaps input: {a.out}')
    if a.record is not None:
        rec_path = Path(a.record)
        if rec_path.name != record.FILE_NAME:
            ap.error(
                f'--record filename must be {record.FILE_NAME!r} so records.read_record can open it '
                f'(got {rec_path.name!r})'
            )
        rec_resolved = rec_path.resolve()
        if rec_resolved == Path(a.xlsx).resolve() or rec_resolved == Path(a.out).resolve():
            ap.error(f'--record overlaps input or output workbook: {a.record}')

    def _parse_mm(raw, flag):
        if raw is None:
            return None
        meters = raw / 1e3
        if not math.isfinite(raw) or raw <= 0 or not math.isfinite(meters) or meters <= 0:
            ap.error(f'{flag} must be a finite positive number in mm: {raw}')
        return meters

    height_m = _parse_mm(a.height, '--height')
    max_span_m = _parse_mm(a.max_span_mm, '--max-span-mm')
    max_length_m = _parse_mm(a.max_length_mm, '--max-length-mm')
    if a.verify_top_k < 1:
        ap.error(f'--verify-top-k must be >= 1: {a.verify_top_k}')
    if (not math.isfinite(a.verify_max_low_re_heat_share)
            or not 0.0 <= a.verify_max_low_re_heat_share <= MAX_APPROVED_LOW_RE_HEAT_SHARE):
        ap.error(
            f'--verify-max-low-re-heat-share must be in [0, {MAX_APPROVED_LOW_RE_HEAT_SHARE}]: '
            f'{a.verify_max_low_re_heat_share}'
        )

    from tm1.applications.protocol.catalog import Catalog
    control = run_control_from_args(a)
    values = dict(
        cases_file=a.xlsx, mode=a.mode, arrangement=a.arrangement,
        cell=_parse_cell(a.cell) if a.mode == "fixed" and a.cell is not None else None,
        nodes=_parse_nodes(a.nodes) if a.mode == "auto" and a.nodes else None,
        refine=a.refine, rho_s_kg_m3=a.rho_s, k_s_W_mK=a.k_s, prop_model=a.prop_model, height_m=height_m,
        jobs=a.jobs, workbook_file=a.out)
    if max_span_m is not None:
        values['max_span_m'] = max_span_m
    if max_length_m is not None:
        values['max_length_m'] = max_length_m
    if a.df_mode != "cfd_smooth":
        values['df_mode'] = a.df_mode
    if a.record is not None:
        values['record_file'] = a.record
    if a.verify_3d:
        verify_df_mode = a.df_mode if a.verify_df_mode is None else a.verify_df_mode
        if a.df_mode == "experimental" and verify_df_mode != "experimental":
            ap.error(
                "--df-mode experimental cannot be paired with --verify-df-mode cfd_smooth; "
                "Quick Design and 3D verification must use the same drag basis"
            )
        pwr_map = {'auto': 'auto', 'on': True, 'off': False}
        verify_spec = dict(
            enabled=True,
            top_k=a.verify_top_k,
            df_mode=verify_df_mode,
            port_template=a.verify_ports,
            port_wall_refine=pwr_map[a.verify_port_wall_refine],
            fine_check=not a.verify_no_fine_check,
            allow_low_re_corners=a.verify_allow_low_re_corners,
            max_low_re_heat_share=a.verify_max_low_re_heat_share,
        )
        if a.verify_allow_df_speed_admission:
            verify_spec['allow_df_speed_admission'] = True
        values['verify_3d'] = verify_spec
    Catalog().validate('quick_design.search', 'args', values)
    return values, control
