"""快速设计 CLI 选项: auto (枚举选胞元) / fixed (指定胞元只定外形)。

applications/cli/design.py runs the route handler with these arguments.
"""
from __future__ import annotations
import argparse, math
from pathlib import Path

from . import sizing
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
    ap.add_argument("--jobs", type=int, default=-1,
                    help="auto 枚举并行进程数请求 (-1=全核, -2=留一核, 1=串行; joblib loky)；"
                         "实际进程数不超过 CPU 线程预算 (--cpu-threads, 默认至多 8)，"
                         "每个进程内候选得到 预算//进程数 的线程预算")
    ap.add_argument("--out", required=True)
    add_run_control_arguments(ap)
    a = ap.parse_args(argv)
    if Path(a.xlsx).resolve() == Path(a.out).resolve():
        ap.error(f'output overlaps input: {a.out}')
    height_m = None
    if a.height is not None:
        height_m = a.height / 1e3
        if (not math.isfinite(a.height) or a.height <= 0
                or not math.isfinite(height_m) or height_m <= 0):
            ap.error(f'--height must be a finite positive number in mm: {a.height}')
    from tm1.applications.protocol.catalog import Catalog
    control = run_control_from_args(a)
    values = dict(
        cases_file=a.xlsx, mode=a.mode, arrangement=a.arrangement,
        cell=_parse_cell(a.cell) if a.mode == "fixed" and a.cell is not None else None,
        nodes=_parse_nodes(a.nodes) if a.mode == "auto" and a.nodes else None,
        refine=a.refine, rho_s_kg_m3=a.rho_s, k_s_W_mK=a.k_s, prop_model=a.prop_model, height_m=height_m,
        jobs=a.jobs, workbook_file=a.out)
    Catalog().validate('quick_design.search', 'args', values)
    return values, control
