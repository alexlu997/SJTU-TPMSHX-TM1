from __future__ import annotations

import logging
import os
import sys

_ROOT_NAME = "tm1"
_configured = False

class _StdoutHandler(logging.StreamHandler):

    def __init__(self):
        super().__init__(sys.stdout)

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, value):  # noqa: D401 - deliberate no-op
        pass

def _configure_root():
    global _configured
    if _configured:
        return
    root = logging.getLogger(_ROOT_NAME)
    if not root.handlers:
        h = _StdoutHandler()
        if os.environ.get("TPMSHX_LOG_TS", "0") == "1":
            fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
            h.setFormatter(logging.Formatter(fmt, datefmt="%H:%M:%S"))
        else:
            h.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(h)
    level_name = os.environ.get("TPMSHX_LOG_LEVEL", "INFO").upper()
    root.setLevel(getattr(logging, level_name, logging.INFO))
    root.propagate = False   # never duplicate into the stdlib root logger
    _configured = True

def get_logger(name: str) -> logging.Logger:
    _configure_root()
    return logging.getLogger(f"{_ROOT_NAME}.{name.removeprefix('tm1.')}")

def log_zone_report(stats):
    log = get_logger('tm1.solvers.backends.capture_2d')
    log.info("\n[ZONE STATISTICS]")
    log.info(format_zone_report(stats))

def format_zone_report(stats):
    lines = []
    for s in stats:
        if s['n_cells'] == 0:
            lines.append(f"  {s['name']}: (empty)")
            continue
        lines.append(f"  {s['name']} (L={s['L_mm']}mm, t={s['t_mm']}mm, "
                     f"{s['n_cells']} cells):")
        lines.append(f"    Ta: {s['Ta_mean']:.1f} +/- {s['Ta_std']:.1f} K "
                     f"[{s['Ta_min']:.1f}, {s['Ta_max']:.1f}]")
        lines.append(f"    Tb: {s['Tb_mean']:.1f} +/- {s['Tb_std']:.1f} K "
                     f"[{s['Tb_min']:.1f}, {s['Tb_max']:.1f}]")
        lines.append(f"    Ts: {s['Ts_mean']:.1f} +/- {s['Ts_std']:.1f} K")
        if 'umag_mean' in s:
            lines.append(f"    |U|: {s['umag_mean']:.3f} m/s "
                         f"(CV={s['umag_cv']:.1%})")
        if 'P_spread' in s:
            lines.append(f"    P spread: {s['P_spread']:.1f} Pa")
    return '\n'.join(lines)
