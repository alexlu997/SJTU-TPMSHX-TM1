from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from tm1.applications.gui.ui.theme.typography import FONT_STACK
from tm1.postprocess.result_display import COLORMAP_CHOICES, COLORMAP_QUANTITIES, DEFAULT_COLORMAPS, field_spec

_cmap_overrides: dict[str, str] = {}
FONT_STATUS, FONT_BTN, FONT_LABEL, FONT_INPUT, FONT_SECTION, FONT_BTN_RUN = 9, 10, 10, 11, 11, 11
SPACE_XS, SPACE_SM, SPACE_MD, SPACE_LG = 4, 6, 10, 16
RADIUS_INPUT, RADIUS_BTN, RADIUS_CARD = 6, 7, 12

def _colormap_quantity(key_or_quantity: str) -> str:
    return key_or_quantity if key_or_quantity in COLORMAP_QUANTITIES else field_spec(key_or_quantity).quantity

def resolve_cmap(key_or_quantity: str) -> str:
    qty = _colormap_quantity(key_or_quantity)
    return _cmap_overrides.get(qty, DEFAULT_COLORMAPS[qty])

def get_colormap_overrides() -> dict[str, str]:
    return dict(_cmap_overrides)

def set_cmap(quantity: str, cmap: str | None, *, persist: bool = False) -> bool:
    if quantity not in COLORMAP_QUANTITIES:
        raise ValueError(f"Unknown colormap quantity {quantity!r}, expected {COLORMAP_QUANTITIES}")
    if cmap is not None and cmap not in COLORMAP_CHOICES:
        raise ValueError(f"Unknown colormap {cmap!r}, expected {COLORMAP_CHOICES}")
    resolved = DEFAULT_COLORMAPS[quantity] if cmap is None else cmap
    if persist:
        from tm1.applications.gui.controllers.user_storage import save_appearance_setting
        if not save_appearance_setting(f"cmap_{quantity}", resolved):
            return False
    if resolved == DEFAULT_COLORMAPS[quantity]:
        _cmap_overrides.pop(quantity, None)
    else:
        _cmap_overrides[quantity] = resolved
    return True

def apply_saved_colormaps(saved: dict[str, str]) -> None:
    for qty in COLORMAP_QUANTITIES:
        if (val := saved.get(f"cmap_{qty}")) in COLORMAP_CHOICES:
            set_cmap(qty, val)

def oklch_to_hex(L: float, C: float, H_deg: float) -> str:
    h = math.radians(H_deg)
    a, b = C * math.cos(h), C * math.sin(h)
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    rgb = (
        +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    )
    def _enc(u: float) -> int:
        u = max(0.0, min(1.0, u))
        return int(round((12.92 * u if u <= 0.0031308 else 1.055 * (u ** (1.0 / 2.4)) - 0.055) * 255))
    return "#{:02x}{:02x}{:02x}".format(*(_enc(x) for x in rgb))

OKLCH_SPEC: dict[str, dict[str, tuple[float, float, float]]] = {
    "light": {
        "window": (0.924, 0.006, 90), "sunken": (0.948, 0.005, 90), "canvas": (0.975, 0.004, 90),
        "panel": (0.989, 0.003, 90), "popover": (1.000, 0.000, 0), "hover": (0.912, 0.006, 90),
        "seg_on": (1.000, 0.000, 0), "border": (0.882, 0.006, 90), "border_strong": (0.806, 0.008, 90),
        "inp_border": (0.595, 0.008, 90), "label_primary": (0.205, 0.004, 90),
        "label_secondary": (0.395, 0.006, 90), "label_tertiary": (0.512, 0.006, 90),
    },
    "dark": {
        "window": (0.146, 0.005, 258), "sunken": (0.171, 0.006, 258), "canvas": (0.198, 0.006, 258),
        "panel": (0.226, 0.007, 258), "popover": (0.258, 0.008, 258), "hover": (0.246, 0.008, 258),
        "seg_on": (0.292, 0.009, 258), "border": (0.282, 0.008, 258), "border_strong": (0.362, 0.010, 258),
        "inp_border": (0.562, 0.011, 258), "label_primary": (0.945, 0.004, 90),
        "label_secondary": (0.778, 0.006, 258), "label_tertiary": (0.648, 0.007, 258),
    },
}

_THEME_ALIASES = {
    "sheet": "canvas", "drawer": "panel", "island": "popover", "fg": "label_primary",
    "sub": "label_secondary", "tert": "label_tertiary", "muted": "label_tertiary",
    "placeholder": "label_tertiary", "surface_base": "window", "surface_raised": "panel",
    "surface_elevated": "popover", "surface_overlay": "popover", "border_subtle": "border",
    "bg": "window", "val": "accent_fg", "card_bg": "panel", "card_border": "border",
    "scroll_bg": "sunken", "inp_bg": "popover", "inp_fg": "label_primary", "inp_focus": "accent",
    "combo_list_bg": "popover", "combo_list_fg": "label_primary", "combo_sel": "accent_soft",
    "combo_border": "border_strong", "combo_hover_border": "accent", "fig_bg": "canvas",
    "ax_bg": "canvas", "ax_text": "label_primary", "ax_spine": "border_strong",
    "zone_line": "label_secondary", "zone_fill": "accent", "splitter": "border",
    "splitter_hover": "accent", "tab_on_bg": "accent_fg", "tab_on_fg": "on_accent",
    "tab_off_fg": "label_secondary", "tab_off_border": "border", "tab_off_hover": "hover",
    "tab_disabled_fg": "label_tertiary", "prog_chunk": "accent", "scroll_handle": "border_strong",
    "scroll_handle_hover": "inp_border", "accent_primary": "accent", "accent_green": "ok",
    "accent_orange": "data_b", "search_hl": "warn", "title_fg": "label_primary",
    "mpl_subtitle": "label_secondary", "sub_fg": "label_secondary", "val_empty_fg": "label_tertiary",
    "inlet_color": "inlet_a", "outlet_color": "inlet_b", "wireframe": "label_secondary",
    "pane_edge": "border", "pane_grid": "border", "vp_bg_3d": "canvas", "glass_top": "panel",
    "glass_bottom": "panel", "glass_edge_light": "border", "glass_edge_shade": "border",
    "chk_bg": "popover", "chk_border": "inp_border", "chk_hover_border": "accent",
    "chk_hover_bg": "hover", "chk_checked_bg": "accent", "chk_checked_border": "accent",
    "chk_indicator_border": "inp_border", "btn_sec_fg": "label_primary",
    "btn_sec_border": "border_strong", "btn_sec_hover_bg": "hover", "btn_tert_fg": "label_secondary",
    "btn_tert_border": "border", "btn_tert_hover_bg": "hover",
}

def _build_p2_theme(mode: str, extras: dict[str, Any]) -> dict[str, Any]:
    d: dict[str, Any] = {k: oklch_to_hex(*v) for k, v in OKLCH_SPEC[mode].items()}
    d["row_hover"] = d["hover"] if mode == "light" else d["seg_on"]
    d.update(extras)
    d.update({k: d[src] for k, src in _THEME_ALIASES.items()})
    d.update(mono_family=FONT_STACK, sans_family=FONT_STACK, switch_thumb="#FFFFFF")
    return d

_THEMES: dict[str, dict[str, Any]] = {
    "light": _build_p2_theme("light", dict(
        primary_bg="#1B1B19", primary_fg="#FAF9F6", primary_hover="#2B2B28",
        accent="#0E6275", accent_fg="#0B5161", accent_soft="#E5F0F2", on_accent="#FFFFFF",
        ok="#176B3E", warn="#96530C", err="#B43025", ok_soft="#E7F2EB", warn_soft="#F6EEE2", err_soft="#F7E9E7",
        data_a="#0E6275", data_b="#B65419", inlet_a="#C85A17", inlet_b="#1B5E9E",
        triad_x="#C23B3B", triad_y="#2E8F43", triad_z="#2B62B8",
        t_neutral="14,98,117", t_a="14,98,117", t_b="182,84,25", btn_primary_rgb="27,27,25", btn_long_rgb="182,84,25",
        canvas_accents=["#0E6275", "#B65419", "#176B3E", "#6E56CF", "#96530C", "#686663"],
        shadow_ambient=(20, 19, 16, 15), shadow_key=(20, 19, 16, 24),
        shadow_drawer_ambient=(20, 19, 16, 22), shadow_drawer_key=(20, 19, 16, 34), scrim=(18, 18, 16, 40),
    )),
    "dark": _build_p2_theme("dark", dict(
        primary_bg="#ECECE7", primary_fg="#141618", primary_hover="#FFFFFF",
        accent="#3DA8BD", accent_fg="#75D2E3", accent_soft="#152A30", on_accent="#0D1518",
        ok="#4CC385", warn="#E2A449", err="#EF7A72", ok_soft="#13261C", warn_soft="#2A2115", err_soft="#301B1B",
        data_a="#52C1D6", data_b="#E39256", inlet_a="#F08C42", inlet_b="#4BA8F0",
        triad_x="#F07474", triad_y="#56C870", triad_z="#6AA6F8",
        t_neutral="61,168,189", t_a="82,193,214", t_b="227,146,86", btn_primary_rgb="236,236,231", btn_long_rgb="227,146,86",
        canvas_accents=["#52C1D6", "#E39256", "#4CC385", "#A78BFA", "#E2A449", "#8C8F93"],
        shadow_ambient=(0, 0, 0, 88), shadow_key=(0, 0, 0, 130),
        shadow_drawer_ambient=(0, 0, 0, 118), shadow_drawer_key=(0, 0, 0, 168), scrim=(0, 0, 0, 72),
    )),
}

_active_theme = "light"
_DENSITY_PROFILES = {"compact": {"pad_scale": 0.55, "font_bump": -1}, "cozy": {"pad_scale": 1.00, "font_bump": 0}, "comfortable": {"pad_scale": 1.40, "font_bump": 1}}
_active_density = "cozy"

def get_theme() -> dict[str, Any]: return _THEMES[_active_theme]
def get_theme_name() -> str: return _active_theme
def get_density() -> str: return _active_density
def glass_surface(t: dict[str, Any]) -> str: return f"background:{t['panel']};border:1px solid {t['border']};border-radius:{RADIUS_CARD}px;"

def set_theme(name: str) -> None:
    global _active_theme
    if name not in _THEMES:
        raise ValueError(f"Unknown theme {name!r}, expected {list(_THEMES)}")
    _active_theme = name

def set_density(name: str) -> None:
    global _active_density
    if name not in _DENSITY_PROFILES:
        raise ValueError(f"Unknown density {name!r}, expected {list(_DENSITY_PROFILES)}")
    _active_density = name

def set_accent_override(hex_color: str | None) -> None:
    if not hex_color:
        return
    for t in _THEMES.values():
        for k in ("accent", "accent_primary", "inp_focus", "chk_checked_bg", "chk_checked_border", "prog_chunk"):
            t[k] = hex_color

def seg_styles(
    t: Mapping[str, Any], *, font_size: str = "12px", pad: str = "0 8px",
    shell_border: bool = False, disabled_fg: bool = False, selector: str = "QFrame",
) -> tuple[str, str, str]:
    border = f"1px solid {t['border']}" if shell_border else "none"
    shell = f"{selector} {{ background: {t['sunken']}; border: {border}; border-radius: {RADIUS_BTN}px; }}"
    on = f"QPushButton {{ background: {t['seg_on']}; color: {t['fg']}; border: 1px solid {t['border']}; border-radius: 5px; padding: {pad}; font-size: {font_size}; font-weight: 600; }}"
    dis = f"QPushButton:disabled {{ color: {t['tab_disabled_fg']}; }}" if disabled_fg else ""
    off = f"QPushButton {{ background: transparent; color: {t['sub']}; border: none; border-radius: 5px; padding: {pad}; font-size: {font_size}; font-weight: 400; }}QPushButton:hover {{ color: {t['fg']}; }}{dis}"
    return shell, on, off

def pill_btn_qss(t: Mapping[str, Any]) -> str:
    return (
        f"QPushButton {{ background: {t['panel']}; color: {t['fg']}; border: 1px solid {t['border']}; "
        f"border-radius: {RADIUS_BTN}px; padding: 0 10px; font-size: 9.5pt; font-weight: 500; }}"
        f"QPushButton:hover {{ background: {t['hover']}; border-color: {t['border_strong']}; }}"
    )

def flat_row_qss(t: Mapping[str, Any], *, extra: str = "", disabled: bool = False) -> str:
    dis = f"QPushButton:disabled {{ color: {t['tert']}; }}" if disabled else ""
    return f"QPushButton {{ background: transparent; border: none; border-radius: {RADIUS_BTN}px; text-align: left; {extra} }}QPushButton:hover {{ background: {t['row_hover']}; }}{dis}"

def _btn_qss(base: str, hover: str, disabled: str, *, pressed: str = "", focus: str = "", checked: str = "") -> str:
    out = f"QPushButton{{{base}}}QPushButton:hover{{{hover}}}"
    if pressed: out += f"QPushButton:pressed{{{pressed}}}"
    if checked: out += f"QPushButton:checked{{{checked}}}"
    if focus: out += f"QPushButton:focus{{{focus}}}"
    return out + f"QPushButton:disabled{{{disabled}}}"

def _build_styles(theme_name: str | None = None) -> dict[str, str]:
    theme_name = _active_theme if theme_name is None else theme_name
    t, dp = _THEMES[theme_name], _DENSITY_PROFILES[_active_density]
    pad_scale, bump = dp["pad_scale"], int(dp["font_bump"])
    _fi, _fl, _fsec, _fs = max(9, 13 + bump), max(9, 12 + bump), max(9, 12 + bump), max(8, 11 + bump)
    _pv, _ph = max(1, int(round(3 * pad_scale))), max(1, int(round(8 * pad_scale)))
    _fv, _fh, _mono, _ring = max(1, _pv - 1), max(1, _ph - 1), t["mono_family"], t["accent"]
    title = (
        f"QLabel, QLabel#secTitle{{background:{t['sunken']}; color:{t['sub']}; border:none; "
        f"border-top:1px solid {t['border']}; border-bottom:1px solid {t['border']}; "
        f"font-weight:600; font-size:{_fsec}px; padding:6px 14px; qproperty-alignment: AlignLeft | AlignVCenter;}}"
    )
    frame = "QFrame{background:transparent; border:none; border-radius:0px; padding:0px;}"
    btn_primary = _btn_qss(
        f"border-radius:{RADIUS_BTN}px; color:{t['primary_fg']}; font-weight:600; font-size:13px; padding:0 14px; min-height:30px; background:{t['primary_bg']}; border:none;",
        f"background:{t['primary_hover']};", f"background:{t['sunken']}; color:{t['tert']}; border:1px solid {t['border']};",
        pressed=f"background:{t['primary_bg']};", focus=f"border:2px solid {_ring}; padding:0 12px;",
    )
    arrow = (Path(__file__).resolve().parents[1] / "assets" / "icons" / f"chevron-down-{theme_name}.svg").as_posix()
    scrollbar = (
        "QScrollBar:vertical{background:transparent; width:5px; margin:4px 1px; border:none;}"
        f"QScrollBar::handle:vertical{{background:{t['border_strong']}; border:none; border-radius:2px; min-height:36px;}}"
        f"QScrollBar::handle:vertical:hover{{background:{t['inp_border']};}}"
        "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical{height:0; width:0; border:none; background:transparent;}"
        "QScrollBar::up-arrow:vertical, QScrollBar::down-arrow:vertical{image:none; width:0; height:0; border:none;}"
        "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical{background:transparent; border:none;}"
        "QAbstractScrollArea::corner{background:transparent; border:none;}"
    )
    return {
        "BG": t["window"],
        "LBL": f"color:{t['sub']}; font-size:{_fl}px; font-weight:400; border:none; background:transparent;",
        "SUB": f"color:{t['tert']}; font-size:{_fs}px; font-weight:400; border:none; background:transparent;",
        "VAL": (
            f"QLabel{{color:{t['fg']}; font-family:{_mono}; font-size:{_fi}px; font-weight:500; border:none; background:transparent;}}"
            f'QLabel[valState="empty"]{{color:{t["tert"]}; font-weight:400;}}'
            f'QLabel[valState="filled"]{{color:{t["fg"]}; font-weight:500;}}'
        ),
        "VAL_WARN": f"color:{t['warn']}; font-family:{_mono}; font-size:{_fi}px; font-weight:600; border:none; background:transparent;",
        "INP": (
            f"QLineEdit{{background:{t['popover']}; color:{t['fg']}; font-family:{_mono}; border:1px solid {t['inp_border']}; "
            f"border-radius:{RADIUS_INPUT}px; font-size:{_fi}px; font-weight:400; min-height:24px; padding:{_pv}px {_ph}px; min-width:56px; "
            f"selection-background-color:{t['accent_soft']}; selection-color:{t['fg']};}}"
            f"QLineEdit:hover{{border:1px solid {t['accent']};}}QLineEdit:focus{{border:2px solid {t['accent']}; padding:{_fv}px {_fh}px;}}"
            f'QLineEdit[inpError="true"]{{border:2px solid {t["err"]}; padding:{_fv}px {_fh}px;}}'
            f'QLineEdit[inpError="true"]:focus{{border:2px solid {t["err"]};}}'
            f'QLineEdit[searchMatch="true"]{{border:2px solid {t["warn"]}; padding:{_fv}px {_fh}px;}}'
            f"QLineEdit:disabled{{color:{t['tert']}; background:{t['sunken']}; border-color:{t['border']};}}"
        ),
        "T_NEUTRAL": title, "T_A": title, "T_B": title, "F_NEUTRAL": frame, "F_A": frame, "F_B": frame,
        "BTN_PRIMARY": btn_primary, "BTN_LONG": btn_primary,
        "BTN_SECONDARY": _btn_qss(
            f"border-radius:{RADIUS_BTN}px; color:{t['fg']}; font-weight:500; font-size:13px; padding:0 12px; min-height:30px; background:{t['panel']}; border:1px solid {t['border']};",
            f"background:{t['hover']}; border-color:{t['border_strong']};", f"color:{t['tert']}; background:{t['sunken']}; border-color:{t['border']};",
            pressed=f"background:{t['sunken']};", focus=f"border:2px solid {_ring}; padding:0 11px;",
        ),
        "BTN_TERTIARY": _btn_qss(
            f"border-radius:{RADIUS_INPUT}px; color:{t['fg']}; font-weight:400; font-size:12px; padding:0 10px; min-height:26px; background:{t['panel']}; border:1px solid {t['border_strong']};",
            f"background:{t['hover']};", f"color:{t['tert']}; border-color:{t['border']}; background:transparent;",
            pressed=f"background:{t['sunken']};", focus=f"border:2px solid {_ring}; padding:0 9px;",
        ),
        "BTN_GHOST": _btn_qss(
            f"border-radius:{RADIUS_INPUT}px; color:{t['sub']}; font-weight:400; font-size:12px; padding:0 8px; min-height:24px; background:transparent; border:none;",
            f"background:{t['hover']}; color:{t['fg']};", f"color:{t['tert']};",
            checked=f"background:{t['sunken']}; border:1px solid {t['border']}; color:{t['fg']}; font-weight:600;",
        ),
        "BTN_ACTION": _btn_qss(
            f"background:transparent; border:none; color:{t['accent_fg']}; min-height:20px; max-height:20px; padding:0 4px; font-size:12px; font-weight:500; border-radius:5px;",
            f"background:{t['hover']};", f"color:{t['tert']};",
        ),
        "SCROLLBAR": scrollbar,
        "COMBO": (
            f"QComboBox{{color:{t['fg']}; background:{t['popover']}; border:1px solid {t['inp_border']}; border-radius:{RADIUS_INPUT}px; "
            f"font-size:{_fi}px; font-weight:400; min-height:24px; padding:2px 24px 2px 8px; combobox-popup:0;}}"
            f"QComboBox:hover{{border:1px solid {t['accent']};}}QComboBox:focus{{border:2px solid {t['accent']}; padding:1px 23px 1px 7px;}}"
            "QComboBox:editable{padding:2px 1px 2px 8px;}QComboBox:editable:focus{padding:1px 0px 1px 7px;}"
            "QComboBox::drop-down{subcontrol-origin:border; subcontrol-position:top right; width:22px; margin:1px; border:none; background:transparent;}"
            f'QComboBox::down-arrow{{image:url("{arrow}"); width:11px; height:11px;}}'
            f"QComboBox:disabled{{color:{t['tert']}; background:{t['sunken']}; border:1px solid {t['border']};}}"
            "QComboBox::drop-down:disabled{background:transparent;}"
            f"QComboBox QAbstractItemView{{background:{t['popover']}; color:{t['fg']}; font-size:{_fi}px; font-weight:400; "
            f"selection-background-color:{t['accent_soft']}; selection-color:{t['fg']}; border:1px solid {t['border_strong']}; border-radius:6px; padding:4px; outline:none;}}"
            "QComboBox QAbstractItemView::item{min-height:26px; padding:3px 8px;}" + scrollbar
        ),
    }

def apply_mpl_theme() -> None:
    import matplotlib as mpl
    from tm1.applications.gui.ui.theme.typography import screen_matplotlib_font_families
    t, families = get_theme(), list(screen_matplotlib_font_families())
    f0 = families[0]
    mpl.rcParams.update({
        "figure.facecolor": t["fig_bg"], "axes.facecolor": t["ax_bg"], "text.color": t["fg"],
        "axes.labelcolor": t["sub"], "xtick.color": t["tert"], "ytick.color": t["tert"],
        "axes.edgecolor": t["border_strong"], "figure.edgecolor": t["fig_bg"], "axes.unicode_minus": True,
        "path.simplify": True, "path.simplify_threshold": 1.0, "agg.path.chunksize": 10000,
        "font.family": families, "font.sans-serif": families, "font.serif": families, "font.monospace": families,
        "font.weight": "normal", "axes.titleweight": "normal", "figure.titleweight": "normal",
        "axes.titlesize": 12, "axes.labelweight": "normal", "xtick.labelsize": 9, "ytick.labelsize": 9,
        "mathtext.fontset": "custom", "mathtext.rm": f0, "mathtext.it": f"{f0}:italic", "mathtext.bf": f"{f0}:bold",
        "mathtext.bfit": f"{f0}:italic:bold", "mathtext.sf": f0, "mathtext.tt": f0, "mathtext.cal": f0,
        "mathtext.default": "it", "mathtext.fallback": "stix", "legend.frameon": True, "legend.framealpha": 0.95,
    })

def _btn_styles() -> dict[str, str]:
    s = _build_styles()
    return {"tertiary": s["BTN_TERTIARY"], "secondary": s["BTN_SECONDARY"]}
