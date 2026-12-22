from itertools import chain
import numpy as np
from tm1.applications.gui.ui.theme.symbols import MPL
from tm1.applications.gui.ui.theme.theme import get_theme

def _pt(normal, cross, a, b, c):
    p = [0., 0., 0.]
    p[normal], p[cross[0]], p[cross[1]] = a, b, c
    return p

def draw_layout_rect_3d(window, ax, L, H, Lz):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from tm1.data_types.validator import cross_axes_for_dir
    _t = get_theme()
    Lmm, Hmm, Lzmm = L * 1000, H * 1000, Lz * 1000
    pts = np.array([[0, 0, 0], [Lmm, 0, 0], [Lmm, Hmm, 0], [0, Hmm, 0],
                    [0, 0, Lzmm], [Lmm, 0, Lzmm], [Lmm, Hmm, Lzmm], [0, Hmm, Lzmm]])
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
        ax.plot(*zip(pts[i], pts[j]), color=_t['wireframe'], lw=2.0, alpha=0.9)

    drag_artists, extents, max_dim = [], [Lmm, Hmm, Lzmm], max(Lmm, Hmm, Lzmm)
    arrow_scale = max_dim * 0.14
    fluid_colors = {'A': _t['inlet_color'], 'B': _t['outlet_color']}

    def _draw_fluid(cfg, label_tag):
        d, color = cfg['dir'], fluid_colors[label_tag]
        normal, cross_names = d // 2, cross_axes_for_dir(d)
        cross = ['XYZ'.index(a) for a in cross_names]
        for end, zh_end in (('in', '入口'), ('out', '出口')):
            at_high = (d % 2 == 1) if end == 'in' else (d % 2 == 0)
            face, outward = (extents[normal] if at_high else 0.), (1.0 if at_high else -1.0)
            ctr, width = cfg[f'{end}_ctr'] * 1000, cfg[f'{end}_w'] * 1000
            c2, w2 = cfg.get(f'{end}_z_ctr'), cfg.get(f'{end}_z_w')
            ctr2 = extents[cross[1]] / 2 if c2 is None else c2 * 1000
            width2 = extents[cross[1]] if w2 is None else w2 * 1000
            lo, hi = max(0., ctr - width / 2), min(extents[cross[0]], ctr + width / 2)
            lo2, hi2 = max(0., ctr2 - width2 / 2), min(extents[cross[1]], ctr2 + width2 / 2)
            poly = Poly3DCollection(
                [[_pt(normal, cross, face, a, b) for a, b in ((lo, lo2), (hi, lo2), (hi, hi2), (lo, hi2))]],
                alpha=0.30, facecolor=color, edgecolor=_t['ax_text'], linewidths=1.2,
            )
            ax.add_collection3d(poly)
            drag_artists.append(poly)
            mid1, mid2 = (lo + hi) / 2.0, (lo2 + hi2) / 2.0
            start = _pt(normal, cross, face + outward * (arrow_scale if end == 'in' else arrow_scale * 0.15), mid1, mid2)
            vec = [0., 0., 0.]
            vec[normal] = (-outward if end == 'in' else outward) * arrow_scale * 0.85
            drag_artists.append(ax.quiver(*start, *vec, color=color, arrow_length_ratio=0.35, linewidth=1.8))
            a1, a2 = cross_names[0].lower(), cross_names[1].lower()
            drag_artists.append(ax.text(
                *_pt(normal, cross, face + outward * (arrow_scale * 1.35), mid1, mid2),
                f"{label_tag} {zh_end}\n{a1} {lo:g}–{hi:g} · {a2} {lo2:g}–{hi2:g}",
                color=color, fontsize=8.5, fontweight='semibold', ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=_t['popover'], edgecolor=color, linewidth=0.8, alpha=0.92),
            ))

    for side in ('A', 'B'):
        try: _draw_fluid(window._fluid_config(side), side)
        except Exception as err:
            if hasattr(window, 'dialogs'):
                window.dialogs.notify(f"Layout: Fluid {side} skipped — {err}", kind="warn", duration_ms=4000)

    tlen = max_dim * 0.06
    for vec, key in (((tlen, 0, 0), 'triad_x'), ((0, tlen, 0), 'triad_y'), ((0, 0, tlen), 'triad_z')):
        drag_artists.append(ax.quiver(0, 0, 0, *vec, color=_t[key], arrow_length_ratio=0.3, linewidth=1.8))

    for set_lbl, set_ticks, key, span in (
        (ax.set_xlabel, ax.set_xticks, "x_mm", Lmm), (ax.set_ylabel, ax.set_yticks, "y_mm", Hmm),
        (ax.set_zlabel, ax.set_zticks, "z_mm", Lzmm),
    ):
        set_lbl(MPL[key], color=_t['ax_text'], fontsize=11, fontweight='bold', labelpad=10)
        set_ticks([0, mid, span] if (span >= 100 and 0 < (mid := round(span / 100) * 50) < span) else [0, span])
    ax.tick_params(colors=_t['ax_text'], labelsize=9)
    try:
        for pane_axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane_axis.pane.fill = False; pane_axis.pane.set_edgecolor(_t['pane_edge'])
            pane_axis._axinfo['grid'].update({'color': _t['pane_grid'], 'linestyle': ':', 'linewidth': 0.7})
    except Exception: pass
    ax.set_title('计算域', color=_t['ax_text'], fontsize=11, fontweight='bold', pad=10)

    canvas = ax.figure.canvas
    if not hasattr(canvas, '_orig_wheel_event'):
        canvas._orig_wheel_event = canvas.wheelEvent
    for cid in getattr(canvas, '_tpms_fast_drag_cids', ()):
        try: canvas.mpl_disconnect(cid)
        except Exception: pass

    def _set_drag_visible(visible):
        changed = False
        for p in drag_artists:
            if p.get_visible() != visible:
                p.set_visible(visible); changed = True
        if changed:
            canvas.draw_idle()

    def _apply_dist():
        if (d := getattr(ax, '_tpms_intended_dist', None)) is None:
            return
        for name in ('dist', '_dist'):
            if hasattr(ax, name):
                try: setattr(ax, name, d)
                except Exception: pass

    def _qt_wheel_zoom_3d(evt):
        if (delta := evt.angleDelta().y()) == 0:
            evt.ignore(); return
        cur = float(getattr(ax, '_tpms_intended_dist', getattr(ax, '_dist', getattr(ax, 'dist', 10.0))))
        ax._tpms_intended_dist = max(3.0, min(30.0, cur * (0.88 if delta > 0 else 1.14)))
        _apply_dist(); canvas.draw_idle(); evt.accept()

    canvas.wheelEvent = _qt_wheel_zoom_3d
    canvas._tpms_fast_drag_cids = [
        canvas.mpl_connect('button_press_event', lambda evt: evt.inaxes is ax and _set_drag_visible(False)),
        canvas.mpl_connect('button_release_event', lambda _evt: (_set_drag_visible(True), _apply_dist(), canvas.draw_idle())),
        canvas.mpl_connect('draw_event', lambda _evt: _apply_dist()),
    ]
    min_dim = min(Lmm, Hmm, Lzmm)
    aspect = (1.0, (Hmm / max_dim) ** 0.5, (Lzmm / max_dim) ** 0.5) if (min_dim > 0 and max_dim / min_dim > 3.0) else (Lmm, Hmm, Lzmm)
    try: ax.set_box_aspect(aspect)
    except Exception: pass
    ax.view_init(elev=22, azim=-52)
    try:
        ax.figure.subplots_adjust(left=0.0, right=1.0, top=0.94, bottom=0.0)
        ax.set_position([0.02, 0.04, 0.84, 0.84])
    except Exception: pass
    for artist in chain(ax.collections, ax.lines, ax.texts, (ax.xaxis.label, ax.yaxis.label, ax.zaxis.label, ax.title)):
        try: artist.set_clip_on(False)
        except Exception: pass
