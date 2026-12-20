import numpy as np

from .theme import get_theme

def draw_layout_rect_3d(window, ax, L, H, Lz):
    _t = get_theme()
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    Lmm, Hmm, Lzmm = L * 1000, H * 1000, Lz * 1000

    pts = np.array([
        [0, 0, 0], [Lmm, 0, 0], [Lmm, Hmm, 0], [0, Hmm, 0],
        [0, 0, Lzmm], [Lmm, 0, Lzmm], [Lmm, Hmm, Lzmm], [0, Hmm, Lzmm],
    ])
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
             (0,4),(1,5),(2,6),(3,7)]
    for i, j in edges:
        ax.plot(*zip(pts[i], pts[j]), color=_t['wireframe'], lw=2.0,
                alpha=0.9)

    face_patches = []
    drag_artists = []

    def _face_patch(verts, color, alpha):
        poly = Poly3DCollection([verts], alpha=alpha, facecolor=color,
                                 edgecolor=_t['ax_text'], linewidths=1.2)
        ax.add_collection3d(poly)
        face_patches.append(poly)
        drag_artists.append(poly)

    FLUID_COLORS = {
        'A': _t['inlet_color'],
        'B': _t['outlet_color'],
    }
    face_alpha = 0.30
    arrow_scale = max(Lmm, Hmm, Lzmm) * 0.14

    def _draw_fluid(cfg, label_tag):
        from tm1.data_types.validator import cross_axes_for_dir
        d = cfg['dir']
        normal = d // 2
        cross_names = cross_axes_for_dir(d)
        cross = ['XYZ'.index(axis) for axis in cross_names]
        extents = [Lmm, Hmm, Lzmm]
        color = FLUID_COLORS[label_tag]
        for end, zh_end in (('in', '入口'), ('out', '出口')):
            at_high_face = (d % 2 == 1) if end == 'in' else (d % 2 == 0)
            face = extents[normal] if at_high_face else 0.
            outward = 1.0 if at_high_face else -1.0
            ctr = cfg[f'{end}_ctr'] * 1000
            width = cfg[f'{end}_w'] * 1000
            ctr2 = cfg.get(f'{end}_z_ctr')
            width2 = cfg.get(f'{end}_z_w')
            ctr2 = extents[cross[1]] / 2 if ctr2 is None else ctr2 * 1000
            width2 = extents[cross[1]] if width2 is None else width2 * 1000
            lo, hi = max(0., ctr - width / 2), min(extents[cross[0]], ctr + width / 2)
            lo2, hi2 = max(0., ctr2 - width2 / 2), min(extents[cross[1]], ctr2 + width2 / 2)
            verts = []
            for first, second in ((lo, lo2), (hi, lo2), (hi, hi2), (lo, hi2)):
                point = [0., 0., 0.]
                point[normal], point[cross[0]], point[cross[1]] = face, first, second
                verts.append(point)
            _face_patch(verts, color, face_alpha)

            arrow_start = [0., 0., 0.]
            arrow_start[normal], arrow_start[cross[0]], arrow_start[cross[1]] = (
                face + outward * (arrow_scale if end == 'in' else arrow_scale * 0.15),
                (lo + hi) / 2.0,
                (lo2 + hi2) / 2.0,
            )
            vec = [0., 0., 0.]
            vec[normal] = (-outward if end == 'in' else outward) * arrow_scale * 0.85
            drag_artists.append(ax.quiver(
                arrow_start[0], arrow_start[1], arrow_start[2],
                vec[0], vec[1], vec[2],
                color=color, arrow_length_ratio=0.35, linewidth=1.8,
            ))

            pos = [0., 0., 0.]
            pos[normal] = face + outward * (arrow_scale * 1.35)
            pos[cross[0]] = (lo + hi) / 2.0
            pos[cross[1]] = (lo2 + hi2) / 2.0
            a1, a2 = cross_names[0].lower(), cross_names[1].lower()
            span_line = f"{a1} {lo:g}–{hi:g} · {a2} {lo2:g}–{hi2:g}"
            drag_artists.append(ax.text(
                *pos, f"{label_tag} {zh_end}\n{span_line}",
                color=color, fontsize=8.5, fontweight='semibold',
                ha='center', va='center',
                bbox=dict(
                    boxstyle='round,pad=0.3',
                    facecolor=_t['popover'],
                    edgecolor=color,
                    linewidth=0.8,
                    alpha=0.92,
                ),
            ))

    try:
        fA = window._fluid_config('A')
        _draw_fluid(fA, 'A')
    except Exception as _fa_err:
        if hasattr(window, 'dialogs'):
            window.dialogs.notify(
                f"Layout: Fluid A skipped — {_fa_err}", kind="warn", duration_ms=4000
            )

    try:
        fB = window._fluid_config('B')
        _draw_fluid(fB, 'B')
    except Exception as _fb_err:
        if hasattr(window, 'dialogs'):
            window.dialogs.notify(
                f"Layout: Fluid B skipped — {_fb_err}", kind="warn", duration_ms=4000
            )

    triad_len = max(Lmm, Hmm, Lzmm) * 0.06
    drag_artists.append(ax.quiver(
        0, 0, 0, triad_len, 0, 0, color=_t['triad_x'],
        arrow_length_ratio=0.3, linewidth=1.8))
    drag_artists.append(ax.quiver(
        0, 0, 0, 0, triad_len, 0, color=_t['triad_y'],
        arrow_length_ratio=0.3, linewidth=1.8))
    drag_artists.append(ax.quiver(
        0, 0, 0, 0, 0, triad_len, color=_t['triad_z'],
        arrow_length_ratio=0.3, linewidth=1.8))

    from .symbols import MPL

    ax.set_xlabel(MPL["x_mm"], color=_t['ax_text'], fontsize=11,
                  fontweight='bold', labelpad=10)
    ax.set_ylabel(MPL["y_mm"], color=_t['ax_text'], fontsize=11,
                  fontweight='bold', labelpad=10)
    ax.set_zlabel(MPL["z_mm"], color=_t['ax_text'], fontsize=11,
                  fontweight='bold', labelpad=10)

    def _endpoint_ticks(L_mm):
        if L_mm >= 100:
            mid = round(L_mm / 100) * 50   # nearest 50 mm
            if 0 < mid < L_mm:
                return [0, mid, L_mm]
        return [0, L_mm]
    ax.set_xticks(_endpoint_ticks(Lmm))
    ax.set_yticks(_endpoint_ticks(Hmm))
    ax.set_zticks(_endpoint_ticks(Lzmm))
    ax.tick_params(colors=_t['ax_text'], labelsize=9)

    try:
        for pane_axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane_axis.pane.fill = False
            pane_axis.pane.set_edgecolor(_t['pane_edge'])
            pane_axis._axinfo['grid'].update({
                'color': _t['pane_grid'], 'linestyle': ':', 'linewidth': 0.7,
            })
    except Exception:
        pass

    ax.set_title('计算域', color=_t['ax_text'], fontsize=11, fontweight='bold', pad=10)

    canvas = ax.figure.canvas
    if not hasattr(canvas, '_orig_wheel_event'):
        canvas._orig_wheel_event = canvas.wheelEvent

    for cid in getattr(canvas, '_tpms_fast_drag_cids', []):
        try:
            canvas.mpl_disconnect(cid)
        except Exception:
            pass
    canvas._tpms_fast_drag_cids = []

    def _fast_drag_on(evt):
        if evt.inaxes is not ax:
            return
        changed = False
        for p in drag_artists:
            if p.get_visible():
                p.set_visible(False)
                changed = True
        if changed:
            canvas.draw_idle()

    def _fast_drag_off(evt):
        changed = False
        for p in drag_artists:
            if not p.get_visible():
                p.set_visible(True)
                changed = True
        if changed:
            canvas.draw_idle()

    canvas._tpms_fast_drag_cids.append(
        canvas.mpl_connect('button_press_event', _fast_drag_on))
    canvas._tpms_fast_drag_cids.append(
        canvas.mpl_connect('button_release_event', _fast_drag_off))

    def _apply_dist():
        d = getattr(ax, '_tpms_intended_dist', None)
        if d is None:
            return
        for _name in ('dist', '_dist'):
            if hasattr(ax, _name):
                try:
                    setattr(ax, _name, d)
                except Exception:
                    pass

    def _qt_wheel_zoom_3d(evt):
        delta = evt.angleDelta().y()
        if delta == 0:
            evt.ignore(); return
        factor = 0.88 if delta > 0 else 1.14
        cur_dist = float(getattr(ax, '_tpms_intended_dist',
                                 getattr(ax, '_dist',
                                         getattr(ax, 'dist', 10.0))))
        new_dist = max(3.0, min(30.0, cur_dist * factor))
        ax._tpms_intended_dist = new_dist
        _apply_dist()
        canvas.draw_idle()
        evt.accept()

    canvas.wheelEvent = _qt_wheel_zoom_3d

    def _reapply_after_release(evt):
        _apply_dist()
        canvas.draw_idle()
    canvas._tpms_fast_drag_cids.append(
        canvas.mpl_connect('button_release_event', _reapply_after_release))

    def _pin_dist_on_draw(_evt):
        _apply_dist()
    canvas._tpms_fast_drag_cids.append(
        canvas.mpl_connect('draw_event', _pin_dist_on_draw))

    max_dim = max(Lmm, Hmm, Lzmm)
    min_dim = min(Lmm, Hmm, Lzmm)
    if min_dim > 0 and max_dim / min_dim > 3.0:
        try:
            ax.set_box_aspect((
                1.0,
                (Hmm / max_dim) ** 0.5,
                (Lzmm / max_dim) ** 0.5))
        except Exception:
            pass
    else:
        try:
            ax.set_box_aspect((Lmm, Hmm, Lzmm))
        except Exception:
            pass

    ax.view_init(elev=22, azim=-52)
    try:
        ax.figure.subplots_adjust(left=0.0, right=1.0, top=0.94, bottom=0.0)
        ax.set_position([0.02, 0.04, 0.84, 0.84])
    except Exception:
        pass

    try:
        for _coll in ax.collections:
            _coll.set_clip_on(False)
        for _line in ax.lines:
            _line.set_clip_on(False)
        for _txt in ax.texts:
            _txt.set_clip_on(False)
        for _lbl in (ax.xaxis.label, ax.yaxis.label, ax.zaxis.label,
                     ax.title):
            try:
                _lbl.set_clip_on(False)
            except Exception:
                pass
    except Exception:
        pass
