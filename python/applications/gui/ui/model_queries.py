"""Read model query fields in their catalog units and report invalid edits."""
from math import isfinite

from PySide6.QtWidgets import QMessageBox

from .window_config import LINE_EDITS

_LABELS = {'L_cell_mm': '胞元尺寸', 't_wall_mm': '壁厚', 'k_s_W_mK': '固体导热系数',
           'u_mps': '入口速度', 'T_in_K': '入口绝对温度', 'P_in_Pa': '入口绝对压力'}
_POSITIVE_UNITS = {
    'model.tpms_geometry': {'L_cell_mm': 'mm', 't_wall_mm': 'mm', 'k_s_W_mK': 'W/(m·K)'},
    'model.tpms_point': {'L_cell_mm': 'mm', 'k_s_W_mK': 'W/(m·K)', 'u_mps': 'm/s', 'T_in_K': 'K', 'P_in_Pa': 'Pa'},
}


def model_fields(window, side=None, *, mass_flow=False):
    fields = ['le_Lcell', 'le_t', 'le_ks']
    if side is not None:
        fields.extend(('le_Tin' + side, 'le_Pin' + side))
        if not mass_flow:
            fields.append('le_u' + side)
    params = {'topology': window.combo_tpms.currentText()}
    for name in fields:
        spec = LINE_EDITS[name]
        key = spec.path.rsplit('.', 1)[1]
        widget = getattr(window, name)
        try:
            value = window._temp_to_K(widget) if spec.family == 'temp' else float(widget.text())
            if not isfinite(value):
                raise ValueError
        except ValueError:
            raise ValueError(f'请为{_LABELS[key]}（{key}）输入有限数值。') from None
        params[key] = value
    return params


def valid_model_form(window, method, params, title, *, pending_speed=False):
    limits = _POSITIVE_UNITS.get(method, {})
    for field, unit in limits.items():
        if pending_speed and field == 'u_mps' and field not in params:
            continue
        value = params.get(field)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value) or value <= 0:
            message = f'请调整{_LABELS[field]}（{field}），换算后的数值须大于 0 {unit}。'
            QMessageBox.critical(window, title, message)
            return False
    return True
