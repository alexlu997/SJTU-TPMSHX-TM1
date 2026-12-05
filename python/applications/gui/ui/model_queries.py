"""Read model query fields in their catalog units and report invalid edits."""
from functools import cache
from math import isfinite

from PySide6.QtWidgets import QMessageBox

from tm1.applications.protocol.catalog import Catalog, validate_value
from tm1.applications.protocol.framing import ProtocolError
from .window_config import LINE_EDITS


_LABELS = {'L_cell_mm': '胞元尺寸', 't_wall_mm': '壁厚', 'k_s_W_mK': '固体导热系数',
           'u_mps': '入口速度', 'T_in_K': '入口绝对温度', 'P_in_Pa': '入口绝对压力'}


@cache
def _catalog():
    return Catalog()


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
    catalog = _catalog()
    schema = catalog.schemas[method]['$defs']['params']
    try:
        if pending_speed:
            # The mass-flow owner supplies u_mps after the geometry and grid refresh.
            required = [key for key in schema['required'] if key != 'u_mps']
            draft = catalog.validators[method, 'params'].evolve(schema=dict(schema, required=required))
            validate_value(draft, 'params', params)
        else:
            catalog.validate(method, 'params', params)
    except ProtocolError as error:
        field = error.data['details']['path'].removeprefix('params.')
        prop = schema['properties'].get(field, {})
        if 'exclusiveMinimum' in prop:
            message = (f'请调整{_LABELS[field]}（{field}），换算后的数值须大于 '
                       f'{prop["exclusiveMinimum"]} {prop["x-unit"]}。')
        else:
            message = f'请检查 {field} 的取值。'
        QMessageBox.critical(window, title, message)
        return False
    return True
