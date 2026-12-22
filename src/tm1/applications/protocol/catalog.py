from importlib import import_module
from math import isfinite

from .framing import ProtocolError

_OPERATIONS = {
    'case.preflight': ('tm1.applications.worker.query.preflight', ('config',)),
    'case.preview_grid': ('tm1.applications.worker.query.preview_grid', ('config',)),
    'case.resolve_inlet_flow': ('tm1.applications.worker.query.resolve_inlet_flow', ('config',)),
    'design.sensitivity_sweep': ('tm1.applications.design.sensitivity.sweep', ('topology', 'fixed', 'x_axis', 'y_axis', 'metric', 'steps')),
    'geometry.export_lattice_mesh': ('tm1.applications.worker.surface_mesh.export_lattice_mesh_handler', ('config', 'phase')),
    'job.cancel': ('tm1.applications.worker.control.cancel', ('job_id',)),
    'job.events': ('tm1.applications.worker.job_store.events', ('job_id', 'after_seq', 'until_seq', 'limit')),
    'job.pause': ('tm1.applications.worker.control.pause', ('job_id',)),
    'job.status': ('tm1.applications.worker.job_store.status', ('job_id',)),
    'job.submit': ('tm1.applications.worker.control.submit', ('route', 'idempotency_key', 'cpu_limit')),
    'model.suggest_grid': ('tm1.applications.worker.query.suggest_grid', ()),
    'model.tpms_geometry': ('tm1.applications.worker.query.geometry', ('topology', 'L_cell_mm', 't_wall_mm', 'k_s_W_mK', 'geometry_model')),
    'model.tpms_point': ('tm1.applications.worker.query.tpms_point', ('topology', 'L_cell_mm', 't_wall_mm', 'k_s_W_mK', 'u_mps', 'T_in_K', 'P_in_Pa', 'fluid', 'sco2_nu', 'co2_geometry', 'df_mode')),
    'optimization.load_design': ('tm1.applications.optimization.optimization_job.load_design', ('study_dir', 'design_index', 'current_config')),
    'protocol.hello': ('tm1.applications.worker.control.hello', ('client', 'protocols')),
    'result.export_field_block': ('tm1.applications.worker.field_exchange.export_field_block', ('job_id',)),
    'result.export_surface_mesh': ('tm1.applications.worker.surface_mesh.export_surface_mesh_handler', ('job_id', 'expected_result_id', 'phase', 'field')),
    'result.release_block': ('tm1.applications.worker.field_exchange.release_block', ('resource_id',)),
}

_STRICT_ALLOWED = {
    'case.preview_grid': {'config'},
    'geometry.export_lattice_mesh': {'config', 'phase', 'detail'},
    'result.export_field_block': {'job_id', 'expected_result_id'},
    'result.export_surface_mesh': {'job_id', 'expected_result_id', 'phase', 'field', 'detail'},
    'result.release_block': {'resource_id'},
}

_ROUTES = {
    'optimization.export_ntop': 'tm1.applications.optimization.export_ntop_csv.export_ntop',
    'optimization.fine_check': 'tm1.applications.optimization.optimization_job.fine_check',
    'optimization.repeat': 'tm1.applications.optimization.optimization_job.repeat',
    'optimization.resume': 'tm1.applications.optimization.optimization_job.resume',
    'optimization.study': 'tm1.applications.optimization.optimization_job.study',
    'quick_design.search': 'tm1.applications.design.workflow.search',
    'run.full': 'tm1.applications.recovery.full',
    'run.resume': 'tm1.applications.recovery.resume',
}

_PRIVATE = {
    'child.cancel': (),
    'child.event': (),
    'child.pause': (),
    'child.ready': (),
    'child.start': ('pause_requested', 'cancel_requested', 'host'),
    'child.terminal': (),
    'job.event': (),
    'sys.shutdown': (),
}

def _check_finite(value, path):
    if isinstance(value, float) and not isfinite(value):
        raise ProtocolError(-32602, 'protocol.invalid_arguments', f'{path}: nonfinite number', path=path)
    if isinstance(value, dict):
        for k, v in value.items():
            _check_finite(v, f'{path}.{k}')
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _check_finite(v, f'{path}.{i}')

class Catalog:
    def __init__(self):
        self.operations = sorted(_OPERATIONS)
        self.routes = sorted(_ROUTES)
        self.handlers = {k: v[0] for k, v in _OPERATIONS.items()} | _ROUTES
        self._required = {k: v[1] for k, v in _OPERATIONS.items()} | _PRIVATE
        self._loaded = {}

    def validate(self, name, part, value):
        if name not in self._required and name not in _ROUTES:
            raise ProtocolError(-32602, 'protocol.invalid_arguments', f'{part}: unknown operation {name}', path=part)
        if not isinstance(value, dict):
            raise ProtocolError(-32602, 'protocol.invalid_arguments', f'{part}: expected object', path=part)
        if part == 'params':
            for key in self._required.get(name, ()):
                if key not in value:
                    raise ProtocolError(-32602, 'protocol.invalid_arguments', f'{part}.{key}: required', path=f'{part}.{key}')
            if (allowed := _STRICT_ALLOWED.get(name)) is not None:
                for key in sorted(set(value) - allowed):
                    raise ProtocolError(-32602, 'protocol.invalid_arguments', f'{part}.{key}: unknown parameter', path=f'{part}.{key}')
        _check_finite(value, part)

    def handler(self, name):
        if name not in self._loaded:
            module, function = self.handlers[name].rsplit('.', 1)
            self._loaded[name] = getattr(import_module(module), function)
        return self._loaded[name]
