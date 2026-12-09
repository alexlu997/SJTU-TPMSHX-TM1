"""Tests of import boundaries and the layer policy."""
import ast
from graphlib import CycleError
from pathlib import Path
import subprocess
import sys

import pytest

from tm1.development.runs.tools import audit_import_graph as audit
from tm1.development.runs.tools.audit_import_graph import LAYERS, import_targets, target_unit, unit_of

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'python'
RULES = {
    'models': ('solvers', 'preprocess', 'postprocess', 'applications'),
    'df_surrogate': ('solvers', 'preprocess', 'postprocess', 'applications'),
    'preprocess': ('solvers', 'applications'),
    'backend': ('preprocess', 'postprocess', 'applications'),
    'postprocess': ('solvers', 'preprocess', 'applications'),
    'io': ('solvers', 'preprocess', 'applications'),
}


def forbidden_imports(source, forbidden, package='tm1'):
    violations = []
    for node in ast.walk(ast.parse(source)):
        for module in import_targets(node, package):
            if not module.startswith('tm1.'):
                continue
            owner = target_unit(module, LAYERS)
            application = module.startswith('tm1.applications') and owner != 'io'
            if owner in forbidden or ('applications' in forbidden and application):
                violations.append((node.lineno, module))
    return violations


def test_implementation_import_boundaries():
    failures, checked = [], set()
    for path in ROOT.rglob('*.py'):
        relative = path.relative_to(ROOT)
        owner = unit_of(path)
        if relative.parts[0] == 'cpp_interface':
            owner = 'backend'
        if owner in RULES:
            checked.add(owner)
            package = '.'.join(('tm1', *relative.parts[:-1]))
            for line, module in forbidden_imports(path.read_text(encoding='utf-8'), RULES[owner], package):
                failures.append(f'{relative}:{line}: {module}')
    assert checked == RULES.keys()
    assert not failures, '\n'.join(failures)


@pytest.mark.parametrize('module', [
    'solvers.api', 'solvers.full_2d', 'solvers.full_3d',
    'preprocess.two_d.preparation',
])
def test_checker_detects_imports_across_stage_boundaries(module):
    name = 'tm1.' + module
    source = f'def evaluate():\n    import {name}\n'
    assert (2, name) in forbidden_imports(source, RULES['postprocess'])


def test_checker_resolves_relative_imports_and_allows_shared_models():
    assert (1, 'tm1.solvers') in forbidden_imports(
        'from .. import solvers', ('solvers',), 'tm1.postprocess')
    assert not forbidden_imports('from tm1.physical_models.catalog import resolve_model', ('solvers',))


def test_mcp_server_and_agent_tests_have_separate_import_owners():
    adapter = ROOT / 'applications/mcp_server.py'
    integration = REPO / 'tests/agent_mcp/test_stdio.py'
    assert unit_of(adapter) == 'mcp_server' and LAYERS['mcp_server'] == 5
    assert unit_of(integration) == 'tests' and integration in audit.source_paths()
    for unit, module in [('protocol', 'mcp.server'), ('worker', 'openai'), ('mcp_server', 'matplotlib')]:
        assert audit._worker_boundary(adapter, unit, [module])


@pytest.mark.parametrize('source, forbidden', [
    ('run_control.run_warnings', 'cpp_interface'),
    ('cpp_interface.native_preparation', 'preprocess.api'),
    ('cpp_interface.native_preparation', 'preprocess.two_d.preparation'),
    ('cpp_interface.native_preparation', 'preprocess.three_d.preparation'),
    ('cpp_interface._native_preparation_3d', 'preprocess.three_d.preparation'),
    ('preprocess.two_d.preparation', 'preprocess.api'),
    ('preprocess.three_d.preparation', 'preprocess.api'),
    ('cpp_interface.full_2d_stage', 'solvers.execution_record'),
    ('cpp_interface.full_3d_stage', 'solvers.execution_record'),
    ('solvers.full_2d', 'solvers.execution_record'),
    ('solvers.full_3d', 'solvers.execution_record'),
])
def test_module_import_boundaries(source, forbidden):
    path = ROOT.joinpath(*source.split('.')).with_suffix('.py')
    package = 'tm1.' + source.rsplit('.', 1)[0]
    forbidden = 'tm1.' + forbidden
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        for module in import_targets(node, package):
            assert module != forbidden and not module.startswith(forbidden + '.'), f'{path}:{node.lineno}'


@pytest.mark.parametrize('owner', audit.CYCLE_OWNERS)
def test_implementation_imports_have_no_cycles(owner):
    modules = audit.owner_modules(owner)
    assert modules, owner
    audit.check_cycles(modules)


def test_configuration_and_native_properties_have_no_import_cycle():
    names = ('data_types.compute_config', 'file_io.config_io', 'file_io.text_file',
             'cpp_interface._native_df', 'cpp_interface._native_properties')
    audit.check_cycles({'tm1.' + name: ROOT.joinpath(*name.split('.')).with_suffix('.py')
                  for name in names})


def test_checker_detects_cycle_across_solver_directories(tmp_path):
    api, stage, host = ('tm1.solvers.api', 'tm1.cpp_interface.full_2d_stage',
                        'tm1.solvers.full_2d')
    imports = {(api, stage), (stage, host), (host, api)}
    modules = {name: tmp_path / f'{name.rsplit(".", 1)[1]}.py' for name in (api, stage, host)}
    for source, target in imports:
        modules[source].write_text(f'import {target}', encoding='utf-8')
    with pytest.raises(CycleError, match='cycle') as error:
        audit.check_cycles(modules)
    path = error.value.args[1]
    # The reported path follows the import direction.
    assert len(path) == 4 and set(zip(path, path[1:])) == imports


# Each probe runs in a new interpreter so that this module's imports cannot fill sys.modules.
@pytest.mark.parametrize('probe', [
    "import tm1.physical_models.df_surrogate.predict\n"
    "bad = {'tm1.physical_models.tpms_calc', 'tm1.physical_models.tpms_props'} & set(sys.modules)\n"
    "assert not bad, f'df_surrogate pulled kernel modules: {bad}'",
    "import tm1.physical_models.df_surrogate.predict, tm1.physical_models.df_surrogate.experimental_correction,"
    " tm1.physical_models.df_surrogate.full_core_3cell_fixed_v2, tm1.preprocess.api, tm1.solvers.api\n"
    "offline = ('tm1.preprocess.offline', 'tm1.development', 'CoolProp')\n"
    "assert not any(name.startswith(offline) for name in sys.modules)",
    "import tm1.physical_models.tpms_props\n"
    "bad = [m for m in sys.modules if m.startswith('tm1.physical_models.df_surrogate')"
    " or m.startswith('tm1.solvers') or m == 'tm1.physical_models.tpms_calc']\n"
    "if bad: raise SystemExit(f'tpms_props imported upper modules: {bad}')",
    "import tm1.preprocess.api, tm1.solvers.api\n"
    "import tm1.preprocess.two_d.preparation, tm1.preprocess.three_d.preparation\n"
    "bad = [m for m in sys.modules if m.startswith('tm1.applications.gui.controllers')]\n"
    "assert not bad, f'preparation pulled controllers: {bad}'",
    "import tm1.preprocess.preflight, tm1.applications.design.sensitivity\n"
    "assert 'PySide6' not in sys.modules",
    "from tm1.data_types.compute_config import ComputeConfig, ZoneInputConfig\n"
    "from tm1.data_types.validator import validate_geometry\n"
    "spec = dict(n_ctrl_x=1, n_ctrl_y=1, spline_order=1, symmetric_y=False,\n"
    "            x_decision=[7., .5], L_bounds=[4., 8.], t_bounds=[.3, .6])\n"
    "ComputeConfig(zones=ZoneInputConfig(enabled=True, axis='continuous', config=spec)).validate_static_inputs()\n"
    "validate_geometry(.1, .1, None, 7., .5)\n"
    "if 'tm1.physical_models' in sys.modules: raise SystemExit('Geometry validation imported physical models')",
], ids=['df-surrogate-below-kernel', 'runtime-without-offline', 'tpms-props-leaf',
        'preparation-without-controllers', 'preflight-and-sensitivity-without-qt', 'geometry-validation'])
def test_lower_modules_import_without_upper_modules(probe):
    result = subprocess.run([sys.executable, '-c', 'import sys\n' + probe], cwd=REPO,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr


def test_package_has_no_unsanctioned_layer_violations(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['audit_import_graph', '--fail-on-violations'])
    assert audit.main() == 0, capsys.readouterr().out[-2000:]


def test_layer_discovery_ignores_cache_and_data_only_directories(tmp_path, monkeypatch):
    for name in ('active/__init__.py', 'namespace/nested/module.py', 'flat.py',
                 'retired/__pycache__/old.pyc', 'resources/coefficients.csv'):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(audit, 'PKG', tmp_path)
    assert audit.discover_units() == {'active', 'namespace', 'flat'}


@pytest.mark.parametrize('filename,source,edge,exit_code', [
    ('data_types/probe.py', 'import tm1.applications.gui.ui as widgets', 'domain -> ui', 1),
    ('data_types/probe.py', 'from tm1.applications.gui.ui import theme as appearance', 'domain -> ui', 1),
    ('data_types/probe.py', 'from tm1 import ui as widgets', 'domain -> ui', 1),
    ('data_types/probe.py', 'from ..applications.gui import ui as widgets', 'domain -> ui', 1),
    ('data_types/probe.py', 'def load():\n    from ..applications.gui import ui', 'domain -> ui', 1),
    ('data_types/probe.py', 'from tm1.applications.gui.ui import *', 'domain -> ui', 1),
    ('data_types/probe.py', 'from ui.theme import get_theme', 'domain -> ui', 1),
    ('data_types/probe.py', 'from tm1 import tests as support', 'domain -> tests', 1),
    ('data_types/probe.py', 'import io\nfrom io import StringIO', None, 0),
    ('data_types/probe.py', 'from scipy import io', None, 0),
    ('physical_models/probe.py', 'from tm1.data_types import case_data', 'models -> domain', 0),
    ('physical_models/probe.py', 'from tm1 import df_surrogate', 'models -> df_surrogate', 0),
    ('solvers/full_3d.py',
     'from tm1.physical_models.df_surrogate import CFD_CAMPAIGN, CFD_SCOPE',
     'solvers (L1) -> df_surrogate (L2) (1x): UPWARD import', 1),
    ('solvers/full_3d.py',
     'from tm1.physical_models.df_surrogate import CFD_CAMPAIGN, CFD_SCOPE, predict',
     'solvers (L1) -> df_surrogate (L2) (1x): UPWARD import', 1),
    ('solvers/api.py', 'from tm1.physical_models.df_surrogate.predict import predict_K_cF',
     'solvers (L1) -> df_surrogate (L2) (1x): UPWARD import', 1),
    ('solvers/api.py', 'from tm1.physical_models.df_surrogate import CFD_CAMPAIGN, CFD_SCOPE',
     'solvers (L1) -> df_surrogate (L2) (1x): UPWARD import', 1),
    ('solvers/full_3d.py',
     'from tm1.physical_models.df_surrogate import CFD_CAMPAIGN, CFD_SCOPE\n'
     'from tm1.physical_models.df_surrogate import predict',
     'solvers (L1) -> df_surrogate (L2) (2x): UPWARD import', 1),
    ('cpp_interface/full_3d_stage.py',
     'from tm1.physical_models.df_surrogate import CFD_CAMPAIGN, CFD_SCOPE',
     'full 3D solve boundary -> tm1.physical_models.df_surrogate', 1),
    ('physical_models/deep/probe.py', 'from ...applications.gui import ui', 'models -> ui', 1),
    ('physical_models/__init__.py', 'from ..applications.gui import ui', 'models -> ui', 1),
    ('data_types/probe.py', 'from tm1 import io', 'domain -> io', 1),
    ('preprocess/probe.py', 'from tm1.compute import compute', 'preprocess -> compute', 1),
    ('compute.py', 'from tm1.preprocess.api import prepare_case', 'compute -> preprocess', 0),
    ('postprocess/api.py', 'def evaluate():\n    from ..cpp_interface import _native_result_stage as old',
     'independent result boundary -> tm1.cpp_interface._native_result_stage', 1),
    ('postprocess/evaluation.py', 'from ..cpp_interface._native_result_stage import evaluate_applicability',
     'independent result boundary -> tm1.cpp_interface._native_result_stage', 1),
    ('postprocess/evaluation.py', 'from ..cpp_interface.result_evaluation import _Evidence as raw',
     'independent result boundary -> tm1.cpp_interface.result_evaluation._Evidence', 1),
    ('postprocess/evaluation.py', 'from ..cpp_interface import result_evaluation as wire\nwire._Evidence()',
     'independent result boundary -> tm1.cpp_interface.result_evaluation._Evidence', 1),
    ('postprocess/evaluation.py', 'from ..cpp_interface import result_evaluation\n'
     'def source_ids(reports):\n    return [result_evaluation.source_result_id for result_evaluation in reports]',
     None, 0),
    ('postprocess/evaluation.py', 'from ..cpp_interface import result_evaluation as wire\n'
     'def reports():\n    return [wire.source_result_id for wire in wire._Evidence()]',
     'independent result boundary -> tm1.cpp_interface.result_evaluation._Evidence', 1),
    ('postprocess/evaluation.py', 'from ..cpp_interface import result_evaluation as wire\n'
     'def ids(reports):\n    wire = reports[0]\n    return (lambda wire: wire.source_result_id)(wire)',
     None, 0),
    ('cpp_interface/result_evaluation.py',
     'def assemble_record(provider=None):\n    from ..data_types import performance_result\n'
     '    records = performance_result if provider is None else provider\n'
     '    return records.PerformanceResult("new", "saved")',
     'result_evaluation.py:2: independent result boundary -> tm1.data_types.performance_result', 1),
    ('cpp_interface/result_evaluation.py',
     'from tm1 import data_types as dto\ndto.performance_result.PerformanceResult()',
     'independent result boundary -> tm1.data_types.performance_result', 1),
    ('cpp_interface/result_evaluation.py',
     'from itertools import starmap\nfrom ..data_types.performance_result import MetricValue\n'
     'def records(rows):\n    return tuple(starmap(MetricValue, rows))',
     'result_evaluation.py:2: independent result boundary -> tm1.data_types.performance_result.MetricValue', 1),
    ('cpp_interface/result_evaluation.py',
     'from ..data_types.performance_result import PerformanceResult as BuildReport\n'
     'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from ._native_result_stage import Output as BuildReport\n'
     'BuildReport("new", "saved")',
     'result_evaluation.py:1: independent result boundary -> tm1.data_types.performance_result.PerformanceResult', 1),
    ('cpp_interface/_native_result_stage.py', 'import tm1.data_types.metric_spec as specs',
     'independent result boundary -> tm1.data_types.metric_spec', 1),
    ('cpp_interface/result_evaluation.py', 'from ..data_types.performance_result import *',
     'independent result boundary -> tm1.data_types.performance_result', 1),
    ('cpp_interface/_native_result_stage.py', 'from ..data_types.metric_spec import full_metric_version',
     'independent result boundary -> tm1.data_types.metric_spec.full_metric_version', 1),
    ('cpp_interface/result_evaluation.py', 'from ..data_types import MetricValue as Row',
     'independent result boundary -> tm1.data_types.MetricValue', 1),
    ('cpp_interface/_native_result_stage.py',
     'from ..data_types.metric_spec import MetricSpec\n'
     'def check(item: MetricSpec):\n    return isinstance(item, MetricSpec)',
     '_native_result_stage.py:1: independent result boundary -> tm1.data_types.metric_spec.MetricSpec', 1),
    ('cpp_interface/_native_result_stage.py',
     'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from ..data_types.metric_spec import MetricSpec\n'
     'def pack(spec: "MetricSpec"):\n    return spec.name',
     'native_values -> domain', 0),
    ('cpp_interface/result_evaluation.py',
     'import typing as t\nif t.TYPE_CHECKING:\n    from ..data_types import performance_result as output_types\n'
     'else:\n    from ._native_result_stage import Output\nOutput()',
     'native_values -> domain', 0),
    ('cpp_interface/result_evaluation.py',
     'from typing import TYPE_CHECKING as checking\n'
     'def pack(checking):\n    if checking:\n        from ..data_types import metric_spec as local',
     'result_evaluation.py:4: independent result boundary -> tm1.data_types.metric_spec', 1),
    ('cpp_interface/_native_result_stage.py', 'from ..data_types import portable_data',
     'native_values -> domain', 0),
    ('cpp_interface/result_evaluation.py', 'from ..physical_models import fluid_props',
     'independent result boundary -> tm1.physical_models', 1),
    ('postprocess/evaluation.py', 'from ..cpp_interface.result_evaluation import query_result as run\nrun()', None, 0),
    ('postprocess/evaluation.py', 'import tm1.cpp_interface.result_evaluation as wire\nwire.query_result()', None, 0),
    ('postprocess/result_math.py', 'from ..cpp_interface import _native_result_checks', None, 0),
    ('cpp_interface/quick_design.py', 'from ..physical_models import design_fluids',
     'Quick solve boundary -> tm1.physical_models', 1),
    ('cpp_interface/quick_design.py', 'def replay():\n    from ..solvers import quick_design',
     'Quick solve boundary -> tm1.solvers', 1),
    ('cpp_interface/quick_design.py', 'from ..data_types.field_result import FieldResult as Result\nResult()',
     'Quick solve boundary -> tm1.data_types.field_result.FieldResult', 1),
    ('cpp_interface/quick_design.py', 'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n'
     '    from ..data_types.field_result import FieldResult', 'native_values -> domain', 0),
    ('solvers/quick_design.py', 'from ..cpp_interface import quick_design as wire\nwire._saved_v2()',
     'Quick solve boundary -> tm1.cpp_interface.quick_design._saved_v2', 1),
    ('solvers/quick_design.py', 'from ..cpp_interface.quick_design import QuickSolver', None, 0),
    ('cpp_interface/quick_design.py', 'from .full_2d_stage import run_case as full_solve',
     'Quick solve boundary -> tm1.cpp_interface.full_2d_stage', 1),
    ('cpp_interface/quick_design.py', 'from .. import cpp_interface as native\nnative.full_3d_stage.run_case()',
     'Quick solve boundary -> tm1.cpp_interface.full_3d_stage', 1),
    ('solvers/quick_design.py', 'from ..cpp_interface.quick_design import *\ncopy_ranges = closure_records',
     'Quick solve boundary -> tm1.cpp_interface.quick_design.*', 1),
    ('cpp_interface/quick_design.py', 'from .solver_library.stage_capture import stage_closures\n'
     'from .extensions import load', 'VIOLATIONS (0)', 0),
    ('cpp_interface/quick_preparation.py', 'from ..physical_models import co2_props as eos',
     'Quick preparation boundary -> tm1.physical_models', 1),
    ('cpp_interface/native_preparation.py', 'def cache():\n    from ..physical_models import sigmoid_field',
     'full preparation boundary -> tm1.physical_models', 1),
    ('cpp_interface/_native_lut.py', 'from ..physical_models import sigmoid_field',
     'full preparation boundary -> tm1.physical_models', 1),
    ('cpp_interface/inlet_properties.py', 'from ..preprocess import preparation',
     'full preparation boundary -> tm1.preprocess', 1),
    ('cpp_interface/inlet_properties.py', 'from ..physical_models import tpms_calc',
     'full preparation boundary -> tm1.physical_models', 1),
    ('cpp_interface/native_preparation.py', 'from . import result_evaluation',
     'full preparation boundary -> tm1.cpp_interface.result_evaluation', 1),
    ('cpp_interface/preparation_host.py', 'from .. import cpp_interface as wire\nquery = wire.result_evaluation.query_result',
     'full preparation boundary -> tm1.cpp_interface.result_evaluation', 1),
    ('cpp_interface/preparation_host.py', 'from . import *',
     'full preparation boundary -> tm1.cpp_interface.*', 1),
    ('cpp_interface/inlet_properties.py', 'from .preparation_host import *',
     'full preparation boundary -> tm1.cpp_interface.preparation_host.*', 1),
    ('cpp_interface/inlet_properties.py', 'from .preparation_host import FLUIDS\n'
     'from ..run_control import run_warnings', 'VIOLATIONS (0)', 0),
    ('cpp_interface/inlet_properties.py', 'from typing import TYPE_CHECKING\n'
     'if TYPE_CHECKING:\n    from ..data_types.case_data import CaseData', 'VIOLATIONS (0)', 0),
    ('cpp_interface/native_preparation.py', 'from ..data_types import case_data as dto',
     'full preparation boundary -> tm1.data_types.case_data', 1),
    ('cpp_interface/preparation_host.py', 'from ..data_types.model_refs import ModelRef', 'VIOLATIONS (0)', 0),
    ('preprocess/two_d/preparation.py', 'from ...cpp_interface import native_preparation as native\nf = native._copy_case',
     'full preparation boundary -> tm1.cpp_interface.native_preparation._copy_case', 1),
    ('preprocess/two_d/preparation.py', 'from ...cpp_interface.native_preparation import *',
     'full preparation boundary -> tm1.cpp_interface.native_preparation.*', 1),
    ('preprocess/two_d/preparation.py', 'from ...cpp_interface.native_preparation import run_preparation',
     'VIOLATIONS (0)', 0),
    ('preprocess/three_d/preparation.py', 'from tm1.cpp_interface import _native_preparation_3d as three',
     'full 3D preparation boundary -> tm1.cpp_interface._native_preparation_3d', 1),
    ('preprocess/three_d/preparation.py', 'def pack():\n    from ...cpp_interface.preparation_host import FLUIDS',
     'full 3D preparation boundary -> tm1.cpp_interface.preparation_host', 1),
    ('preprocess/three_d/preparation.py', 'from ...cpp_interface._native_values import grid_count',
     'full 3D preparation boundary -> tm1.cpp_interface._native_values', 1),
    ('preprocess/three_d/preparation.py', 'from ...cpp_interface import preparation_host as host\nhost._geometry_values(None)',
     'full 3D preparation boundary -> tm1.cpp_interface.preparation_host', 1),
    ('preprocess/three_d/preparation.py', 'from ... import cpp_interface as wire\nwire.preparation_host._geometry_values(None)',
     'full 3D preparation boundary -> tm1.cpp_interface.preparation_host._geometry_values', 1),
    ('preprocess/three_d/preparation.py', 'from ...cpp_interface import native_preparation as wire\nwire._copy_case(None)',
     'full 3D preparation boundary -> tm1.cpp_interface.native_preparation._copy_case', 1),
    ('preprocess/three_d/preparation.py', 'from ...cpp_interface.native_preparation import pack_input',
     'full 3D preparation boundary -> tm1.cpp_interface.native_preparation.pack_input', 1),
    ('preprocess/three_d/preparation.py', 'from ...cpp_interface.native_preparation import *',
     'full 3D preparation boundary -> tm1.cpp_interface.native_preparation.*', 1),
    ('preprocess/three_d/preparation.py',
     'from ...cpp_interface import native_preparation\n'
     'native_preparation.pack_volume_input()\nnative_preparation.run_volume_preparation()',
     'VIOLATIONS (0)', 0),
    ('preprocess/three_d/preparation.py',
     'from ...cpp_interface.native_preparation import pack_volume_input, run_volume_preparation',
     'VIOLATIONS (0)', 0),
    ('cpp_interface/_native_preparation_3d.py', 'from ..physical_models import tpms_props',
     'full preparation boundary -> tm1.physical_models', 1),
    ('cpp_interface/_native_preparation_3d.py', 'def build():\n    from ..data_types.case_data import CaseData',
     'full preparation boundary -> tm1.data_types.case_data.CaseData', 1),
    ('cpp_interface/_native_preparation_3d.py', 'from ..preprocess.three_d import preparation',
     'full preparation boundary -> tm1.preprocess', 1),
    ('cpp_interface/_native_preparation_3d.py',
     'from . import preparation_host as host\n'
     'from ._native_values import real_scalar\n'
     'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from ..data_types.case_data import CaseData',
     'VIOLATIONS (0)', 0),
    ('preprocess/api.py', 'from .. import cpp_interface as wire\nprepare = wire.native_preparation.run_preparation',
     'full preparation boundary -> tm1.cpp_interface.native_preparation', 1),
    ('preprocess/api.py', 'from ..cpp_interface import *',
     'full preparation boundary -> tm1.cpp_interface.*', 1),
    ('preprocess/api.py', 'from .two_d.preparation import prepare_case', 'VIOLATIONS (0)', 0),
    ('cpp_interface/quick_preparation.py', 'from ..physical_models.range_policy import assess_range',
     'Quick preparation boundary -> tm1.physical_models.range_policy', 1),
    ('cpp_interface/quick_preparation.py', 'from ..run_control import run_warnings', 'VIOLATIONS (0)', 0),
    ('cpp_interface/quick_preparation.py', 'def local():\n    from ..preprocess.quick_design import prepare_values',
     'Quick preparation boundary -> tm1.preprocess.quick_design', 1),
    ('cpp_interface/quick_preparation.py', 'from .full_2d_stage import run_case',
     'Quick preparation boundary -> tm1.cpp_interface.full_2d_stage', 1),
    ('cpp_interface/quick_preparation.py', 'from .preparation_host import observe_range',
     'Quick preparation boundary -> tm1.cpp_interface.preparation_host', 1),
    ('cpp_interface/quick_preparation.py', 'from ..data_types import case_data as inputs',
     'Quick preparation boundary -> tm1.data_types.case_data', 1),
    ('cpp_interface/quick_preparation.py', 'def refs():\n    from ..data_types.model_refs import ModelRef',
     'Quick preparation boundary -> tm1.data_types.model_refs.ModelRef', 1),
    ('cpp_interface/quick_preparation.py', 'from typing import TYPE_CHECKING\n'
     'if TYPE_CHECKING:\n    from ..data_types.case_data import CaseData', 'VIOLATIONS (0)', 0),
    ('preprocess/quick_design.py', 'from ..cpp_interface.quick_preparation import _Bindings',
     'Quick preparation boundary -> tm1.cpp_interface.quick_preparation._Bindings', 1),
    ('preprocess/quick_design.py', 'from ..cpp_interface.quick_preparation import run_preparation',
     'VIOLATIONS (0)', 0),
    ('applications/design/sizing.py', 'from ...cpp_interface._native_result_checks import final_condition', None, 0),
    ('applications/design/sizing.py', 'from ...cpp_interface import _native_result_checks as checks\nchecks.energy_ratio(1, 1)',
     'Quick final condition boundary -> tm1.cpp_interface._native_result_checks.energy_ratio', 1),
    ('solvers/physical_ledger.py', 'from ..cpp_interface.full_2d_stage import ports_complete', None, 0),
    ('solvers/physical_ledger.py', 'from ..cpp_interface.full_2d_stage import run_stage',
     'solver port ledger boundary -> tm1.cpp_interface.full_2d_stage.run_stage', 1),
    ('solvers/physical_ledger.py', 'from ..cpp_interface import _native_result_checks',
     'solver port ledger boundary -> tm1.cpp_interface._native_result_checks', 1),
    ('applications/design/sizing.py', 'from ...cpp_interface import quick_preparation as wire',
     'Quick preparation boundary -> tm1.cpp_interface.quick_preparation', 1),
    ('cpp_interface/full_3d_stage.py', 'from ..physical_models import nu_correlations',
     'full 3D solve boundary -> tm1.physical_models', 1),
    ('cpp_interface/full_3d_stage.py', 'def local():\n    from ..solvers import full_3d',
     'full 3D solve boundary -> tm1.solvers', 1),
    ('cpp_interface/full_3d_stage.py', 'from ..data_types.field_result import FieldResult as Result\nResult()',
     'full 3D solve boundary -> tm1.data_types.field_result.FieldResult', 1),
    ('cpp_interface/full_3d_stage.py', 'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n'
     '    from ..data_types.field_result import FieldResult', 'native_values -> domain', 0),
    ('cpp_interface/full_3d_stage.py', 'from .full_2d_stage import run_case',
     'full 3D solve boundary -> tm1.cpp_interface.full_2d_stage', 1),
    ('cpp_interface/full_3d_stage.py', 'from . import result_evaluation',
     'full 3D solve boundary -> tm1.cpp_interface.result_evaluation', 1),
    ('cpp_interface/full_3d_stage.py', 'from . import *',
     'full 3D solve boundary -> tm1.cpp_interface.*', 1),
    ('cpp_interface/full_3d_stage.py', 'from ..cpp_interface import *',
     'full 3D solve boundary -> tm1.cpp_interface.*', 1),
    ('cpp_interface/full_3d_stage.py', 'from ..postprocess import result_display',
     'full 3D solve boundary -> tm1.postprocess', 1),
    ('cpp_interface/full_3d_stage.py', 'from .solver_library import saved_volume, stage_capture',
     'VIOLATIONS (0)', 0),
    ('solvers/full_3d.py', 'from ..cpp_interface import full_3d_stage as wire\nwire.copy_result()',
     'full 3D solve boundary -> tm1.cpp_interface.full_3d_stage.copy_result', 1),
    ('solvers/full_3d.py', 'from ..cpp_interface.full_3d_stage import *\nkeep = _copy',
     'full 3D solve boundary -> tm1.cpp_interface.full_3d_stage.*', 1),
    ('solvers/full_3d.py', 'from ..cpp_interface import preparation_host',
     'full 3D solve boundary -> tm1.cpp_interface.preparation_host', 1),
    ('solvers/full_3d.py', 'from ..cpp_interface import *',
     'full 3D solve boundary -> tm1.cpp_interface.*', 1),
    ('solvers/full_3d.py', 'from ..cpp_interface.full_3d_stage import StageDriver, run_stage', None, 0),
    ('solvers/api.py', 'from ..cpp_interface.full_3d_stage import run_stage',
     'solver API boundary -> tm1.cpp_interface.full_3d_stage', 1),
    ('solvers/api.py', 'from ..cpp_interface import full_3d_stage',
     'solver API boundary -> tm1.cpp_interface.full_3d_stage', 1),
    ('solvers/api.py', 'from .. import cpp_interface\ncpp_interface.full_3d_stage.run_stage()',
     'solver API boundary -> tm1.cpp_interface.full_3d_stage', 1),
    ('solvers/api.py', 'import tm1.cpp_interface as ci\nci.full_3d_stage.run_stage()',
     'solver API boundary -> tm1.cpp_interface.full_3d_stage', 1),
    ('solvers/api.py', 'from ..cpp_interface import *',
     'solver API boundary -> tm1.cpp_interface.*', 1),
    ('solvers/api.py', 'from ..cpp_interface.full_2d_stage import run_stage',
     'solver API boundary -> tm1.cpp_interface.full_2d_stage', 1),
    ('solvers/api.py', 'from ..cpp_interface.quick_design import QuickSolver',
     'solver API boundary -> tm1.cpp_interface.quick_design', 1),
    ('solvers/api.py', 'from .full_2d import run_case as run_2d\n'
     'from .full_3d import run_case as run_3d\n'
     'from .quick_design import run_case as run_quick', 'VIOLATIONS (0)', 0),
    ('cpp_interface/full_2d_stage.py', 'def assemble():\n    from ..solvers.physical_ledger import ports_complete',
     'full 2D solve boundary -> tm1.solvers', 1),
    ('cpp_interface/full_2d_stage.py', 'from ..physical_models.envelope import ChokedFlowError',
     'full 2D solve boundary -> tm1.physical_models', 1),
    ('cpp_interface/full_2d_stage.py', 'from ..physical_models.zone_config import Zone',
     'full 2D solve boundary -> tm1.physical_models', 1),
    ('cpp_interface/full_2d_stage.py', 'from ..data_types.field_result import FieldResult',
     'full 2D solve boundary -> tm1.data_types.field_result.FieldResult', 1),
    ('cpp_interface/full_2d_stage.py', 'from ..data_types.case_data import CaseData',
     'full 2D solve boundary -> tm1.data_types.case_data.CaseData', 1),
    ('cpp_interface/full_2d_stage.py', 'import tm1.data_types as dt\ndt.FieldResult()',
     'full 2D solve boundary -> tm1.data_types.FieldResult', 1),
    ('cpp_interface/full_2d_stage.py', 'from .full_3d_stage import run_stage',
     'full 2D solve boundary -> tm1.cpp_interface.full_3d_stage', 1),
    ('cpp_interface/full_2d_stage.py', 'from . import *',
     'full 2D solve boundary -> tm1.cpp_interface.*', 1),
    ('cpp_interface/full_2d_stage.py', 'from ..run_control.cancellation import CancelledError\n'
     'from ..run_control.module_ports import RunControl\n'
     'from ..data_types.portable_data import mutable_data\n'
     'from .solver_library import stage_capture\n'
     'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n'
     '    from ..data_types.field_result import FieldResult', 'native_values -> domain', 0),
    ('solvers/full_2d.py', 'from ..cpp_interface import full_2d_stage as wire\nwire._state()',
     'full 2D solve boundary -> tm1.cpp_interface.full_2d_stage._state', 1),
    ('solvers/full_2d.py', 'from ..cpp_interface import full_2d_stage as wire\nwire.copy_result()',
     'full 2D solve boundary -> tm1.cpp_interface.full_2d_stage.copy_result', 1),
    ('solvers/full_2d.py', 'from ..cpp_interface.full_2d_stage import *',
     'full 2D solve boundary -> tm1.cpp_interface.full_2d_stage.*', 1),
    ('solvers/full_2d.py', 'from ..cpp_interface.solver_library import stage_capture',
     'full 2D solve boundary -> tm1.cpp_interface.solver_library', 1),
    ('solvers/full_2d.py', 'from ..cpp_interface import full_2d_stage\n'
     'full_2d_stage.StageDriver()\n'
     'full_2d_stage.run_stage()\nfull_2d_stage.zone_temperatures()',
     None, 0),
    ('solvers/full_2d.py', 'from ..cpp_interface import full_2d_stage\nfull_2d_stage.check_experiment()',
     'full 2D solve boundary -> tm1.cpp_interface.full_2d_stage.check_experiment', 1),
    ('cpp_interface/solver_library/saved_volume.py', 'from ...physical_models.fluid_props import WaterStateError',
     'native binding boundary -> tm1.physical_models', 1),
    ('cpp_interface/solver_library/saved_volume.py', 'import numpy', None, 0),
    ('cpp_interface/preparation_host.py', 'from ._native_diagnostics import native_error', None, 0),
    ('cpp_interface/_native_diagnostics.py', 'from ..physical_models.fluid_props import WaterStateError',
     'native binding boundary -> tm1.physical_models', 1),
    ('cpp_interface/solver_library/stage_capture.py', 'from ...solvers import full_2d',
     'native binding boundary -> tm1.solvers', 1),
    ('cpp_interface/solver_library/stage_capture.py', 'from ...physical_models import tpms_props',
     'native binding boundary -> tm1.physical_models', 1),
    ('cpp_interface/solver_library/stage_capture.py', 'from ...data_types.field_result import FieldResult',
     'native binding boundary -> tm1.data_types.field_result.FieldResult', 1),
    ('cpp_interface/solver_library/stage_capture.py',
     'from ...run_control.run_warnings import RangeRecord', 'native_values -> domain', 0),
    ('cpp_interface/new_binding.py', 'from ..physical_models.range_policy import assess_range',
     'native binding boundary -> tm1.physical_models.range_policy', 1),
    ('cpp_interface/new_binding.py', 'from ..file_io.text_file import read_text',
     'native binding boundary -> tm1.file_io.text_file', 1),
    ('cpp_interface/new_binding.py', 'from ..applications import cli',
     'native binding boundary -> tm1.applications', 1),
    ('cpp_interface/new_binding.py', 'from ..compute import compute',
     'native binding boundary -> tm1.compute', 1),
    ('cpp_interface/new_binding.py', 'from .. import *',
     'native binding boundary -> tm1.*', 1),
    ('cpp_interface/new_binding.py', 'from ..data_types import *',
     'native binding boundary -> tm1.data_types.*', 1),
    ('cpp_interface/quick_design.py', 'from ..data_types import *',
     'Quick solve boundary -> tm1.data_types.*', 1),
    ('cpp_interface/new_binding.py', 'from ..data_types.case_data import CaseData',
     'native binding boundary -> tm1.data_types.case_data.CaseData', 1),
    ('cpp_interface/new_binding.py', 'from ..data_types.performance_result import PerformanceResult',
     'native binding boundary -> tm1.data_types.performance_result.PerformanceResult', 1),
    ('cpp_interface/new_binding.py', 'from ..data_types.model_refs import ModelRef',
     'native binding boundary -> tm1.data_types.model_refs.ModelRef', 1),
    ('cpp_interface/new_binding.py', 'from ..model_configs import model_parameters\n'
     'from ..run_control.run_warnings import RangeRecord', 'native_values -> domain', 0),
    ('cpp_interface/solver_library/new_helper.py', 'from ...preprocess import api',
     'native binding boundary -> tm1.preprocess', 1),
    ('cpp_interface/solver_library/new_helper.py', 'from ...postprocess import api',
     'native binding boundary -> tm1.postprocess', 1),
    ('cpp_interface/solver_library/new_helper.py', 'from ...data_types.metric_spec import MetricSpec',
     'native binding boundary -> tm1.data_types.metric_spec.MetricSpec', 1),
    ('cpp_interface/quick_design.py', 'from ..data_types.case_data import CaseData',
     'Quick solve boundary -> tm1.data_types.case_data.CaseData', 1),
    ('cpp_interface/preparation_host.py', 'from ..data_types.field_result import FieldResult',
     'full preparation boundary -> tm1.data_types.field_result.FieldResult', 1),
    ('run_control/probe.py', 'from tm1.physical_models import range_policy', None, 0),
    ('run_control/probe.py', 'from tm1.physical_models import fluid_props',
     'domain (L0) -> models (L0.5) (1x): UPWARD import', 1),
    ('run_control/probe.py', 'import tm1.physical_models',
     'domain (L0) -> models (L0.5) (1x): UPWARD import', 1),
])
def test_layer_audit_applies_policy_to_each_import_spelling(tmp_path, monkeypatch, capsys,
                                                           filename, source, edge, exit_code):
    package = tmp_path / 'tm1'
    for unit in ('data_types', 'physical_models', 'applications/gui/ui',
                 'development/tests', 'file_io', 'physical_models/df_surrogate', 'preprocess'):
        (package / unit).mkdir(parents=True, exist_ok=True)
        (package / unit / '__init__.py').touch()
    (package / 'compute.py').touch()
    path = package / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding='utf-8')
    monkeypatch.setattr(audit, 'PKG', package)
    monkeypatch.setattr(audit, 'REPO', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['audit_import_graph', '--fail-on-violations'])

    assert audit.main() == exit_code
    output = ' '.join(capsys.readouterr().out.split())
    assert ('0 edges' if edge is None else edge) in output


def test_logger_names_do_not_include_the_package_name():
    from tm1.run_control.logutil import get_logger
    logger = get_logger('tm1.solvers.api')
    assert logger.name == 'tm1.solvers.api'
    assert get_logger('solvers.api') is logger


def test_published_workbook_module_help_uses_strict_cp1252_output(monkeypatch):
    monkeypatch.setenv('PYTHONIOENCODING', 'cp1252:strict')
    result = subprocess.run([sys.executable, '-m', 'tm1.development.runs.cfd_asym.ingest_cfd_kappa', '--help'],
                            cwd=REPO, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout


def test_cpp_interface_has_no_ctypes_references():
    offenders = []
    for path in sorted((REPO / 'python' / 'cpp_interface').rglob('*.py')):
        for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
            if 'ctypes' in line:
                offenders.append(f'{path.relative_to(REPO)}:{lineno}')
    assert not offenders, f'ctypes references remain in python/cpp_interface/: {offenders}'


@pytest.mark.parametrize('relpath,source,expected,exit_code', [
    ('python/solvers/bad.py', 'import PySide6.QtCore\n', 'Qt import outside GUI/smokes', 1),
    ('python/development/runs/_smoke_boot.py',
     'from PySide6.QtWidgets import QApplication as App\n'
     'from tm1.applications.gui.controllers import main_thread_gc as mtgc\n'
     'def boot():\n    app = App([])\n    mtgc.install(app)\n', None, 0),
    ('python/development/validation/bad.py',
     'from tm1.development.runs import _smoke_boot\n', 'smoke-tool import outside smokes/tests', 1),
    ('python/compute.py', 'from tm1.data_types.field_result import FieldResult\nFieldResult()\n',
     'stage DTO construction outside solvers/file_io/result_io.py', 1),
    ('python/compute.py', 'from dataclasses import replace\nreplace(obj, run_id="1")\n', None, 0),
    ('python/compute.py', 'class FieldResult:\n    pass\nFieldResult()\n', None, 0),
    ('python/compute.py',
     'def f():\n    from tm1.data_types.field_result import FieldResult\n    return FieldResult\n'
     'def g(FieldResult):\n    return FieldResult()\n', None, 0),
    ('python/preprocess/two_d/preparation.py',
     'from tm1.data_types.case_data import CaseData\nCaseData.from_compute_config()\n', None, 0),
    ('python/cpp_interface/bad.py', 'import _tm1_solver\n',
     'direct native extension import outside extensions.py', 1),
    ('python/solvers/bad.py', 'from tm1.cpp_interface import _tm1_solver\n',
     'direct native extension import outside extensions.py', 1),
    ('python/cpp_interface/bad.py', 'from . import _tm1_solver\n',
     'direct native extension import outside extensions.py', 1),
    ('python/cpp_interface/bad.py',
     'from importlib.util import spec_from_file_location as load_spec\n'
     'load_spec(name="tm1.cpp_interface._tm1_solver", location="x.pyd")\n',
     'native extension load outside extensions.py', 1),
    ('python/cpp_interface/bad.py',
     'import importlib as il\nil.import_module("tm1.cpp_interface._tm1_result")\n',
     'native extension load outside extensions.py', 1),
    ('python/applications/gui/ui/bad.py', 'def c_to_k(c):\n    return c + 273.15\n',
     'raw 273.15 temperature conversion in GUI', 1),
    ('python/applications/gui/ui/bad.py', 'from tm1.model_configs.units import CELSIUS_ZERO_K\n',
     'GUI imports CELSIUS_ZERO_K', 1),
    ('python/applications/gui/ui/bad.py',
     'from tm1.model_configs import units\ndef c_to_k(c):\n    return c + units.CELSIUS_ZERO_K\n',
     'GUI reads CELSIUS_ZERO_K', 1),
    ('python/applications/gui/ui/bad.py', 'import gc as collector\ncollector.collect()\n',
     'gc.collect() outside main_thread_gc.py', 1),
    ('python/applications/gui/main.py',
     'from PySide6.QtWidgets import QApplication as App\n'
     'def start():\n    return App([])\n', None, 0),
    ('python/applications/gui/ui/bad.py',
     'from PySide6.QtWidgets import QApplication as App\n'
     'if True:\n'
     '    def start():\n'
     '        return App([])\n',
     'QApplication() outside allowed GUI entry points', 1),
    ('python/applications/gui/ui/bad.py',
     'from PySide6.QtWidgets import QApplication as App\n'
     'def make(x=App([])):\n'
     '    return x\n',
     'QApplication() outside allowed GUI entry points', 1),
    ('python/applications/gui/ui/bad.py',
     'def to_k(c, offset=273.15):\n    return c + offset\n',
     'raw 273.15 temperature conversion in GUI', 1),
    ('tests/python/test_bad.py',
     'import pytest, zlib\n@pytest.mark.parametrize("v", [zlib.crc32(b"x")])\ndef test_v(v): pass\n',
     'hash/digest/checksum test call', 1),
    ('tests/python/test_bad.py', 'import hashlib\n',
     'hash/digest/checksum test import -> hashlib (audit_import_graph forbids hash-based tests.', 1),
    ('tests/python/test_bad.py', 'from zlib import crc32 as digest\ndigest(b"x")\n',
     'hash/digest/checksum test call', 1),
    ('tests/agent_mcp/test_bad.py', 'import importlib\nimportlib.import_module("hashlib")\n',
     'hash/digest/checksum dynamic import', 1),
    ('tests/python/worker/test_queries.py', 'import hashlib\n', None, 0),
    # T1-2 test-side H1 QApplication() checks (positives and negatives).
    ('tests/python/worker/good_probe.py',
     'from PySide6.QtWidgets import QApplication\n'
     'from tm1.applications.gui.controllers import main_thread_gc\n'
     'def run():\n    app = QApplication([])\n    main_thread_gc.install(app)\n', None, 0),
    ('tests/python/test_good_gui.py',
     'from PySide6.QtWidgets import QApplication\n'
     'def test_gui():\n    app = QApplication.instance() or QApplication([])\n    return app\n', None, 0),
    ('tests/python/worker/bad_probe.py',
     'from PySide6.QtWidgets import QApplication\n'
     'def run():\n    app = QApplication([])\n    return app\n',
     'QApplication() in test without main_thread_gc.install() in same block', 1),
    ('tests/python/test_spawn_bad.py',
     'import subprocess, sys\nfrom PySide6.QtWidgets import QApplication\n'
     'def _child():\n    app = QApplication.instance() or QApplication([])\n    return app\n'
     'def test_sub():\n    subprocess.run([sys.executable, "-c", "from tests.python.test_spawn_bad import _child"])\n',
     'QApplication() in test without main_thread_gc.install() in same block', 1),
    ('tests/python/worker/bad_branch_probe.py',
     'from PySide6.QtWidgets import QApplication\n'
     'from tm1.applications.gui.controllers import main_thread_gc\n'
     'def run(flag):\n    app = QApplication([])\n    if flag:\n        main_thread_gc.install(app)\n',
     'QApplication() in test without main_thread_gc.install() in same block', 1),
    # T1-2 Windows-only ctypes API guards (positives and negatives).
    ('tests/python/test_win_ok.py',
     'import ctypes, sys\nimport pytest\n'
     'def _win_api():\n    return ctypes.WinDLL("kernel32")\n'
     '@pytest.mark.skipif(sys.platform != "win32", reason="win")\n'
     'def test_win():\n    return _win_api()\n', None, 0),
    ('tests/python/test_win_if_ok.py',
     'import ctypes, sys\n'
     'def helper():\n    if sys.platform == "win32":\n        raise ctypes.WinError(1)\n', None, 0),
    ('tests/python/test_win_toplevel_bad.py',
     'import ctypes, sys\nimport pytest\n'
     'pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="win")\n'
     'KERNEL = ctypes.WinDLL("kernel32")\n',
     'top-level Windows-only API without enclosing sys.platform guard', 1),
    ('tests/python/test_win_unguarded_bad.py',
     'import ctypes\n'
     'def test_bad():\n    raise ctypes.WinError(1)\n',
     'Windows-only API in test_bad() without sys.platform guard', 1),
    ('tests/python/test_win_helper_leak_bad.py',
     'import ctypes, sys\nimport pytest\n'
     'def _win_api():\n    return ctypes.WinDLL("kernel32")\n'
     '@pytest.mark.skipif(sys.platform != "win32", reason="win")\n'
     'def test_a():\n    return _win_api()\n'
     'def test_b():\n    return _win_api()\n',
     'test_b() calls Windows-only helper _win_api() without sys.platform guard', 1),
    ('tests/python/test_win_class_bad.py',
     'import ctypes\nclass TestWin:\n    def test_m(self):\n        raise ctypes.WinError(1)\n',
     'Windows-only API in TestWin.test_m() without sys.platform guard', 1),
    # R1-01 / Opus L-1: inverted platform predicates and else branches.
    ('tests/python/test_win_inverted_if_bad.py',
     'import ctypes, sys\n'
     'if sys.platform != "win32":\n    K = ctypes.WinDLL("kernel32")\n',
     'top-level Windows-only API without enclosing sys.platform guard', 1),
    ('tests/python/test_win_else_bad.py',
     'import ctypes, sys\n'
     'if sys.platform == "win32":\n    pass\nelse:\n    K = ctypes.WinDLL("kernel32")\n',
     'top-level Windows-only API without enclosing sys.platform guard', 1),
    ('tests/python/test_win_inverted_skipif_bad.py',
     'import ctypes, sys\nimport pytest\n'
     '@pytest.mark.skipif(sys.platform == "win32", reason="wrong direction")\n'
     'def test_bad():\n    return ctypes.WinDLL("kernel32")\n',
     'Windows-only API in test_bad() without sys.platform guard', 1),
    ('tests/python/test_win_early_return_inverted_bad.py',
     'import ctypes, sys\n'
     'def test_bad():\n    if sys.platform == "win32":\n        return\n    return ctypes.WinDLL("kernel32")\n',
     'Windows-only API in test_bad() without sys.platform guard', 1),
    # R1-02 / Opus M-1: import-time evaluation in if.test, class body, and def headers.
    ('tests/python/test_win_if_test_bad.py',
     'import ctypes\nif ctypes.windll.shell32.IsUserAnAdmin():\n    pass\n',
     'top-level Windows-only API without enclosing sys.platform guard', 1),
    ('tests/python/test_win_class_body_bad.py',
     'import ctypes, sys\nimport pytest\n'
     'pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="win")\n'
     'class TestA:\n    api = ctypes.WinDLL("kernel32")\n',
     'top-level Windows-only API without enclosing sys.platform guard', 1),
    ('tests/python/test_win_def_default_bad.py',
     'import ctypes, sys\nimport pytest\n'
     'pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="win")\n'
     'def test_load(api=ctypes.WinDLL("kernel32")):\n    return api\n',
     'top-level Windows-only API without enclosing sys.platform guard', 1),
    ('tests/python/test_win_guarded_class_ok.py',
     'import ctypes, sys\n'
     'if sys.platform == "win32":\n    class WinOnly:\n        api = ctypes.WinDLL("kernel32")\n',
     None, 0),
    # R1-03: helper skipif ignored; guarded class method & straight-line pytest.skip() accepted.
    ('tests/python/test_win_helper_skipif_bad.py',
     'import ctypes, sys\nimport pytest\n'
     '@pytest.mark.skipif(sys.platform != "win32", reason="not collectable")\n'
     'def _dll():\n    return ctypes.WinDLL("kernel32")\n'
     'def test_calls():\n    return _dll()\n',
     'test_calls() calls Windows-only helper _dll() without sys.platform guard', 1),
    ('tests/python/test_win_class_caller_ok.py',
     'import ctypes, sys\nimport pytest\n'
     'def _dll():\n    return ctypes.WinDLL("kernel32")\n'
     'class TestWin:\n    @pytest.mark.skipif(sys.platform != "win32", reason="win")\n'
     '    def test_m(self):\n        return _dll()\n',
     None, 0),
    ('tests/python/test_win_straight_skip_ok.py',
     'import ctypes, sys\nimport pytest\n'
     'def _dll():\n    return ctypes.WinDLL("kernel32")\n'
     'def test_m():\n    if sys.platform != "win32":\n        pytest.skip("win")\n    return _dll()\n',
     None, 0),
    # R1-04 / Opus N-2: walrus, reversed or-order, unreachable install after return, overwritten var, with-header.
    ('tests/python/test_qapp_walrus_bad.py',
     'from PySide6.QtWidgets import QApplication\n'
     'def test_bad():\n    if (app := QApplication([])):\n        return app\n',
     'QApplication() in test without main_thread_gc.install() in same block', 1),
    ('tests/python/test_qapp_reversed_or_bad.py',
     'from PySide6.QtWidgets import QApplication\n'
     'def test_bad():\n    app = QApplication([]) or QApplication.instance()\n    return app\n',
     'QApplication() in test without main_thread_gc.install() in same block', 1),
    ('tests/python/worker/bad_after_return_probe.py',
     'from PySide6.QtWidgets import QApplication\n'
     'from tm1.applications.gui.controllers import main_thread_gc\n'
     'def run():\n    app = QApplication([])\n    return app\n    main_thread_gc.install(app)\n',
     'QApplication() in test without main_thread_gc.install() in same block', 1),
    ('tests/python/worker/bad_overwrite_probe.py',
     'from PySide6.QtWidgets import QApplication\n'
     'from tm1.applications.gui.controllers import main_thread_gc\n'
     'def run():\n    app = QApplication([])\n    app = object()\n    main_thread_gc.install(app)\n',
     'QApplication() in test without main_thread_gc.install() in same block', 1),
    ('tests/python/test_qapp_with_bad.py',
     'from contextlib import nullcontext\nfrom PySide6.QtWidgets import QApplication\n'
     'def test_bad():\n    with nullcontext(QApplication([])) as app:\n        return app\n',
     'QApplication() in test without main_thread_gc.install() in same block', 1),
    # R1-05: subprocess self-launch detection via __name__ f-string, direct/aliased imports vs unrelated subprocess command.
    ('tests/python/test_spawn_fstring_bad.py',
     'import subprocess, sys\nfrom PySide6.QtWidgets import QApplication\n'
     'def _child():\n    app = QApplication.instance() or QApplication([])\n    return app\n'
     'def test_sub():\n    code = f"from {__name__} import _child; _child()"\n'
     '    subprocess.run([sys.executable, "-c", code])\n',
     'QApplication() in test without main_thread_gc.install() in same block', 1),
    ('tests/python/test_spawn_from_run_bad.py',
     'from subprocess import run\nimport sys\nfrom PySide6.QtWidgets import QApplication\n'
     'def _child():\n    app = QApplication.instance() or QApplication([])\n    return app\n'
     'def test_sub():\n    run([sys.executable, "-c", f"from {__name__} import _child; _child()"])\n',
     'QApplication() in test without main_thread_gc.install() in same block', 1),
    ('tests/python/test_spawn_alias_sp_bad.py',
     'import subprocess as sp, sys\nfrom PySide6.QtWidgets import QApplication\n'
     'def _child():\n    app = QApplication.instance() or QApplication([])\n    return app\n'
     'def test_sub():\n    sp.Popen([sys.executable, "-c", f"from {__name__} import _child; _child()"])\n',
     'QApplication() in test without main_thread_gc.install() in same block', 1),
    ('tests/python/test_unrelated_subprocess_ok.py',
     'import subprocess\nfrom PySide6.QtWidgets import QApplication\n'
     'LOG_NAME = "test_unrelated_subprocess_ok.log"\n'
     'def test_gui():\n    subprocess.run(["git", "--version"])\n'
     '    app = QApplication.instance() or QApplication([])\n    return app\n',
     None, 0),
    # R1-01: short-circuit platform guard in `and` expression vs reversed order.
    ('tests/python/test_short_circuit_win_ok.py',
     'import ctypes, sys\n'
     'def test_admin():\n'
     '    if sys.platform == "win32" and ctypes.windll.shell32.IsUserAnAdmin():\n'
     '        return True\n'
     '    ok = sys.platform == "win32" and ctypes.windll.shell32.IsUserAnAdmin()\n'
     '    return ok\n',
     None, 0),
    ('tests/python/test_short_circuit_reversed_bad.py',
     'import ctypes, sys\n'
     'def test_admin():\n'
     '    if ctypes.windll.shell32.IsUserAnAdmin() and sys.platform == "win32":\n'
     '        return True\n',
     'Windows-only API in test_admin() without sys.platform guard -> ctypes.windll', 1),
    # R1-02: class-local ctypes import alias in class attribute and method default.
    ('tests/python/test_class_local_ctypes_attr_bad.py',
     'class TestDLL:\n'
     '    import ctypes as ct\n'
     '    dll = ct.WinDLL("kernel32")\n',
     'top-level Windows-only API without enclosing sys.platform guard -> ctypes.WinDLL', 1),
    ('tests/python/test_class_local_ctypes_default_bad.py',
     'class TestDLL:\n'
     '    import ctypes as ct\n'
     '    def test_x(self, api=ct.WinDLL("kernel32")):\n'
     '        return api\n',
     'top-level Windows-only API without enclosing sys.platform guard -> ctypes.WinDLL', 1),
    # R1-03 / R3-02: nested helpers called through guarded vs unguarded local helper chains.
    ('tests/python/test_nested_helper_guarded_ok.py',
     'import ctypes, sys\n'
     'def test_nested():\n'
     '    def _dll():\n'
     '        return ctypes.WinDLL("kernel32")\n'
     '    if sys.platform == "win32":\n'
     '        return _dll()\n'
     '    return None\n',
     None, 0),
    ('tests/python/test_nested_helper_unguarded_bad.py',
     'import ctypes\n'
     'def test_nested():\n'
     '    def _dll():\n'
     '        return ctypes.WinDLL("kernel32")\n'
     '    return _dll()\n',
     'Windows-only API in test_nested() without sys.platform guard -> ctypes.WinDLL', 1),
    ('tests/python/test_nested_chain_guarded_ok.py',
     'import ctypes, sys\n'
     'def test_nested_chain():\n'
     '    def _dll():\n'
     '        return ctypes.WinDLL("kernel32")\n'
     '    def _handle():\n'
     '        return _dll()\n'
     '    def _platform_handle():\n'
     '        if sys.platform == "win32":\n'
     '            return _handle()\n'
     '        return None\n'
     '    return _platform_handle()\n',
     None, 0),
    ('tests/python/test_nested_chain_unguarded_bad.py',
     'import ctypes\n'
     'def test_nested_chain():\n'
     '    def _dll():\n'
     '        return ctypes.WinDLL("kernel32")\n'
     '    def _handle():\n'
     '        return _dll()\n'
     '    def _platform_handle():\n'
     '        return _handle()\n'
     '    return _platform_handle()\n',
     'Windows-only API in test_nested_chain() without sys.platform guard -> ctypes.WinDLL', 1),
    # R1-04: walrus-bound QApplication with install() vs tuple-unpack overwrite before install().
    ('tests/python/worker/good_walrus_qapp_probe.py',
     'from PySide6.QtWidgets import QApplication\n'
     'from tm1.applications.gui.controllers import main_thread_gc\n'
     'def run():\n'
     '    if (app := QApplication([])) is None:\n'
     '        return\n'
     '    main_thread_gc.install(app)\n',
     None, 0),
    ('tests/python/worker/bad_walrus_no_install_probe.py',
     'from PySide6.QtWidgets import QApplication\n'
     'def run():\n'
     '    if (app := QApplication([])) is None:\n'
     '        return\n'
     '    return app\n',
     'QApplication() in test without main_thread_gc.install() in same block', 1),
    ('tests/python/worker/bad_tuple_unpack_overwrite_probe.py',
     'from PySide6.QtWidgets import QApplication\n'
     'from tm1.applications.gui.controllers import main_thread_gc\n'
     'def run(pair):\n'
     '    app = QApplication([])\n'
     '    app, timer = pair\n'
     '    main_thread_gc.install(app)\n',
     'QApplication() in test without main_thread_gc.install() in same block', 1),
])
def test_python_policy_audit_checks_code_and_test_boundaries(tmp_path, monkeypatch, capsys,
                                                             relpath, source, expected, exit_code):
    pkg = tmp_path / 'python'
    for sub in ('solvers', 'preprocess/two_d', 'cpp_interface', 'applications/gui/ui',
                'development/runs', 'development/validation'):
        (pkg / sub).mkdir(parents=True, exist_ok=True)
        (pkg / sub / '__init__.py').touch()
    (tmp_path / 'tests/python/worker').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'tests/agent_mcp').mkdir(parents=True, exist_ok=True)
    path = tmp_path / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding='utf-8')
    monkeypatch.setattr(audit, 'PKG', pkg)
    monkeypatch.setattr(audit, 'REPO', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['audit_import_graph', '--fail-on-violations'])

    assert audit.main() == exit_code
    output = ' '.join(capsys.readouterr().out.split())
    if expected is None:
        assert 'VIOLATIONS (0)' in output
    else:
        assert expected in output


def test_audit_main_detects_cycle_in_newly_covered_owner(tmp_path, monkeypatch, capsys):
    pkg = tmp_path / 'python'
    (pkg / 'preprocess').mkdir(parents=True)
    (pkg / 'preprocess/__init__.py').touch()
    (pkg / 'preprocess/alpha.py').write_text('from tm1.preprocess import beta\n', encoding='utf-8')
    (pkg / 'preprocess/beta.py').write_text('from tm1.preprocess import alpha\n', encoding='utf-8')
    monkeypatch.setattr(audit, 'PKG', pkg)
    monkeypatch.setattr(audit, 'REPO', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['audit_import_graph', '--fail-on-violations'])
    assert audit.main() == 1
    out = capsys.readouterr().out
    assert 'import cycle in preprocess:' in out, out
