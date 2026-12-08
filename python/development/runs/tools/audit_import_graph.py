"""Static import-graph audit for the tm1 package (P1.1, 2026-07-19).

AST-based — no module is actually imported, so GUI side effects cannot
bite. Recognises current package-qualified and relative imports, plus historical
top-level imports when auditing old source. That recognition does not make old
``from solvers.x import y`` paths supported runtime entry points.

Usage (from repo root):
    python -m tm1.development.runs.tools.audit_import_graph
    python -m tm1.development.runs.tools.audit_import_graph --fail-on-violations

The audit also rejects import cycles between the modules of each owner in
``CYCLE_OWNERS`` and prints the cycle path.

The layer model below encodes the INTENDED dependency direction (lower may
never import higher). validation/runs/tests are "free" consumers: they may
import anything, but nothing outside their tier may import them.
"""
from __future__ import annotations

import ast
import sys
from collections import Counter, defaultdict
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

PKG = Path(__file__).resolve().parents[3]          # Python source directory
REPO = PKG.parent

# intended layering: unit -> layer index (lower = more fundamental)
LAYERS = {
    "logutil": 0, "configs": 0, "domain": 0, "native_values": 0,
    "models": 0.5, "result_math": 0.5, "result_display": 0.5,
    "solvers": 1, "preprocess": 2, "postprocess": 2,
    "df_surrogate": 2, "design": 2, "io": 2,
    "pipelines": 3, "optimization": 3, "workflows": 3, "compute": 3,
    "protocol": 0, "worker": 4, "controllers": 4,
    "result_adapter": 4, "records": 4,
    "ui": 5, "main": 5, "cli": 5, "mcp_server": 5,
}
FREE = {"validation", "runs", "tests", "poc"}       # may import anything

# Directory groups keep each existing dependency owner separate.
OWNERS = {
    "physical_models.df_surrogate": "df_surrogate",
    "physical_models.range_policy": "domain",
    "physical_models": "models",
    "postprocess.result_display": "result_display",
    "postprocess.result_math": "result_math",
    "run_control.logutil": "logutil",
    "run_control": "domain",
    "data_types": "domain",
    "file_io.text_file": "domain",
    "file_io": "io",
    "model_configs": "configs",
    "applications.cli.cli_options": "io",
    "applications.mcp_server": "mcp_server",
    "cpp_interface": "native_values",
    **{f"applications.gui.{name}": name for name in ("main", "ui", "controllers")},
    **{f"applications.{name}": name for name in (
        "design", "optimization", "cli", "result_adapter", "records", "protocol", "worker")},
    "applications.execution": "workflows",
    **{f"development.{name}": name for name in ("tests", "validation", "runs")},
}

# Adjudicated upward edges (P1.9, 2026-07-20) — ACCEPTED with rationale,
# reported separately, never counted as violations. Adding an entry here is
# an architecture decision: document it in docs/architecture.md.
SANCTIONED = {
    ("models", "df_surrogate"):
        "shared physical models consume the existing versioned DF closure; "
        "TM1 extraction preserves the previously sanctioned closure boundary. "
        "No numerical backend is imported by the model entry points.",
}

# D1 permits these native-backed owners at the named GUI sites.
GUI_NATIVE_OWNERS = {
    'case_files': {'physical_models.grid', 'physical_models.nu_correlations', 'data_types.compute_config'},
    # Preset grid constants, Nu parameters and configuration types.
    'main_window': {'data_types.compute_config'},  # Pressure bounds.
    'window_config': {'data_types.compute_config'},  # Form types and conversion.
    'single_run': {'data_types.compute_config'},  # Validate the saved configuration.
    'optimize_panel': {'physical_models.continuous_field', 'data_types.compute_config'},  # Field preview and validation.
    'zone_table': {'physical_models.zone_config'},  # Python zone types and validation.
    'panel_vis_3d': {'physical_models.tpms_geometry', 'physical_models.field_coordinates_3d'},  # Port outlines and cell size.
    'vis3d_lattice_worker': {'physical_models.tpms_geometry'},  # Closed-cap lattice mesh and cell size.
    'field_results': {'postprocess.claims'}, 'run_history': {'postprocess.claims'},  # Saved range evidence.
}


def _worker_boundary(path, unit, names):
    for name in names:
        package = name.split('.')[0]
        if unit in {'ui', 'controllers', 'main'} and package in {'torch', 'botorch', 'gpytorch'}:
            return f'{path.name}: GUI imports a BO runtime {name}'
        if ((package in {'mcp', 'mcp_types'} and unit not in {'mcp_server', 'tests'})
                or (package == 'openai' and unit in {'worker', 'protocol'})):
            return f'{path.name}: {unit} imports {name}'
        if unit == 'mcp_server' and (name == 'tm1.applications.optimization'
                                     or name.startswith('tm1.applications.optimization.')):
            return f'{path.name}: {unit} imports {name}'
        if unit in {'worker', 'protocol', 'mcp_server'} and (
                package in {'PySide6', 'PyQt6', 'qtpy', 'vtk', 'vtkmodules', 'pyvista', 'pyvistaqt', 'matplotlib',
                            'torch', 'gpytorch', 'botorch'}
                or name == 'tm1.applications.gui' or name.startswith('tm1.applications.gui.')):
            return f'{path.name}: {unit} imports {name}'
        if unit not in {'ui', 'controllers', 'main'} or not name.startswith('tm1.'):
            continue
        target = name.removeprefix('tm1.')
        if '.'.join(target.split('.')[:3]) in {
                'applications.optimization.multi_condition', 'applications.optimization.multi_condition_optimizer'}:
            return f'{path.name}: GUI imports a BO execution module {name}'
        owners = ('physical_models', 'cpp_interface', 'preprocess', 'data_types.compute_config', 'postprocess.claims')
        if any(target == owner or target.startswith(owner + '.') for owner in owners):
            allowed = GUI_NATIVE_OWNERS.get(path.stem, ()) if path.parent == PKG / 'applications/gui/ui' else ()
            if not any(target == owner or target.startswith(owner + '.') for owner in allowed):
                return f'{path.name}: GUI import of native-backed owner {name}'
    return None


def source_paths():
    roots = (PKG, REPO / 'tests/python', REPO / 'tests/agent_mcp') if PKG.name == 'python' else (PKG,)
    for directory in roots:
        yield from (path for path in directory.rglob('*.py') if '__pycache__' not in path.parts)


def discover_units() -> set[str]:
    return {unit_of(path) for path in source_paths()}


def unit_of(py: Path) -> str:
    if py.is_relative_to(PKG.parent / 'tests'):
        return 'tests'
    rel = py.relative_to(PKG)
    name = '.'.join(rel.with_suffix('').parts).removesuffix('.__init__')
    for prefix, owner in OWNERS.items():
        if name == prefix or name.startswith(prefix + '.'):
            return owner
    return rel.parts[0] if len(rel.parts) > 1 else rel.stem


def import_targets(node: ast.AST, package: str) -> list[str]:
    """Resolve import spellings without importing or evaluating source."""
    if isinstance(node, ast.Import):
        return [item.name for item in node.names]
    if isinstance(node, ast.ImportFrom):
        module = node.module or ''
        if node.level:
            module = resolve_name('.' * node.level + module, package)
        return [module, *(module + '.' + item.name for item in node.names
                          if item.name != '*')]
    return []


def _policy_targets(node: ast.AST, package: str) -> list[str]:
    targets = import_targets(node, package)
    if isinstance(node, ast.ImportFrom) and targets[0] == "tm1.physical_models" and len(targets) > 1:
        # Classify named physical_models submodules by their own owners.
        return targets[1:]
    return targets


def target_unit(name: str, units: set[str]) -> str | None:
    parts = name.split(".")
    if parts[0] == "tm1":
        parts = parts[1:]
    elif parts[0] in sys.stdlib_module_names:
        return None
    name = '.'.join(parts)
    for prefix, owner in OWNERS.items():
        if name == prefix or name.startswith(prefix + '.'):
            return owner if owner in units else None
    if parts and parts[0] in units:
        return parts[0]
    return None


_DTO_PACKAGES = {"tm1.data_types", "data_types"}
_STAGE_DTO_MODULES = {
    f"{package}.{module}" for package in _DTO_PACKAGES
    for module in ("case_data", "model_refs", "field_result", "metric_spec", "performance_result")
}
_STAGE_DTO_TYPES = {"CaseData", "FieldResult", "MetricSpec", "MetricValue", "PerformanceResult", "ModelRef"}
_OTHER_STAGE_MODULES = {"full_2d_stage", "full_3d_stage", "native_preparation", "preparation_host",
                        "inlet_properties", "_native_lut", "quick_design", "_native_preparation_3d", "quick_preparation"}
_FULL_2D_FORBIDDEN_SIBLINGS = {"full_3d_stage", "quick_design", "native_preparation", "inlet_properties", "_native_lut",
                               "result_evaluation", "_native_preparation_3d", "quick_preparation", "*"}
_FULL_3D_FORBIDDEN_SIBLINGS = {"full_2d_stage", "quick_design", "native_preparation", "inlet_properties", "_native_lut",
                               "result_evaluation", "_native_preparation_3d", "quick_preparation", "*"}
_QUICK_PREPARATION_IMPORTS = {"tm1.cpp_interface.quick_preparation"}
# Shared ABI layouts use wire types from _native_df and _native_result.
_FULL_PREPARATION_WIRE_MODULES = {
    "native_preparation", "preparation_host", "inlet_properties", "_native_lut",
    "extensions", "_native_preparation_3d", "_native_values",
    "_native_properties", "_native_df", "_native_result", "_native_diagnostics",
}
_TYPE_GUARDS = {"typing.TYPE_CHECKING", "typing_extensions.TYPE_CHECKING"}
_BINDING_NAMESPACES = {"tm1", "tm1.cpp_interface", *_DTO_PACKAGES,
                       "typing", "typing_extensions", *_TYPE_GUARDS}


def _invalid_stage_target(host, target, binding, operations):
    if not target.startswith("tm1."):
        return False
    area, _, member = target.removeprefix("tm1.").partition(".")
    module, _, name = member.partition(".")
    if binding == "sizing":
        # Sizing reads final gate facts from the result image and uses the existing flow queries.
        if area != "cpp_interface" or not module:
            return False
        if module == "_native_flow":
            return name.partition(".")[0] not in {"", "temperature_target", "cooling_proxy_needs_target", "cooling_proxy", "volume"}
        return module != "_native_result_checks" or name.partition(".")[0] not in operations
    if binding == "solver_api":
        return area == "cpp_interface" and bool(module)
    if binding == "native_preparation":
        if host and not operations and area == "cpp_interface":
            # The public API reaches these native operations through the stage host.
            return module in _FULL_PREPARATION_WIRE_MODULES
        if host and operations and area == "preprocess" and module == "quick_design":
            return True
        if not host and area == "cpp_interface" and module:
            return module not in _FULL_PREPARATION_WIRE_MODULES
    if binding in {"quick_design", "quick_preparation"}:
        if area == "cpp_interface" and module != binding and module in _OTHER_STAGE_MODULES:
            return True
    elif binding in {"full_2d_stage", "full_3d_stage"}:
        forbidden_siblings = _FULL_2D_FORBIDDEN_SIBLINGS if binding == "full_2d_stage" else _FULL_3D_FORBIDDEN_SIBLINGS
        if area == "cpp_interface" and module in forbidden_siblings:
            return True
    if host:
        return area == "cpp_interface" and bool(module) and (
            module != binding or name.partition(".")[0] not in operations)
    return (area in {"applications", "compute", "file_io", "physical_models",
                     "postprocess", "preprocess", "solvers", "*"}
            or (area == "data_types" and module == "*"))


def _dto_import(target, modules, types):
    owner, _, name = target.rpartition(".")
    return target in modules or owner in modules or name in types


def _qualified_names(node, aliases):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return set()
    suffix = "".join("." + part for part in reversed(parts))
    return {name + suffix if name else "" for name in aliases.get(node.id, ())}


def _possible_names(paths):
    # An empty name denotes a local value on a path without that import.
    return {name: set().union(*(path.get(name, {""}) for path in paths))
            for name in set().union(*paths)}


class _StageImportAudit(ast.NodeVisitor):
    """Check host access to native operations. Permit DTO imports in the binding only for type checking."""

    def __init__(self, host, package, binding, operations, dto_modules, dto_types):
        self.binding = binding
        self.operations = operations
        self.dto_modules = dto_modules
        self.dto_types = dto_types
        self.host = host
        self.package = package
        self.aliases = {}
        self.module_names = self.aliases
        self.class_parent = None
        self.functions = []
        self.violations = []

    def bind(self, name, targets):
        # The binding needs only package names and type guards to check its imports.
        if not self.host:
            targets = {target if target in _BINDING_NAMESPACES else "" for target in targets}
        if targets and targets != {""}:
            self.aliases[name] = targets
        else:
            self.aliases.pop(name, None)

    def scope(self, nodes, aliases):
        outer = self.aliases, self.functions, self.class_parent
        self.aliases, self.functions, self.class_parent = aliases, [], None
        for node in nodes:
            self.visit(node)
        # Functions can use imports that follow their definitions.
        for function in self.functions:
            local = aliases.copy()
            args = function.args
            for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
                if arg is not None:
                    local.pop(arg.arg, None)
            body = [function.body] if isinstance(function, ast.Lambda) else function.body
            self.scope(body, local)
        self.aliases, self.functions, self.class_parent = outer

    def visit_Import(self, node):
        targets = import_targets(node, self.package)
        if (self.binding == "native_preparation" and isinstance(node, ast.ImportFrom)
                and node.names[0].name == "*" and targets[0].split(".", 1)[0] == "tm1"):
            self.violations.append((node.lineno, targets[0] + ".*"))
        if not self.host:
            # Report the imported member when the statement names one.
            forbidden = next((name for name in reversed(targets) if _dto_import(name, self.dto_modules, self.dto_types)), None)
            if forbidden:
                self.violations.append((node.lineno, forbidden))
        for item in node.names:
            if item.name == "*":
                if targets[0] + ".TYPE_CHECKING" in _TYPE_GUARDS:
                    self.bind("TYPE_CHECKING", {targets[0] + ".TYPE_CHECKING"})
                continue
            if isinstance(node, ast.ImportFrom):
                self.bind(item.asname or item.name, {targets[0] + "." + item.name})
            else:
                root = item.name.partition(".")[0]
                self.bind(item.asname or root, {item.name if item.asname else root})

    visit_ImportFrom = visit_Import

    def visit_Name(self, node):
        if not isinstance(node.ctx, ast.Load):
            self.aliases.pop(node.id, None)

    def visit_Global(self, node):
        for name in node.names:
            self.bind(name, self.module_names.get(name, set()))

    def visit_Attribute(self, node):
        targets = _qualified_names(node, self.aliases)
        for target in sorted(targets):
            # A loaded DTO module or exported class is also available through its parent package.
            if (_invalid_stage_target(self.host, target, self.binding, self.operations)
                    or (not self.host and isinstance(node.ctx, ast.Load) and (
                        target in self.dto_modules
                        or (target.rpartition(".")[0] in _DTO_PACKAGES and target.rpartition(".")[2] in self.dto_types)))):
                self.violations.append((node.lineno, target))
        self.visit(node.value)

    def type_guard(self, test):
        guard = _qualified_names(test, self.aliases)
        if guard and guard <= _TYPE_GUARDS:
            return False
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            value = self.type_guard(test.operand)
            return None if value is None else not value
        if isinstance(test, ast.BoolOp):
            stop = isinstance(test.op, ast.Or)
            values = [self.type_guard(part) for part in test.values]
            if stop in values:
                return stop
            if None not in values:
                return not stop
        return None

    def visit_BoolOp(self, node):
        stop = isinstance(node.op, ast.Or)
        for part in node.values:
            self.visit(part)
            if self.type_guard(part) is stop:
                break

    def visit_If(self, node):
        self.visit(node.test)
        guard = self.type_guard(node.test)
        if guard is not None:
            for statement in (node.body if guard else node.orelse):
                self.visit(statement)
        else:
            self.branches(((node.body, self.aliases), (node.orelse, self.aliases)))

    def branches(self, paths):
        outer = self.aliases
        outcomes = []
        for statements, names in paths:
            self.aliases = names.copy()
            for statement in statements:
                self.visit(statement)
            outcomes.append(self.aliases)
        outer.clear()
        outer.update(_possible_names(outcomes))
        self.aliases = outer

    def visit_Try(self, node):
        possible = [self.aliases.copy()]
        for statement in node.body:
            self.visit(statement)
            possible.append(self.aliases.copy())
        failure = _possible_names(possible)
        paths = [(node.orelse, self.aliases)]
        paths.extend(((handler,), failure) for handler in node.handlers)
        self.branches(paths)
        for statement in node.finalbody:
            self.visit(statement)

    visit_TryStar = visit_Try

    def visit_FunctionDef(self, node):
        defaults = (*node.args.defaults, *node.args.kw_defaults)
        for expr in (*getattr(node, "decorator_list", ()), *defaults):
            if expr is not None:
                self.visit(expr)
        if not isinstance(node, ast.Lambda):
            self.aliases.pop(node.name, None)
        self.functions.append(node)

    visit_AsyncFunctionDef = visit_Lambda = visit_FunctionDef

    def visit_ClassDef(self, node):
        for expr in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(expr)
        # Methods and comprehension bodies use the enclosing function or module names.
        outer = self.aliases, self.class_parent
        if self.class_parent is None:
            self.class_parent = self.aliases
        self.aliases = self.class_parent.copy()
        for statement in node.body:
            self.visit(statement)
        self.aliases, self.class_parent = outer
        self.aliases.pop(node.name, None)

    def visit_ListComp(self, node):
        first, *rest = node.generators
        self.visit(first.iter)
        inner = [first.target, *first.ifs]
        for clause in rest:
            inner.extend((clause.iter, clause.target, *clause.ifs))
        inner.extend((node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,))
        enclosing = self.aliases if self.class_parent is None else self.class_parent
        self.scope(inner, enclosing.copy())

    visit_DictComp = visit_SetComp = visit_GeneratorExp = visit_ListComp

    def visit_Assign(self, node):
        if node.value is None:
            return
        self.visit(node.value)
        alias = _qualified_names(node.value, self.aliases) if self.host else set()
        for target in (node.targets if isinstance(node, ast.Assign) else (node.target,)):
            self.visit(target)
            if alias and isinstance(target, ast.Name):
                self.bind(target.id, alias)

    visit_AnnAssign = visit_NamedExpr = visit_Assign

    def visit_TypeAlias(self, node):
        self.visit(node.name)

    def visit_For(self, node):
        self.visit(node.iter)
        self.branches([((), self.aliases), ([node.target, *node.body], self.aliases)])
        for statement in node.orelse:
            self.visit(statement)

    visit_AsyncFor = visit_For

    def visit_While(self, node):
        self.visit(node.test)
        if self.type_guard(node.test) is not False:
            self.branches([((), self.aliases), (node.body, self.aliases)])
        for statement in node.orelse:
            self.visit(statement)

    def visit_ExceptHandler(self, node):
        if node.type is not None:
            self.visit(node.type)
        self.aliases.pop(node.name, None)
        for statement in node.body:
            self.visit(statement)

    def visit_MatchAs(self, node):
        self.generic_visit(node)
        self.aliases.pop(node.rest if isinstance(node, ast.MatchMapping) else node.name, None)

    visit_MatchMapping = visit_MatchStar = visit_MatchAs


def _stage_boundary_violations(path, tree, package):
    preparation_api = path == PKG / "preprocess/api.py"
    if preparation_api or path == PKG / "applications/design/sizing.py":
        for node in ast.walk(tree):
            for target in import_targets(node, package):
                if target in _QUICK_PREPARATION_IMPORTS:
                    yield f"{path.relative_to(REPO)}:{node.lineno}: Quick preparation boundary -> {target}"
                    break
    if path == PKG / "applications/design/sizing.py":
        label, binding, operations = "Quick final condition", "sizing", {"", "final_condition"}
    elif path == PKG / "solvers/api.py":
        label, binding, operations = "solver API", "solver_api", set()
    elif (preparation_api or path == PKG / "preprocess/two_d/preparation.py" or path.parent == PKG / "cpp_interface"
            and path.stem in {"native_preparation", "preparation_host", "inlet_properties", "_native_lut",
                              "_native_preparation_3d"}):
        label, binding = "full preparation", "native_preparation"
        operations = set() if preparation_api else {"", "pack_input", "run_preparation"}
    elif path == PKG / "preprocess/three_d/preparation.py":
        label, binding = "full 3D preparation", "native_preparation"
        operations = {"", "pack_volume_input", "run_volume_preparation"}
    elif path in (PKG / "preprocess/quick_design.py", PKG / "cpp_interface/quick_preparation.py"):
        label, binding, operations = "Quick preparation", "quick_preparation", {"", "run_preparation"}
    elif path in (PKG / "solvers/quick_design.py", PKG / "cpp_interface/quick_design.py"):
        label, binding, operations = "Quick solve", "quick_design", {"", "QuickSolver"}
    elif path == PKG / "solvers/physical_ledger.py":
        label, binding, operations = "solver port ledger", "full_2d_stage", {"", "ports_complete"}
    elif path in (PKG / "solvers/full_2d.py", PKG / "cpp_interface/full_2d_stage.py"):
        label, binding = "full 2D solve", "full_2d_stage"
        operations = {"", "StageDriver", "run_stage", "zone_temperatures"}
    elif path in (PKG / "solvers/full_3d.py", PKG / "cpp_interface/full_3d_stage.py"):
        label, binding = "full 3D solve", "full_3d_stage"
        operations = {"", "StageDriver", "run_stage"}
    elif (path.parent == PKG / "postprocess" and path.stem in {"api", "evaluation"}
          or path.parent == PKG / "cpp_interface" and path.stem in {"_native_result_stage", "result_evaluation"}):
        label, binding = "independent result", "result_evaluation"
        operations = {"", "query_result", "METRICS", "APPLICABILITY", "PHYSICAL_BALANCE", "QUALIFICATION"}
    elif path.is_relative_to(PKG / "cpp_interface"):
        label, binding, operations = "native binding", "cpp_interface", set()
    else:
        return
    host = not path.is_relative_to(PKG / "cpp_interface")
    if host:
        modules, types = set(), set()
    else:
        modules, types = _STAGE_DTO_MODULES, _STAGE_DTO_TYPES
        if path == PKG / "cpp_interface/preparation_host.py":
            # The shared solver input packer checks the type of a saved ModelRef.
            modules = {name for name in modules if not name.endswith(".model_refs")}
            types = types - {"ModelRef"}
    for node in ast.walk(tree):
        targets = _policy_targets(node, package)
        if (((not host and binding != "native_preparation")
             or binding in {"full_2d_stage", "full_3d_stage", "solver_api"}
             or (host and binding in {"quick_design", "quick_preparation", "sizing"}))
                and isinstance(node, ast.ImportFrom) and node.names[0].name == "*"):
            targets.append(targets[0] + ".*")
        forbidden = next((name for name in targets
                          if _invalid_stage_target(host, name, binding, operations)), None)
        if forbidden:
            yield f"{path.relative_to(REPO)}:{node.lineno}: {label} boundary -> {forbidden}"
    references = _StageImportAudit(host, package, binding, operations, modules, types)
    references.scope(tree.body, references.aliases)
    for line, target in references.violations:
        yield f"{path.relative_to(REPO)}:{line}: {label} boundary -> {target}"


def owner_modules(owner: str) -> dict[str, Path]:
    return {'.'.join(('tm1', *path.relative_to(PKG).with_suffix('').parts)).removesuffix('.__init__'): path
            for path in PKG.rglob('*.py') if unit_of(path) == owner}


# Non-empty core layer owners whose modules must have no intra-owner import cycle.
CYCLE_OWNERS = tuple(sorted(owner for owner in LAYERS if owner_modules(owner)))


def check_cycles(modules: dict[str, Path]) -> None:
    """Raise CycleError when the modules import each other in a cycle.

    args[1] is the cycle path in import order: each module imports the next one.
    """
    # Each module maps to its importers, so that TopologicalSorter reports the path in import order.
    graph: dict[str, set[str]] = {module: set() for module in modules}
    for module, path in modules.items():
        package = module if path.name == '__init__.py' else module.rsplit('.', 1)[0]
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            for target in import_targets(node, package):
                if target in modules:
                    graph[target].add(module)
    TopologicalSorter(graph).prepare()


# Allowed Qt owners under python/: GUI packages and offscreen GUI smoke tools.
_QT_PACKAGES = frozenset({"PySide6", "PyQt6", "qtpy", "shiboken6"})
_QT_GUI_UNITS = frozenset({"ui", "controllers", "main"})
_SMOKE_BOOT = Path("development/runs/_smoke_boot.py")
_SMOKES_DIR = Path("development/runs/smokes")
_QAPP_ALLOWED_FILES = frozenset({Path("applications/gui/main.py"), _SMOKE_BOOT})
_NATIVE_EXTENSIONS = frozenset({"_tm1_geometry", "_tm1_preparation", "_tm1_solver", "_tm1_result"})
_DTO_CONSTRUCTOR_OWNERS = {
    "CaseData": ("preprocess", Path("file_io/case_io.py"), Path("data_types/case_data.py")),
    "FieldResult": ("solvers", Path("file_io/result_io.py"), Path("data_types/field_result.py")),
    "PerformanceResult": ("postprocess", Path("file_io/metrics_io.py"), Path("data_types/performance_result.py")),
}
_DTO_SOURCE_MODULES = {
    "CaseData": frozenset({"tm1.data_types", "tm1.data_types.case_data", "data_types", "data_types.case_data"}),
    "FieldResult": frozenset({"tm1.data_types", "tm1.data_types.field_result", "data_types", "data_types.field_result"}),
    "PerformanceResult": frozenset({
        "tm1.data_types", "tm1.data_types.performance_result", "data_types", "data_types.performance_result",
    }),
}
_CHECKSUM_CALLS = frozenset({"zlib.crc32", "zlib.adler32", "binascii.crc32"})
_LOADER_FUNCS = frozenset({"importlib.import_module", "importlib.util.spec_from_file_location"})
# Tests allowed to import hashlib because they verify build or protocol SHA-256 contracts.
HASH_TEST_ALLOWLIST = frozenset({"tests/python/worker/test_queries.py"})


def _dotted_name(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _loader_target_name(node: ast.Call) -> str | None:
    """Return the literal module name passed positionally or via name= to a dynamic loader."""
    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        return node.args[0].value
    for kw in node.keywords:
        if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return kw.value.value
    return None


def _bind_import(node: ast.AST, package: str, aliases: dict[str, set[str]]) -> None:
    if isinstance(node, ast.Import):
        for item in node.names:
            if item.asname:
                aliases[item.asname].add(item.name)
            else:
                root = item.name.partition(".")[0]
                aliases[root].add(root)
    elif isinstance(node, ast.ImportFrom):
        module = node.module or ""
        if node.level:
            module = resolve_name("." * node.level + module, package)
        for item in node.names:
            if item.name == "*":
                continue
            target = f"{module}.{item.name}" if module else item.name
            aliases[item.asname or item.name].add(target)


def _resolve_dotted(dotted: str, aliases: dict[str, set[str]]) -> set[str]:
    head, sep, tail = dotted.partition(".")
    bases = aliases.get(head)
    if not bases:
        return {dotted}
    return {f"{base}.{tail}" if sep else base for base in bases}


def _def_header_exprs(node: ast.AST) -> list[ast.AST]:
    """Return header expressions of a def or class evaluated in the enclosing scope."""
    exprs: list[ast.AST] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        exprs.extend(node.decorator_list)
        exprs.extend(node.args.defaults)
        exprs.extend(d for d in node.args.kw_defaults if d is not None)
        if node.returns is not None:
            exprs.append(node.returns)
        all_args = (
            *node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
            node.args.vararg, node.args.kwarg,
        )
        exprs.extend(a.annotation for a in all_args if a is not None and a.annotation is not None)
    elif isinstance(node, ast.ClassDef):
        exprs.extend(node.decorator_list)
        exprs.extend(node.bases)
        exprs.extend(kw.value for kw in node.keywords)
    return exprs


def _iter_scope_nodes(stmts: list[ast.AST]):
    """Yield AST nodes in one scope, scanning nested def/class headers without entering their bodies."""
    stack: list[ast.AST] = []
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stack.extend(_def_header_exprs(stmt))
        else:
            stack.append(stmt)
    while stack:
        node = stack.pop()
        yield node
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                stack.extend(_def_header_exprs(child))
            else:
                stack.append(child)


def _collect_scopes(
    tree: ast.AST, package: str,
) -> list[tuple[str, list[ast.AST], dict[str, set[str]]]]:
    """Return (label, stmts, scope_aliases) for module and every nested function or class."""
    scopes: list[tuple[str, list[ast.AST], dict[str, set[str]]]] = []

    def visit_scope(
        label: str,
        stmts: list[ast.AST],
        parent_aliases: dict[str, set[str]],
        shadowed: set[str],
    ) -> None:
        local = defaultdict(set, {k: set(v) for k, v in parent_aliases.items() if k not in shadowed})
        # Collect imports directly inside this scope (excluding nested def/class bodies).
        for node in _iter_scope_nodes(stmts):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                _bind_import(node, package, local)
        scopes.append((label, stmts, local))
        # Descend into every nested def/class anywhere inside compound statements.
        stack = list(stmts)
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args
                params = {
                    a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
                    if a is not None
                }
                visit_scope(f"{node.name}()", node.body, local, params)
            elif isinstance(node, ast.ClassDef):
                visit_scope(node.name, node.body, local, set())
            else:
                for child in ast.iter_child_nodes(node):
                    stack.append(child)

    if isinstance(tree, ast.Module):
        visit_scope("module", tree.body, {}, set())
    return scopes


_MAIN_THREAD_GC_INSTALL = frozenset({
    "tm1.applications.gui.controllers.main_thread_gc.install",
    "applications.gui.controllers.main_thread_gc.install",
})
_WINDOWS_CTYPES_APIS = frozenset({"ctypes.WinError", "ctypes.WinDLL", "ctypes.windll"})


def _is_qapp_call(node: ast.Call, aliases: dict[str, set[str]]) -> bool:
    dotted = _dotted_name(node.func)
    if not dotted:
        return False
    return any(
        t.split(".")[0] in _QT_PACKAGES and t.split(".")[-1] == "QApplication"
        for t in _resolve_dotted(dotted, aliases)
    )


def _is_qapp_instance_call(node: ast.AST, aliases: dict[str, set[str]]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    dotted = _dotted_name(node.func)
    if not dotted:
        return False
    return any(
        t.split(".")[0] in _QT_PACKAGES and t.endswith(".QApplication.instance")
        for t in _resolve_dotted(dotted, aliases)
    )


_SUBPROCESS_LAUNCHERS = frozenset({
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_call",
    "subprocess.check_output",
})


def _target_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _dotted_name(node)
    return None


def _target_contains(target: ast.AST, target_key: str) -> bool:
    if _target_key(target) == target_key:
        return True
    if isinstance(target, (ast.Tuple, ast.List)):
        return any(_target_contains(elt, target_key) for elt in target.elts)
    if isinstance(target, ast.Starred):
        return _target_contains(target.value, target_key)
    return False


def _expr_launches_self(expr: ast.AST, stem: str, var_exprs: dict[str, list[ast.AST]],
                        seen: set[str] | None = None) -> bool:
    """Return True if a subprocess command expression references this module directly."""
    if seen is None:
        seen = set()
    for node in ast.walk(expr):
        if isinstance(node, ast.Name):
            if node.id in {"__name__", "__file__"}:
                return True
            if node.id not in seen and node.id in var_exprs:
                seen.add(node.id)
                if any(_expr_launches_self(val, stem, var_exprs, seen) for val in var_exprs[node.id]):
                    return True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and stem in node.value:
            return True
    return False


def _is_subprocess_capable_test(
    py: Path,
    tree: ast.AST,
    scopes: list[tuple[str, list[ast.AST], dict[str, set[str]]]],
) -> bool:
    """Return True if a test module can execute outside the pytest session process."""
    name = py.name
    if not (name.startswith("test_") or (name.startswith("gui_") and name.endswith("_support.py"))):
        return True
    stem = py.stem

    # Collect simple variable assignments so command variables passed to subprocess calls resolve.
    var_exprs: dict[str, list[ast.AST]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    var_exprs.setdefault(target.id, []).append(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            var_exprs.setdefault(node.target.id, []).append(node.value)

    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test = node.test
            if (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
                    and test.left.id == "__name__" and len(test.comparators) == 1
                    and isinstance(test.comparators[0], ast.Constant)
                    and test.comparators[0].value == "__main__"):
                return True

    for _, stmts, aliases in scopes:
        for node in _iter_scope_nodes(stmts):
            if not isinstance(node, ast.Call):
                continue
            dotted = _dotted_name(node.func)
            if not dotted:
                continue
            resolved = _resolve_dotted(dotted, aliases)
            is_launcher = bool(resolved & _SUBPROCESS_LAUNCHERS) or dotted.endswith(".start")
            if not is_launcher:
                continue
            cmd_exprs: list[ast.AST] = []
            if node.args:
                cmd_exprs.append(node.args[0])
                if dotted.endswith(".start") and len(node.args) >= 2:
                    cmd_exprs.append(node.args[1])
            for kw in node.keywords:
                if kw.arg == "args":
                    cmd_exprs.append(kw.value)
            if any(_expr_launches_self(expr, stem, var_exprs) for expr in cmd_exprs):
                return True
    return False


def _is_main_thread_gc_install(stmt: ast.AST, target_key: str, aliases: dict[str, set[str]]) -> bool:
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        return False
    call = stmt.value
    dotted = _dotted_name(call.func)
    if not dotted or not (_resolve_dotted(dotted, aliases) & _MAIN_THREAD_GC_INSTALL):
        return False
    if call.args and _target_key(call.args[0]) == target_key:
        return True
    return any(_target_key(kw.value) == target_key for kw in call.keywords)


def _stmt_writes_target(stmt: ast.AST, target_key: str) -> bool:
    """Return True if stmt overwrites or deletes target_key (including unpacked targets)."""
    if isinstance(stmt, ast.Assign):
        if any(_target_contains(t, target_key) for t in stmt.targets):
            return True
    elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
        if _target_contains(stmt.target, target_key):
            return True
    elif isinstance(stmt, ast.Delete):
        if any(_target_contains(t, target_key) for t in stmt.targets):
            return True
    elif isinstance(stmt, (ast.For, ast.AsyncFor)):
        if _target_contains(stmt.target, target_key):
            return True
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        if any(item.optional_vars is not None and _target_contains(item.optional_vars, target_key)
               for item in stmt.items):
            return True
    for node in ast.walk(stmt):
        if isinstance(node, ast.NamedExpr) and _target_contains(node.target, target_key):
            return True
    return False


def _stmt_qapp_calls(stmt: ast.AST, aliases: dict[str, set[str]]) -> list[tuple[ast.Call, bool, str | None]]:
    """Return (call_node, is_instance_or_fallback, assigned_key) for QApplication calls in stmt."""
    assigned_key: str | None = None
    expr_roots: list[ast.AST] = []
    if isinstance(stmt, ast.Assign):
        if len(stmt.targets) == 1:
            assigned_key = _target_key(stmt.targets[0])
        expr_roots.append(stmt.value)
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        assigned_key = _target_key(stmt.target)
        expr_roots.append(stmt.value)
    elif isinstance(stmt, ast.AugAssign):
        expr_roots.append(stmt.value)
    elif isinstance(stmt, ast.Expr):
        expr_roots.append(stmt.value)
    elif isinstance(stmt, ast.Return) and stmt.value is not None:
        expr_roots.append(stmt.value)
    elif isinstance(stmt, ast.Raise):
        if stmt.exc is not None:
            expr_roots.append(stmt.exc)
        if stmt.cause is not None:
            expr_roots.append(stmt.cause)
    elif isinstance(stmt, ast.Assert):
        expr_roots.append(stmt.test)
        if stmt.msg is not None:
            expr_roots.append(stmt.msg)
    elif isinstance(stmt, (ast.If, ast.While)):
        expr_roots.append(stmt.test)
    elif isinstance(stmt, (ast.For, ast.AsyncFor)):
        expr_roots.append(stmt.iter)
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        expr_roots.extend(item.context_expr for item in stmt.items)
    elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        expr_roots.extend(_def_header_exprs(stmt))
    else:
        return []

    found: list[tuple[ast.Call, bool, str | None]] = []

    def walk_expr(node: ast.AST, in_instance_or: bool, var_key: str | None) -> None:
        if isinstance(node, ast.NamedExpr):
            walk_expr(node.value, in_instance_or, _target_key(node.target))
            return
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            seen_instance = in_instance_or
            for value in node.values:
                walk_expr(value, seen_instance, var_key)
                if _is_qapp_instance_call(value, aliases):
                    seen_instance = True
            return
        if isinstance(node, ast.Call) and _is_qapp_call(node, aliases):
            found.append((node, in_instance_or, var_key))
            return
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                walk_expr(child, in_instance_or, None)

    for root in expr_roots:
        walk_expr(root, False, assigned_key)
    return found


def _test_qapp_violations(py: Path, rel_repo: str, tree: ast.AST,
                          scopes: list[tuple[str, list[ast.AST], dict[str, set[str]]]]) -> list[str]:
    """Enforce H1 main_thread_gc.install() for test QApplication() creation points."""
    if not py.is_relative_to(REPO / "tests/python") or rel_repo == "tests/python/conftest.py":
        return []
    subprocess_capable = _is_subprocess_capable_test(py, tree, scopes)
    violations: list[str] = []

    def scan_block(stmts: list[ast.AST], aliases: dict[str, set[str]]) -> None:
        for idx, stmt in enumerate(stmts):
            for call, is_instance_or, var_key in _stmt_qapp_calls(stmt, aliases):
                if is_instance_or and not subprocess_capable:
                    continue
                installed = False
                if var_key is not None:
                    for later in stmts[idx + 1:]:
                        if _is_main_thread_gc_install(later, var_key, aliases):
                            installed = True
                            break
                        if isinstance(later, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                            break
                        if _stmt_writes_target(later, var_key):
                            break
                if not installed:
                    violations.append(
                        f"{rel_repo}:{call.lineno}: QApplication() in test without "
                        "main_thread_gc.install() in same block (hazard H1)"
                    )
            if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                scan_block(stmt.body, aliases)
                scan_block(stmt.orelse, aliases)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                scan_block(stmt.body, aliases)
            elif isinstance(stmt, ast.Try):
                scan_block(stmt.body, aliases)
                for handler in stmt.handlers:
                    scan_block(handler.body, aliases)
                scan_block(stmt.orelse, aliases)
                scan_block(stmt.finalbody, aliases)

    for _, stmts, aliases in scopes:
        scan_block(stmts, aliases)
    return violations


def _const_str(node: ast.AST) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _eval_windows_predicate(node: ast.AST) -> str | None:
    """Classify explicit platform guards as 'win_only', 'non_win', or None."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _eval_windows_predicate(node.operand)
        if inner == "win_only":
            return "non_win"
        if inner == "non_win":
            return "win_only"
        return None
    if isinstance(node, ast.BoolOp):
        vals = [_eval_windows_predicate(v) for v in node.values]
        if isinstance(node.op, ast.And):
            if "win_only" in vals:
                return "win_only"
            if vals and all(v == "non_win" for v in vals):
                return "non_win"
            return None
        if isinstance(node.op, ast.Or):
            if "non_win" in vals:
                return "non_win"
            if vals and all(v == "win_only" for v in vals):
                return "win_only"
            return None
        return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if _dotted_name(node.func) == "sys.platform.startswith" and node.args:
            prefix = _const_str(node.args[0])
            if prefix and prefix.startswith("win"):
                return "win_only"
        return None
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        op = node.ops[0]
        left_dot, right_dot = _dotted_name(node.left), _dotted_name(node.comparators[0])
        left_str, right_str = _const_str(node.left), _const_str(node.comparators[0])
        if isinstance(op, (ast.Eq, ast.NotEq)):
            is_win_eq = (
                (left_dot == "sys.platform" and right_str == "win32")
                or (right_dot == "sys.platform" and left_str == "win32")
                or (left_dot == "os.name" and right_str == "nt")
                or (right_dot == "os.name" and left_str == "nt")
            )
            if is_win_eq:
                return "win_only" if isinstance(op, ast.Eq) else "non_win"
        elif isinstance(op, (ast.In, ast.NotIn)) and left_dot in {"sys.platform", "os.name"}:
            comp = node.comparators[0]
            if isinstance(comp, (ast.Tuple, ast.List, ast.Set)) and comp.elts:
                expected = "win32" if left_dot == "sys.platform" else "nt"
                vals = [_const_str(e) for e in comp.elts]
                if all(v == expected for v in vals):
                    return "win_only" if isinstance(op, ast.In) else "non_win"
    return None


def _is_windows_skip_decorator(decorator: ast.AST) -> bool:
    """Return True only when @pytest.mark.skipif(...) skips on non-Windows platforms."""
    if not isinstance(decorator, ast.Call):
        return False
    dotted = _dotted_name(decorator.func)
    if not dotted or not dotted.endswith("skipif"):
        return False
    cond = decorator.args[0] if decorator.args else next(
        (kw.value for kw in decorator.keywords if kw.arg == "condition"), None
    )
    return cond is not None and _eval_windows_predicate(cond) == "non_win"


def _body_always_skips_or_returns(stmts: list[ast.AST]) -> bool:
    for stmt in stmts:
        if isinstance(stmt, (ast.Return, ast.Raise)):
            return True
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            dotted = _dotted_name(stmt.value.func)
            if dotted and dotted.endswith(".skip"):
                return True
    return False


def _module_has_windows_pytestmark(tree: ast.Module) -> bool:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets):
                for node in ast.walk(stmt.value):
                    if _is_windows_skip_decorator(node):
                        return True
    return False


def _scan_windows_expr(
    expr: ast.AST,
    aliases: dict[str, set[str]],
    fn_names: set[str],
    is_guarded: bool,
    hits: list[tuple[int, str]],
    unguarded_calls: set[str],
    guarded_calls: set[str],
    seen_hits: set[tuple[int, str]] | None = None,
) -> None:
    """Scan an expression or statement honoring left-to-right short-circuit platform guards."""
    if seen_hits is None:
        seen_hits = set(hits)

    def walk(node: ast.AST, cur_guarded: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            branch_guarded = cur_guarded
            trigger = "win_only" if isinstance(node.op, ast.And) else "non_win"
            for val in node.values:
                walk(val, branch_guarded)
                if _eval_windows_predicate(val) == trigger:
                    branch_guarded = True
            return
        if isinstance(node, ast.IfExp):
            walk(node.test, cur_guarded)
            pred = _eval_windows_predicate(node.test)
            walk(node.body, True if pred == "win_only" else cur_guarded)
            walk(node.orelse, True if pred == "non_win" else cur_guarded)
            return
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in fn_names:
                (guarded_calls if cur_guarded else unguarded_calls).add(node.func.id)
            if not cur_guarded:
                dotted = _dotted_name(node.func)
                if dotted:
                    hit = next((t for t in _resolve_dotted(dotted, aliases) if t in _WINDOWS_CTYPES_APIS), None)
                    if hit and (node.lineno, hit) not in seen_hits:
                        seen_hits.add((node.lineno, hit))
                        hits.append((node.lineno, hit))
        elif isinstance(node, ast.Attribute) and not cur_guarded:
            dotted = _dotted_name(node)
            if dotted:
                hit = next(
                    ("ctypes.windll" for t in _resolve_dotted(dotted, aliases)
                     if t == "ctypes.windll" or t.startswith("ctypes.windll.")),
                    None,
                )
                if hit and (node.lineno, hit) not in seen_hits:
                    seen_hits.add((node.lineno, hit))
                    hits.append((node.lineno, hit))
        for child in ast.iter_child_nodes(node):
            walk(child, cur_guarded)

    walk(expr, is_guarded)


def _scan_windows_block(
    stmts: list[ast.AST],
    aliases: dict[str, set[str]],
    fn_names: set[str],
    stmts_aliases: dict[int, dict[str, set[str]]],
    *,
    guarded: bool = False,
    scan_nested_defs: bool = False,
) -> tuple[list[tuple[int, str]], set[str], set[str]]:
    """Scan stmts for unguarded Windows API hits and guarded/unguarded helper calls."""
    hits: list[tuple[int, str]] = []
    unguarded_calls: set[str] = set()
    guarded_calls: set[str] = set()
    nested_defs: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, bool]] = []

    local_fn_names: set[str] = set()
    if scan_nested_defs:
        def _collect_local_names(block: list[ast.AST]) -> None:
            for s in block:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    local_fn_names.add(s.name)
                elif isinstance(s, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                    _collect_local_names(s.body)
                    _collect_local_names(s.orelse)
                elif isinstance(s, (ast.With, ast.AsyncWith)):
                    _collect_local_names(s.body)
                elif isinstance(s, ast.Try):
                    _collect_local_names(s.body)
                    for h in s.handlers:
                        _collect_local_names(h.body)
                    _collect_local_names(s.orelse)
                    _collect_local_names(s.finalbody)
        _collect_local_names(stmts)
    tracked_names = fn_names | local_fn_names

    def walk_block(block: list[ast.AST], cur_aliases: dict[str, set[str]], is_guarded: bool, allow_nested: bool) -> None:
        block_guarded = is_guarded
        for stmt in block:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for header_expr in _def_header_exprs(stmt):
                    _scan_windows_expr(
                        header_expr, cur_aliases, tracked_names, block_guarded,
                        hits, unguarded_calls, guarded_calls,
                    )
                if allow_nested:
                    nested_defs.append((stmt, block_guarded))
                continue
            if isinstance(stmt, ast.ClassDef):
                for header_expr in _def_header_exprs(stmt):
                    _scan_windows_expr(
                        header_expr, cur_aliases, tracked_names, block_guarded,
                        hits, unguarded_calls, guarded_calls,
                    )
                # Class bodies execute in their own local namespace (including class-local imports).
                cls_aliases = stmts_aliases.get(id(stmt.body), cur_aliases)
                walk_block(stmt.body, cls_aliases, block_guarded, allow_nested=False)
                continue
            if isinstance(stmt, ast.If):
                _scan_windows_expr(
                    stmt.test, cur_aliases, tracked_names, block_guarded,
                    hits, unguarded_calls, guarded_calls,
                )
                pred = _eval_windows_predicate(stmt.test)
                if pred == "win_only":
                    walk_block(stmt.body, cur_aliases, True, allow_nested)
                    walk_block(stmt.orelse, cur_aliases, block_guarded, allow_nested)
                elif pred == "non_win":
                    walk_block(stmt.body, cur_aliases, block_guarded, allow_nested)
                    walk_block(stmt.orelse, cur_aliases, True, allow_nested)
                    if _body_always_skips_or_returns(stmt.body):
                        block_guarded = True
                else:
                    walk_block(stmt.body, cur_aliases, block_guarded, allow_nested)
                    walk_block(stmt.orelse, cur_aliases, block_guarded, allow_nested)
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                _scan_windows_expr(
                    stmt.test if isinstance(stmt, ast.While) else stmt.iter,
                    cur_aliases, tracked_names, block_guarded,
                    hits, unguarded_calls, guarded_calls,
                )
                walk_block(stmt.body, cur_aliases, block_guarded, allow_nested)
                walk_block(stmt.orelse, cur_aliases, block_guarded, allow_nested)
                continue
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _scan_windows_expr(
                        item.context_expr, cur_aliases, tracked_names, block_guarded,
                        hits, unguarded_calls, guarded_calls,
                    )
                walk_block(stmt.body, cur_aliases, block_guarded, allow_nested)
                continue
            if isinstance(stmt, ast.Try):
                walk_block(stmt.body, cur_aliases, block_guarded, allow_nested)
                for handler in stmt.handlers:
                    walk_block(handler.body, cur_aliases, block_guarded, allow_nested)
                walk_block(stmt.orelse, cur_aliases, block_guarded, allow_nested)
                walk_block(stmt.finalbody, cur_aliases, block_guarded, allow_nested)
                continue
            _scan_windows_expr(stmt, cur_aliases, tracked_names, block_guarded, hits, unguarded_calls, guarded_calls)

    walk_block(stmts, aliases, guarded, allow_nested=scan_nested_defs)

    # Analyze nested function bodies relative to their actual call sites in this function.
    if nested_defs:
        nested_info: dict[str, tuple[list[tuple[int, str]], set[str], set[str]]] = {}
        for fn, def_guarded in nested_defs:
            fn_aliases = stmts_aliases.get(id(fn.body), aliases)
            f_hits, f_u, f_g = _scan_windows_block(
                fn.body, fn_aliases, tracked_names, stmts_aliases,
                guarded=def_guarded, scan_nested_defs=True,
            )
            prev_h, prev_u, prev_g = nested_info.get(fn.name, ([], set(), set()))
            nested_info[fn.name] = (prev_h + f_hits, prev_u | f_u, prev_g | f_g)

        # Propagate guarded and unguarded calls across nested helpers.
        local_guarded = set(guarded_calls & local_fn_names)
        stack = list(local_guarded)
        while stack:
            curr = stack.pop()
            _, f_u, f_g = nested_info.get(curr, ([], set(), set()))
            guarded_calls.update((f_u | f_g) & fn_names)
            for callee in (f_u | f_g) & local_fn_names:
                if callee not in local_guarded:
                    local_guarded.add(callee)
                    stack.append(callee)

        local_unguarded = set(unguarded_calls & local_fn_names)
        stack = list(local_unguarded)
        while stack:
            curr = stack.pop()
            _, f_u, f_g = nested_info.get(curr, ([], set(), set()))
            unguarded_calls.update(f_u & fn_names)
            guarded_calls.update(f_g & fn_names)
            for callee in f_u & local_fn_names:
                if callee not in local_unguarded:
                    local_unguarded.add(callee)
                    stack.append(callee)
            for callee in f_g & local_fn_names:
                if callee not in local_guarded:
                    local_guarded.add(callee)
                    _, sub_u, sub_g = nested_info.get(callee, ([], set(), set()))
                    guarded_calls.update((sub_u | sub_g) & fn_names)

        for name, (f_hits, _, _) in nested_info.items():
            if not f_hits:
                continue
            if name in local_unguarded or name not in local_guarded:
                hits.extend(f_hits)

    return hits, unguarded_calls & fn_names, guarded_calls & fn_names


def _test_windows_api_violations(rel_repo: str, tree: ast.AST,
                                 scopes: list[tuple[str, list[ast.AST], dict[str, set[str]]]]) -> list[str]:
    """Require directional sys.platform/os.name guards for Windows-only ctypes APIs in tests."""
    if not isinstance(tree, ast.Module):
        return []
    violations: list[str] = []
    module_skip = _module_has_windows_pytestmark(tree)
    stmts_aliases = {id(stmts): aliases for _, stmts, aliases in scopes}
    mod_aliases = stmts_aliases.get(id(tree.body), {})

    top_funcs = {
        stmt.name: stmt for stmt in tree.body
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    fn_names = set(top_funcs)

    # 1. Top-level import-time expressions, def headers, and class bodies (pytestmark does not guard these).
    top_hits, top_unguarded_calls, top_guarded_calls = _scan_windows_block(
        tree.body, mod_aliases, fn_names, stmts_aliases, guarded=False, scan_nested_defs=False,
    )
    for lineno, api in top_hits:
        violations.append(
            f"{rel_repo}:{lineno}: top-level Windows-only API without enclosing sys.platform guard -> {api}"
        )

    # 2. Top-level functions: pytest skipif/pytestmark applies ONLY to collectable test_* entries.
    direct_hits: dict[str, list[tuple[int, str]]] = {}
    unguarded_edges: dict[str, set[str]] = {}
    all_edges: dict[str, set[str]] = {}
    guarded_callees: set[str] = set(top_guarded_calls)

    for name, fn in top_funcs.items():
        aliases = stmts_aliases.get(id(fn.body), mod_aliases)
        is_test_entry = name.startswith("test_")
        entry_guarded = is_test_entry and (
            module_skip or any(_is_windows_skip_decorator(d) for d in fn.decorator_list)
        )
        hits, u_calls, g_calls = _scan_windows_block(
            fn.body, aliases, fn_names, stmts_aliases, guarded=entry_guarded, scan_nested_defs=True,
        )
        direct_hits[name] = hits
        unguarded_edges[name] = u_calls
        all_edges[name] = u_calls | g_calls
        guarded_callees.update(g_calls)

    # 3. Class methods: collectable test_* methods inside Test* classes inherit class/module skipif.
    class_entries: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, list[tuple[int, str]], set[str]]] = []
    for stmt in tree.body:
        if not isinstance(stmt, ast.ClassDef):
            continue
        is_test_class = stmt.name.startswith("Test")
        cls_skip = is_test_class and any(_is_windows_skip_decorator(d) for d in stmt.decorator_list)
        cls_aliases = stmts_aliases.get(id(stmt.body), mod_aliases)
        for member in stmt.body:
            if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            is_test_method = is_test_class and member.name.startswith("test_")
            mem_guarded = is_test_method and (
                cls_skip or module_skip or any(_is_windows_skip_decorator(d) for d in member.decorator_list)
            )
            mem_aliases = stmts_aliases.get(id(member.body), cls_aliases)
            hits, u_calls, g_calls = _scan_windows_block(
                member.body, mem_aliases, fn_names, stmts_aliases, guarded=mem_guarded, scan_nested_defs=True,
            )
            guarded_callees.update(g_calls)
            if is_test_method or hits:
                class_entries.append((f"{stmt.name}.{member.name}", member, hits, u_calls))

    win_helpers = {name for name, hits in direct_hits.items() if hits}

    def reaches_win_helper(start: str) -> str | None:
        seen: set[str] = set()
        stack = [start]
        while stack:
            curr = stack.pop()
            if curr in seen:
                continue
            seen.add(curr)
            if curr in win_helpers:
                return curr
            stack.extend(unguarded_edges.get(curr, ()))
        return None

    # Top-level unguarded calls to Windows-only helpers.
    for name in sorted(top_unguarded_calls):
        hit_fn = reaches_win_helper(name)
        if hit_fn:
            lineno, api = direct_hits[hit_fn][0]
            violations.append(
                f"{rel_repo}:{lineno}: top-level call to Windows-only helper {name}() without sys.platform guard -> {api}"
            )

    # Top-level test_* entries.
    for name, fn in top_funcs.items():
        if not name.startswith("test_"):
            continue
        if direct_hits[name]:
            for lineno, api in direct_hits[name]:
                violations.append(
                    f"{rel_repo}:{lineno}: Windows-only API in {name}() without sys.platform guard -> {api}"
                )
        else:
            for callee in sorted(unguarded_edges[name]):
                hit_fn = reaches_win_helper(callee)
                if hit_fn:
                    lineno, api = direct_hits[hit_fn][0]
                    violations.append(
                        f"{rel_repo}:{fn.lineno}: {name}() calls Windows-only helper {callee}() "
                        f"without sys.platform guard -> {api} (line {lineno})"
                    )
                    break

    # Class test methods (and any unguarded class helper methods).
    for qualname, member, hits, u_calls in class_entries:
        if hits:
            for lineno, api in hits:
                violations.append(
                    f"{rel_repo}:{lineno}: Windows-only API in {qualname}() without sys.platform guard -> {api}"
                )
        else:
            for callee in sorted(u_calls):
                hit_fn = reaches_win_helper(callee)
                if hit_fn:
                    lineno, api = direct_hits[hit_fn][0]
                    violations.append(
                        f"{rel_repo}:{member.lineno}: {qualname}() calls Windows-only helper {callee}() "
                        f"without sys.platform guard -> {api} (line {lineno})"
                    )
                    break

    # Propagate guarded callers transitively down helper chains.
    stack = list(guarded_callees)
    while stack:
        curr = stack.pop()
        for callee in all_edges.get(curr, ()):
            if callee not in guarded_callees:
                guarded_callees.add(callee)
                stack.append(callee)

    # Flag helpers with unguarded Windows API hits that have no guarded caller in this module.
    for name in sorted(win_helpers):
        if not name.startswith("test_") and name not in guarded_callees:
            for lineno, api in direct_hits[name]:
                violations.append(
                    f"{rel_repo}:{lineno}: Windows-only API in helper {name}() without sys.platform guard -> {api}"
                )

    return violations


def _python_policy_violations(py: Path, tree: ast.AST, src_unit: str, package: str) -> list[str]:
    """Check Qt, smoke-tool, stage-DTO, extension-loader, GC, GUI-temperature, and test policy rules."""
    rel_repo = py.relative_to(REPO).as_posix()
    violations: list[str] = []
    scopes = _collect_scopes(tree, package)

    if py.is_relative_to(REPO / "tests"):
        if rel_repo not in HASH_TEST_ALLOWLIST:
            for _, stmts, aliases in scopes:
                for node in _iter_scope_nodes(stmts):
                    for name in import_targets(node, package):
                        if name == "hashlib" or name.startswith("hashlib."):
                            violations.append(
                                f"{rel_repo}:{node.lineno}: hash/digest/checksum test import -> {name} "
                                "(AGENTS.md forbids hash-based tests; add SHA-256 contract tests to HASH_TEST_ALLOWLIST)"
                            )
                            break
                    if not isinstance(node, ast.Call):
                        continue
                    dotted = _dotted_name(node.func)
                    if not dotted:
                        continue
                    resolved = _resolve_dotted(dotted, aliases)
                    checksum_hit = next((target for target in resolved if target in _CHECKSUM_CALLS), None)
                    if checksum_hit:
                        violations.append(
                            f"{rel_repo}:{node.lineno}: hash/digest/checksum test call -> {checksum_hit}"
                        )
                    if resolved & _LOADER_FUNCS:
                        arg = _loader_target_name(node)
                        if arg and (arg == "hashlib" or arg.startswith("hashlib.")):
                            violations.append(
                                f"{rel_repo}:{node.lineno}: hash/digest/checksum dynamic import -> {arg}"
                            )
        violations.extend(_test_qapp_violations(py, rel_repo, tree, scopes))
        violations.extend(_test_windows_api_violations(rel_repo, tree, scopes))
        return violations

    if not py.is_relative_to(PKG):
        return violations

    rel_pkg = py.relative_to(PKG)
    in_gui = src_unit in _QT_GUI_UNITS
    in_smokes = rel_pkg == _SMOKE_BOOT or rel_pkg.is_relative_to(_SMOKES_DIR)
    in_extensions = rel_pkg == Path("cpp_interface/extensions.py")
    in_main_thread_gc = rel_pkg == Path("applications/gui/controllers/main_thread_gc.py")

    for scope_name, stmts, aliases in scopes:
        for node in _iter_scope_nodes(stmts):
            names = import_targets(node, package)
            for name in names:
                parts = name.split(".")
                if parts[0] in _QT_PACKAGES and not (in_gui or in_smokes):
                    violations.append(
                        f"{rel_repo}:{node.lineno}: Qt import outside GUI/smokes -> {name}"
                    )
                if not in_smokes and (
                    name in {"tm1.development.runs._smoke_boot", "tm1.development.runs.smokes"}
                    or name.startswith("tm1.development.runs._smoke_boot.")
                    or name.startswith("tm1.development.runs.smokes.")
                ):
                    violations.append(
                        f"{rel_repo}:{node.lineno}: smoke-tool import outside smokes/tests -> {name}"
                    )
                if not in_extensions and _NATIVE_EXTENSIONS.intersection(parts):
                    violations.append(
                        f"{rel_repo}:{node.lineno}: direct native extension import outside extensions.py -> {name}"
                    )
                if in_gui and parts[-1] == "CELSIUS_ZERO_K":
                    violations.append(
                        f"{rel_repo}:{node.lineno}: GUI imports CELSIUS_ZERO_K; use tm1.data_types.validator helpers"
                    )

            if in_gui and isinstance(node, ast.Attribute) and node.attr == "CELSIUS_ZERO_K":
                violations.append(
                    f"{rel_repo}:{node.lineno}: GUI reads CELSIUS_ZERO_K; use tm1.data_types.validator helpers"
                )

            if in_gui and isinstance(node, ast.Constant) and node.value in (273.15, "273.15"):
                violations.append(
                    f"{rel_repo}:{node.lineno}: raw 273.15 temperature conversion in GUI; "
                    "use tm1.data_types.validator helpers"
                )

            if not isinstance(node, ast.Call):
                continue

            dotted = _dotted_name(node.func)
            if not dotted:
                continue
            resolved = _resolve_dotted(dotted, aliases)

            # Stage DTO construction boundary: match calls resolved to tm1.data_types DTOs only.
            for target in sorted(resolved):
                t_parts = target.split(".")
                dto_hit = None
                for idx, part in enumerate(t_parts):
                    if part in _DTO_CONSTRUCTOR_OWNERS:
                        prefix = ".".join(t_parts[:idx])
                        if prefix in _DTO_SOURCE_MODULES[part]:
                            dto_hit = part
                            break
                if dto_hit is not None:
                    owner_unit, io_path, def_path = _DTO_CONSTRUCTOR_OWNERS[dto_hit]
                    if not (src_unit == owner_unit or rel_pkg == io_path or rel_pkg == def_path):
                        violations.append(
                            f"{rel_repo}:{node.lineno}: stage DTO construction outside "
                            f"{owner_unit}/{io_path.as_posix()} -> {target}()"
                        )
                        break

            if not in_extensions and (resolved & _LOADER_FUNCS):
                target_mod = _loader_target_name(node)
                if target_mod and _NATIVE_EXTENSIONS.intersection(target_mod.split(".")):
                    violations.append(
                        f"{rel_repo}:{node.lineno}: native extension load outside extensions.py -> {target_mod}"
                    )

            if not in_main_thread_gc:
                gc_hit = next((t for t in resolved if t in {"gc.collect", "gc.enable"}), None)
                if gc_hit:
                    violations.append(
                        f"{rel_repo}:{node.lineno}: {gc_hit}() outside main_thread_gc.py (hazard H1)"
                    )

            if rel_pkg not in _QAPP_ALLOWED_FILES and _is_qapp_call(node, aliases):
                violations.append(
                    f"{rel_repo}:{node.lineno}: QApplication() outside allowed GUI entry points "
                    "(applications/gui/main.py, development/runs/_smoke_boot.py; hazard H1)"
                )

    return violations


def main() -> int:
    units = discover_units()
    edges: Counter[tuple[str, str]] = Counter()
    sanctioned: Counter[tuple[str, str]] = Counter()
    edge_files: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    parse_errors: list[str] = []
    violations: list[str] = []

    for py in sorted(source_paths()):
        src_unit = unit_of(py)
        try:
            tree = ast.parse(py.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError as exc:                          # pragma: no cover
            parse_errors.append(f"{py}: {exc}")
            continue
        package = ('.'.join(py.relative_to(PKG.parent).parts[:-1]) if src_unit == 'tests' and not py.is_relative_to(PKG)
                   else '.'.join(('tm1', *py.relative_to(PKG).parts[:-1])))
        violations.extend(_stage_boundary_violations(py, tree, package))
        violations.extend(_python_policy_violations(py, tree, src_unit, package))
        for node in ast.walk(tree):
            names = _policy_targets(node, package)
            if violation := _worker_boundary(py, src_unit, names):
                violations.append(violation)
            targets = {target_unit(name, units) for name in names}
            for dst in targets:
                if dst and dst != src_unit and dst in units:
                    edge = (src_unit, dst)
                    edges[edge] += 1
                    if edge in SANCTIONED:
                        sanctioned[edge] += 1
                    else:
                        edge_files[edge].add(py.relative_to(REPO).as_posix())

    for owner in CYCLE_OWNERS:
        try:
            check_cycles(owner_modules(owner))
        except CycleError as error:
            violations.append(f"import cycle in {owner}: {' -> '.join(error.args[1])}")

    core_edges = {e: n for e, n in edges.items()
                  if e[0] not in FREE and e[1] not in FREE}
    for (src, dst), n in sorted((edges - sanctioned).items()):
        if src in FREE:
            continue                                        # free consumers
        if dst in FREE:
            violations.append(
                f"{src} -> {dst} ({n}x): non-free unit imports a free tier "
                f"(files: {sorted(edge_files[(src, dst)])[:3]})")
        elif src in LAYERS and dst in LAYERS and LAYERS[src] < LAYERS[dst]:
            violations.append(
                f"{src} (L{LAYERS[src]}) -> {dst} (L{LAYERS[dst]}) ({n}x): "
                f"UPWARD import (files: {sorted(edge_files[(src, dst)])[:3]})")

    print(f"units discovered: {sorted(units)}")
    print(f"\n== core edge list (non-free -> non-free, {len(core_edges)} edges) ==")
    for (src, dst), n in sorted(core_edges.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {src:14s} -> {dst:14s} {n:4d}")
    print("\n== fan-in / fan-out (core units) ==")
    fan_in: Counter[str] = Counter(); fan_out: Counter[str] = Counter()
    for (src, dst), n in core_edges.items():
        fan_out[src] += n; fan_in[dst] += n
    for u in sorted(set(fan_in) | set(fan_out)):
        print(f"  {u:14s} in={fan_in[u]:4d}  out={fan_out[u]:4d}")
    print("\n== free-tier consumption (tests/validation/runs -> core, edges only) ==")
    for (src, dst), n in sorted(edges.items()):
        if src in FREE and dst not in FREE:
            print(f"  {src:14s} -> {dst:14s} {n:4d}")
    print(f"\n== SANCTIONED edges ({len(sanctioned)}) ==")
    for (src, dst), n in sorted(sanctioned.items()):
        print(f"  {src} -> {dst} ({n}x): {SANCTIONED[src, dst]}")
    print(f"\n== VIOLATIONS ({len(violations)}) ==")
    for v in violations:
        print(f"  {v}")
    if parse_errors:
        print(f"\n== parse errors ({len(parse_errors)}) ==")
        for e in parse_errors:
            print(f"  {e}")
    if "--fail-on-violations" in sys.argv and violations:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
