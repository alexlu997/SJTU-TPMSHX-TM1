"""Run the light pre-push check on the current commit and write its run record.

Usage (from the repository root, with the `.venv-path` interpreter):

    python -m engineering.scripts.pre_push_check [--base origin/main] [--head HEAD]

The check selects work from the paths that changed between the selection base
(the merge base of --base and --head) and --head. --head must be the clean,
checked-out commit. The check runs only light work: check_docs.py, the lock
check, pip check, ruff, check_types for darwin and win32, the import audit with
its cycle check, and the verified-light nodes of the changed test files and of
the mapped consumers. Other selected nodes stay "pending heavy". Changes that
only CI can verify stay "CI pending". The run record goes to
.cache/pre-push/<head>.txt. The Git pre-push hook calls this module with --hook.
"""
import argparse
import ast
from fnmatch import fnmatch
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
import tempfile
import time

import pytest

from engineering.scripts.ci_scope import select_scope

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / '.cache/pre-push'
HAZARDS = ROOT / 'docs/agent-hazards.md'
LOCKS = ('engineering/requirements/base.txt',
         'engineering/requirements/bo-windows.txt' if sys.platform == 'win32'
         else 'engineering/requirements/bo-macos.txt')
EVENTS = 'TM1_PRE_PUSH_EVENTS'
END = 'end of record'

UI = 'python/applications/gui/ui/'
IO = 'tests/python/test_io_actions.py::'
CLOSE = 'tests/python/test_workbench_navigation.py::test_window_close_cleans_both_volume_plotters_and_their_popups'
# Consumer map: changed path patterns -> light consumer nodes.
# Each node was checked: its call chain starts no native solve and no long-running subprocess.
# A short Git metadata query (provenance.repository_revision for export metadata) is permitted.
CONSUMERS = (
    ((UI + 'optimize_panel.py', UI + 'pareto_view.py', UI + 'design_peek.py', UI + 'volume_*.py',
      UI + 'result_export.py', UI + 'plot_3d_results.py', UI + 'panel_vis_3d.py', UI + 'vis3d_*.py'),
     (IO + 'test_continuous_field_preview_button_shows_and_exports_after_preset_load',
      IO + 'test_optimization_copy_uses_selected_result_tab_and_rejects_empty_field',
      IO + 'test_pareto_figure_copy_export_survives_field_result_then_clears_on_empty',
      IO + 'test_retained_pareto_export_does_not_take_new_compute_preset_name',
      IO + 'test_optimization_volume_copy_and_export_require_current_render')),
    ((UI + 'main_window.py', UI + 'workbench.py', UI + 'mixins/*.py', UI + 'panel_vis_3d.py',
      UI + 'plot_3d_results.py', UI + 'volume_*.py', UI + 'vis3d_*.py'),
     (CLOSE,)),
    (('python/cpp_interface/full_2d_stage.py', 'python/cpp_interface/_native_diagnostics.py',
      'python/model_configs/diagnostic_codes_v1.json'),
     ('tests/python/native_adapters/test_native_run_ownership.py::test_saved_error_uses_operation_registry',
      'tests/python/native_adapters/test_native_run_ownership.py::test_native_experiment_cause_chain_survives_pickle')),
    (('CLAUDE.md',),
     ('tests/python/engineering_tm1/test_repository_files.py::test_claude_md_imports_agents_only',)),
    (('tests/python/conftest.py', 'python/applications/gui/controllers/user_storage.py'),
     ('tests/python/test_user_storage.py',)),
    (('engineering/scripts/check_docs.py',),
     ('tests/python/engineering_tm1/test_check_docs.py',)),
    (('engineering/scripts/pre_push_check.py',),
     ('tests/python/engineering_tm1/test_ci_scope.py',)),
    (('engineering/scripts/pr_evidence.py',),
     ('tests/python/engineering_tm1/test_pr_evidence.py',)),
    (('python/development/runs/tools/audit_import_graph.py',),
     ('tests/python/architecture/test_three_module_imports.py',)),
)
# Verified-light test files (checked like the consumer nodes). Only these files and the
# consumer nodes run. Every other selected node is "pending heavy".
LIGHT_FILES = (
    'tests/python/architecture/test_three_module_imports.py',
    'tests/python/engineering_tm1/test_ci_scope.py',
    'tests/python/engineering_tm1/test_check_docs.py',
    'tests/python/engineering_tm1/test_pr_evidence.py',
    'tests/python/engineering_tm1/test_repository_files.py',
    'tests/python/test_user_storage.py',
)
VERIFIED = LIGHT_FILES + tuple(node for _, nodes in CONSUMERS for node in nodes)
HEAVY_DIRECTORIES = ('tests/python/native/', 'tests/python/integration_tm1/')
SHARD_LISTS = r'tests/python/(?:native/)?_ci_[^/]*\.txt'
SHARD_JOB = 'tests (...) step "Require complete coverage and platform reports"'
_ABSOLUTE = re.compile(r'(?<![\w.])(?:[A-Za-z]:)?[\\/][^\s\'":,)]*')
EXPVAL_PREFIXES = (
    'native/solver/',
    'native/preprocess/',
    'native/include/',
    'native/geometry/',
    'native/numerics/',
    'python/physical_models/',
    'python/model_configs/',
)
EXPVAL_HINT = 'EXPVAL pending (if behavior changes): Shanghai 2D 16/16, Shanghai 3D 16/16, water Nu'
DUAL_CROSS_MODEL_PATHS = frozenset({
    'AGENTS.md',
    'CLAUDE.md',
    'docs/collaboration.md',
    'docs/collaboration.zh-CN.md',
    'docs/agent-hazards.md',
    'engineering/scripts/ci_scope.py',
    'engineering/scripts/pre_push_check.py',
    'engineering/scripts/check_docs.py',
    'engineering/scripts/pr_evidence.py',
    'engineering/hooks/pre-push',
    'python/development/runs/tools/audit_import_graph.py',
    'python/development/runs/tools/check_locked_environment.py',
})
CROSS_MODEL_PREFIXES = (
    'native/',
    'python/solvers/',
    'python/preprocess/',
    'python/postprocess/',
    'python/data_types/',
    'python/file_io/',
    'python/cpp_interface/',
    'python/physical_models/',
    'python/model_configs/',
    'python/applications/protocol/',
    '.github/workflows/',
    'engineering/native_build/',
)
CROSS_MODEL_PATTERNS = ('engineering/scripts/build_*.py',)
DIRECT_IMPORTERS_HEADER = 'direct-importer tests (run all affected files):'
UNMAPPED_HEADER = 'changed modules without a mapped consumer (trace their importers):'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def changed_paths(base, head):
    # No rename detection: a rename gives the old and the new name, as in ci_scope.py.
    output = git('diff', '--name-only', '--no-renames', '-z', base, head, '--')
    return sorted(path for path in output.split('\0') if path)


def is_test_file(path):
    name = path.rsplit('/', 1)[-1]
    return path.startswith('tests/python/') and name.startswith('test_') and name.endswith('.py')


def matches(node, prefix):
    return node == prefix or node.startswith((prefix + '::', prefix + '['))


def select(paths, exists):
    """Return the changed test files, the mapped consumer nodes, the pending-heavy items, and the CI-pending items."""
    files, nodes, heavy, ci = [], [], [], []
    for path in paths:
        if re.fullmatch(SHARD_LISTS, path):
            # A removed or renamed shard list also needs the CI coverage check.
            ci.append((path, f'shard coverage needs CI reports; closed by {SHARD_JOB}'))
        elif not exists(path) or not is_test_file(path):
            continue
        elif path.startswith(HEAVY_DIRECTORIES):
            heavy.append((path, 'native or integration test directory'))
        else:
            files.append(path)
    for patterns, consumers in CONSUMERS:
        if any(fnmatch(path, pattern) for path in paths for pattern in patterns):
            nodes.extend(node for node in consumers if node not in nodes)
    return files, nodes, heavy, ci


def tree_paths(text):
    """Return the paths in a shard list that are absent from the HEAD tree."""
    entries = [line.split('::')[0].strip() for line in text.splitlines()]
    entries = [entry for entry in entries if entry and not entry.startswith('#')]
    present = set(git('ls-files', '--', *entries).splitlines()) if entries else set()
    return [entry for entry in entries if entry not in present]


def public(text):
    """Remove local absolute paths from a diagnostic."""
    return _ABSOLUTE.sub('<local path>', text.replace(str(ROOT) + os.sep, ''))


def hazard_rows(paths):
    rows = []
    for line in HAZARDS.read_text(encoding='utf-8').splitlines():
        cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
        if not re.fullmatch(r'H\d+', cells[0]):
            continue
        patterns = re.findall(r'`([^`]+)`', cells[1])
        if any(fnmatch(path, pattern) for path in paths for pattern in patterns):
            rows.append(line)
    return rows


def expval_hint(paths):
    """Return the advisory experimental-validation hint when solver or closure paths change."""
    if any(path.startswith(EXPVAL_PREFIXES) for path in paths):
        return EXPVAL_HINT
    return None


def review_tier_hint(paths):
    """Return an advisory review-tier suggestion (never 'none' and never a mandatory floor)."""
    if any(path in DUAL_CROSS_MODEL_PATHS for path in paths):
        return 'suggested dual-cross-model'
    if any(path.startswith(CROSS_MODEL_PREFIXES)
           or any(fnmatch(path, pattern) for pattern in CROSS_MODEL_PATTERNS)
           for path in paths):
        return 'suggested cross-model'
    return 'suggested same-model'


def check_native_lib_links(root=ROOT):
    """Reject symlinks or Windows directory junctions at native/lib or its immediate children."""
    lib_dir = Path(root) / 'native' / 'lib'
    # Check reparse links before exists() or iterdir() so junctions are never traversed.
    if lib_dir.is_symlink() or lib_dir.is_junction():
        return ['native/lib: symlink or directory junction is not allowed in worktree']
    if not lib_dir.exists() or not lib_dir.is_dir():
        return []
    errors = []
    for child in sorted(lib_dir.iterdir(), key=lambda p: p.name):
        if child.is_symlink() or child.is_junction():
            errors.append(f'native/lib/{child.name}: symlink or directory junction is not allowed in worktree')
    return errors


def _module_names_for_python_path(path):
    """Return (exact_names, package_prefixes) for a production path under python/."""
    if not (path.startswith('python/') and path.endswith('.py')):
        return set(), set()
    rel = path.removeprefix('python/').removesuffix('.py')
    is_pkg = rel == '__init__' or rel.endswith('/__init__')
    if rel == '__init__':
        return {'tm1'}, {'tm1'}
    if rel.endswith('/__init__'):
        rel = rel.removesuffix('/__init__')
    dotted = rel.replace('/', '.')
    names = {f'tm1.{dotted}', dotted}
    return names, (names if is_pkg else set())


def direct_importer_tests(paths, root=ROOT):
    """Return sorted relative paths of tests/python/**/test_*.py importing changed python/ modules."""
    exact_modules, pkg_prefixes = set(), set()
    for path in paths:
        exact, pkgs = _module_names_for_python_path(path)
        exact_modules.update(exact)
        pkg_prefixes.update(pkgs)
    if not exact_modules:
        return []

    from tm1.development.runs.tools.audit_import_graph import import_targets

    tests_root = Path(root) / 'tests' / 'python'
    if not tests_root.is_dir():
        return []
    found = []
    for py in sorted(tests_root.rglob('*.py')):
        if '__pycache__' in py.parts:
            continue
        rel = py.relative_to(root).as_posix()
        if not is_test_file(rel):
            continue
        try:
            tree = ast.parse(py.read_text(encoding='utf-8'), filename=str(py))
        except (OSError, SyntaxError):
            continue
        package = '.'.join(Path(rel).with_suffix('').parts[:-1])
        matched = False
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            try:
                targets = import_targets(node, package)
            except ValueError:
                continue
            for target in targets:
                if target in exact_modules or any(target == p or target.startswith(p + '.') for p in pkg_prefixes):
                    matched = True
                    break
            if matched:
                break
        if matched:
            found.append(rel)
    return sorted(found)


def _importer_status(rel_path, results, whole_files):
    """Report truthful run status for a direct-importer test file without marking partial node runs as whole-file pass."""
    matched = [(node, status) for node, (status, _) in results.items() if matches(node, rel_path)]
    if not matched:
        return 'not run'
    statuses = [status for _, status in matched]
    if any(status in {'failed', 'skipped', 'not collected'} for status in statuses):
        return 'failed'
    if any(status == 'pending heavy' for status in statuses):
        return 'pending heavy'
    if rel_path in whole_files:
        return 'passed'
    return f'partial ({len(matched)} mapped node(s) passed; run full file)'


class Run:
    def __init__(self, python):
        self.python = python
        self.commands = []
        # As in CI, a missing native library or caller fails the test and does not skip it.
        self.env = dict(os.environ, MPLCONFIGDIR=str(ROOT / '.cache/matplotlib'),
                        XDG_CACHE_HOME=str(ROOT / '.cache/xdg'), TPMSHX_REQUIRE_NATIVE_DEPS_TESTS='1')
        # Local pytest options must not change the required selection.
        self.env.pop('PYTEST_ADDOPTS', None)

    def __call__(self, *args, accept=(0,)):
        start = time.monotonic()
        code = subprocess.run([self.python, *args], cwd=ROOT, env=self.env).returncode
        self.commands.append((code in accept, round(time.monotonic() - start, 1), shlex.join(['python', *args])))
        return code in accept


def run_tests(run, files, nodes):
    """Run the verified-light nodes of the targets once. Return one result for each node."""
    # A mapped node in a changed test file runs once, with its file, and stays a required ID.
    targets = files + [node for node in nodes if node.split('::')[0] not in files]
    with tempfile.TemporaryDirectory(prefix='tm1-pre-push-') as directory:
        events = Path(directory) / 'events.jsonl'
        run.env[EVENTS] = str(events)
        # Exit code 5: every collected node was deselected (all pending heavy). Missing targets fail below.
        run('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '-p', 'engineering.scripts.pre_push_check',
            '-m', 'not slow and not heavy', *targets, accept=(0, 5))
        del run.env[EVENTS]
        records = [json.loads(line) for line in events.read_text(encoding='utf-8').splitlines()] \
            if events.exists() else []
    results = {}
    for record in records:
        node, kind = record['node'], record['kind']
        if kind == 'collected':
            continue
        if kind == 'deselected':
            results[node] = ('pending heavy', record['reason'])
        elif kind == 'error':
            results[node] = ('failed', 'collection error')
        elif record['outcome'] == 'failed':
            results[node] = ('failed', record['when'])
        elif record['outcome'] == 'skipped' and results.get(node, ('',))[0] != 'failed':
            results[node] = ('skipped', public(record['reason']))
        elif node not in results:
            results[node] = ('passed', '')
    for record in records:
        if record['kind'] == 'collected' and record['node'] not in results:
            results[record['node']] = ('not collected', 'collected, but no result')
    for target in files + nodes:
        if not any(matches(node, target) for node in results):
            results[target] = ('not collected', 'no test matches this node ID')
    return results


def check(base_ref, head_ref='HEAD'):
    head = git('rev-parse', head_ref)
    if head != git('rev-parse', 'HEAD') or git('status', '--porcelain'):
        sys.exit(f'pre-push check: check out {head_ref} in a clean worktree first '
                 '(no uncommitted or untracked changes).')
    base = git('merge-base', base_ref, head)
    start = time.monotonic()
    paths = changed_paths(base, head)
    tier = select_scope('pull_request', paths) if paths else 'docs'
    tier_hint = review_tier_hint(paths)
    expval = expval_hint(paths)
    importers = direct_importer_tests(paths, ROOT)
    python = (ROOT / '.venv-path').read_text(encoding='utf-8').splitlines()[0].strip()
    run = Run(python)
    run('engineering/scripts/check_docs.py', '--base', base, '--head', head)
    results, lock, unmapped, whole_files = {}, 'not checked', [], set()
    if tier != 'docs':
        lib_link_errors = check_native_lib_links(ROOT)
        run.commands.append((not lib_link_errors, 0.0, 'check native/lib for symlinks and junctions'))
        for error in lib_link_errors:
            print(f'pre-push check: {error}', file=sys.stderr)
        if not lib_link_errors:
            # The applicable lock is the one that the .venv-path environment matches.
            lock = next((name for name in LOCKS if subprocess.run(
                [python, '-m', 'tm1.development.runs.tools.check_locked_environment', name],
                cwd=ROOT, capture_output=True).returncode == 0), None)
            run.commands.append((lock is not None, 0.0, 'python -m tm1.development.runs.tools.'
                                 f'check_locked_environment {lock or " / ".join(LOCKS) + " (no match)"}'))
            # AGENTS.md section 3: a failed environment check stops the dependent work.
            if lock and run('-m', 'pip', 'check'):
                exists = set(git('ls-files').splitlines()).__contains__
                changed_python = [path for path in paths if path.endswith('.py') and exists(path)]
                if changed_python:
                    run('-m', 'ruff', 'check', *changed_python)
                run('-m', 'engineering.scripts.check_types', '--platform', 'darwin')
                run('-m', 'engineering.scripts.check_types', '--platform', 'win32')
                run('-m', 'tm1.development.runs.tools.audit_import_graph', '--fail-on-violations')
                files, nodes, heavy, ci = select(paths, exists)
                whole_files = set(files) | {node for node in nodes if '::' not in node}
                unmapped = [path for path in changed_python if not is_test_file(path) and not any(
                    fnmatch(path, pattern) for patterns, _ in CONSUMERS for pattern in patterns)]
                if files or nodes:
                    results.update(run_tests(run, files, nodes))
                results.update({path: ('pending heavy', reason) for path, reason in heavy})
                for path, reason in ci:
                    missing = tree_paths((ROOT / path).read_text(encoding='utf-8')) if exists(path) else []
                    results[path] = ('failed', f'missing paths: {missing}') if missing else ('CI pending', reason)
    counts = {}
    for result, _ in results.values():
        counts[result] = counts.get(result, 0) + 1
    passed = (all(ok for ok, _, _ in run.commands)
              and not {'failed', 'skipped', 'not collected'} & set(counts))
    seconds = round(time.monotonic() - start)
    summary = (f'Pre-push light check: {"pass" if passed else "FAIL"} at {head[:12]} '
               f'(selection base {base[:12]}, tier {tier}); '
               + (', '.join(f'{n} {result}' for result, n in sorted(counts.items())) or 'no test nodes')
               + f'; {seconds} s')
    version = subprocess.check_output([python, '-c', 'import platform; print(platform.python_version())'],
                                      text=True).strip()
    lines = [
        'TM1 pre-push light check (engineering/scripts/pre_push_check.py)',
        f'base ref: {base_ref}', f'selection base: {base}', f'head: {head}', 'tree: clean',
        f'platform: {sys.platform} {platform.machine()}', f'python: {version}', f'lock: {lock}',
        'native extension variables: ' + (', '.join(sorted(k for k in os.environ if re.fullmatch(r'TPMSHX_\w*EXTENSION', k)))
                                          or 'none (package library directory)'),
        'test bridge library variables: ' + (', '.join(sorted(k for k in os.environ
                                                              if re.fullmatch(r'TPMSHX_\w*LIBRARY', k)
                                                              and k != 'TPMSHX_COOLPROP_LIBRARY'))
                                             or 'none (default build directory)'),
        f'tier: {tier}', f'review_tier_hint: {tier_hint}', f'expval_hint: {expval or "none"}',
        f'verdict: {"pass" if passed else "fail"}', f'summary: {summary}', '', 'commands:',
        *[f'  {"passed" if ok else "failed"}\t{seconds_} s\t{text}' for ok, seconds_, text in run.commands],
        '', 'nodes:',
        *[f'  {result}\t{node}' + (f'\t{reason}' if reason else '') for node, (result, reason) in sorted(results.items())],
        '', UNMAPPED_HEADER, *[f'  {path}' for path in unmapped],
        '', DIRECT_IMPORTERS_HEADER, *[f'  {_importer_status(path, results, whole_files)}\t{path}' for path in importers],
        '', END,
    ]
    RECORDS.mkdir(parents=True, exist_ok=True)
    # Write a complete record in one file replacement.
    partial = RECORDS / f'{head}.{os.getpid()}.partial'
    partial.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    os.replace(partial, RECORDS / f'{head}.txt')
    rows = hazard_rows(paths)
    print('\n'.join(lines[lines.index('commands:'):lines.index('nodes:')]))
    print('nodes other than passed:', *[f'  {result}\t{node}\t{reason}' for node, (result, reason)
                                        in sorted(results.items()) if result != 'passed'], sep='\n')
    print('\n'.join(lines[lines.index(UNMAPPED_HEADER):-2]))
    print(f'\nreview_tier_hint: {tier_hint}')
    if expval:
        print(expval)
    if rows:
        print('\nOpen hazards for the changed paths (docs/agent-hazards.md):', *rows, sep='\n')
    print(f'\n{summary}\nRun record: .cache/pre-push/{head}.txt')
    return passed


def record_matches(head, base):
    """Accept only a complete, passing record for this head and selection base."""
    record = RECORDS / f'{head}.txt'
    if not record.exists():
        return False
    lines = record.read_text(encoding='utf-8').splitlines()
    required_headers = ('commands:', 'nodes:', UNMAPPED_HEADER, DIRECT_IMPORTERS_HEADER)
    if lines[-1:] != [END] or any(header not in lines for header in required_headers):
        return False
    cmd_idx = lines.index('commands:')
    nodes_idx = lines.index('nodes:')
    unmapped_idx = lines.index(UNMAPPED_HEADER)
    importers_idx = lines.index(DIRECT_IMPORTERS_HEADER)
    if not (cmd_idx < nodes_idx < unmapped_idx < importers_idx < len(lines) - 1):
        return False
    fields = dict(line.split(': ', 1) for line in lines[1:lines.index('')])
    commands = lines[cmd_idx + 1:nodes_idx - 1]
    nodes = lines[nodes_idx + 1:unmapped_idx - 1]
    return (fields.get('head') == head and fields.get('selection base') == base
            and fields.get('tree') == 'clean' and fields.get('verdict') == 'pass'
            and bool(commands)
            and all(line.startswith('  passed\t') for line in commands)
            and all(line.split('\t')[0].strip() in {'passed', 'pending heavy', 'CI pending'} for line in nodes))


def hook():
    """Check each pushed branch. Git gives '<local ref> <local sha> <remote ref> <remote sha>' lines."""
    for line in sys.stdin.read().splitlines():
        _, local_sha, remote_ref = line.split()[:3]
        # Classify by the destination ref: tags are not checked; an all-zero source SHA is a deletion.
        if not remote_ref.startswith('refs/heads/') or not local_sha.strip('0'):
            continue
        base = git('merge-base', 'origin/main', local_sha)
        if record_matches(local_sha, base):
            print(f'pre-push: run record for {local_sha[:12]} passed.')
            continue
        if git('rev-parse', 'HEAD') != local_sha or git('status', '--porcelain'):
            sys.exit(f'pre-push: no passing run record for {remote_ref} at {local_sha[:12]}. '
                     'In a clean worktree at that commit, run: '
                     'python -m engineering.scripts.pre_push_check')
        if not check('origin/main'):
            sys.exit('pre-push: the light check failed. See the run record above.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', default='origin/main', help='base ref; the selection base is its merge base with --head')
    parser.add_argument('--head', default='HEAD', help='the commit to check; it must be the clean, checked-out commit')
    parser.add_argument('--hook', action='store_true', help='read the refs that Git gives to the pre-push hook')
    args = parser.parse_args()
    if args.hook:
        hook()
    elif not check(args.base, args.head):
        sys.exit(1)


# pytest plugin hooks: the check loads this module with -p and reads the events.
def _event(**record):
    with open(os.environ[EVENTS], 'a', encoding='utf-8') as events:
        events.write(json.dumps(record) + '\n')


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    if EVENTS in os.environ:
        other = [item for item in items if not any(matches(item.nodeid, node) for node in VERIFIED)]
        if other:
            items[:] = [item for item in items if item not in other]
            for item in other:
                _event(kind='deselected', node=item.nodeid, reason='not on the verified-light list')
            config.hook.pytest_deselected(items=other)


def pytest_deselected(items):
    if EVENTS in os.environ:
        for item in items:
            marks = {mark.name for mark in item.iter_markers()}
            if marks & {'slow', 'heavy'}:
                _event(kind='deselected', node=item.nodeid,
                       reason='slow marker (real solve)' if 'slow' in marks else 'heavy manifest')


def pytest_itemcollected(item):
    if EVENTS in os.environ:
        _event(kind='collected', node=item.nodeid)


def pytest_collectreport(report):
    if EVENTS in os.environ and report.failed:
        _event(kind='error', node=report.nodeid)


def pytest_runtest_logreport(report):
    if EVENTS in os.environ and (report.when == 'call' or not report.passed):
        reason = report.longrepr[2] if report.skipped and isinstance(report.longrepr, tuple) else ''
        _event(kind='report', node=report.nodeid, when=report.when, outcome=report.outcome, reason=reason)


if __name__ == '__main__':
    main()
