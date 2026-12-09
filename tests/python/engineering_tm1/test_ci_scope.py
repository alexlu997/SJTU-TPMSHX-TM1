"""Keep unknown changes and missing jobs inside the full CI gate."""
from http.client import HTTPResponse, IncompleteRead
from io import BytesIO
from ssl import SSLError
from unittest.mock import Mock, call
from urllib.error import HTTPError

import pytest

from engineering.scripts import ci_scope
from engineering.scripts.ci_scope import require_jobs, select_scope
from engineering.scripts.pre_push_check import CONSUMERS, select


@pytest.mark.parametrize('event,paths,expected', [
    ('push', ['README.md'], 'docs'),
    ('push', ['python/applications/gui/ui/theme.py', 'docs/desktop.md'], 'full'),
    ('workflow_dispatch', ['README.md'], 'full'),
    ('pull_request', [], 'full'),
    ('pull_request', ['README.md', 'docs/architecture.md'], 'docs'),
    ('pull_request', ['python/applications/gui/ui/theme.py', 'docs/desktop.md'], 'application'),
    ('pull_request', ['tests/python/test_ui_typography.py'], 'application'),
    ('pull_request', ['python/applications/gui/ui/assets/icons/play.svg'], 'application'),
    ('pull_request', ['python/applications/gui/ui/expr_eval.py'], 'full'),
    ('pull_request', ['python/applications/gui/ui/single_run.py'], 'full'),
    ('pull_request', ['python/applications/result_adapter.py'], 'full'),
    ('pull_request', ['docs/contracts/three_module_v1/files.md'], 'full'),
    ('pull_request', ['tests/python/fixture.md'], 'full'),
    ('pull_request', ['README.md', 'engineering/requirements/base.txt'], 'full'),
    ('pull_request', ['native/solver/full_3d.cpp', 'docs/old.md'], 'full'),
    ('pull_request', ['.github/workflows/ci.yml'], 'full'),
    ('pull_request', ['new-package/readme.md'], 'full'),
])
def test_scope_keeps_conservative_boundaries(event, paths, expected):
    assert select_scope(event, paths) == expected


IO_NODES = list(CONSUMERS[0][1])
CLOSE_NODE = ('tests/python/test_workbench_navigation.py::'
              'test_window_close_cleans_both_volume_plotters_and_their_popups')


@pytest.mark.parametrize('paths,deleted,expected', [
    (['python/applications/gui/ui/optimize_panel.py'], [], ([], IO_NODES, [], [])),
    # workbench.py owns close_views(), which releases both volume plotters.
    (['python/applications/gui/ui/workbench.py'], [], ([], [CLOSE_NODE], [], [])),
    # A rename gives the old name. The old name still selects its consumers.
    (['python/applications/gui/ui/main_window.py'], ['python/applications/gui/ui/main_window.py'],
     ([], [CLOSE_NODE], [], [])),
    # Mapped nodes stay required when their file also changed.
    (['python/applications/gui/ui/panel_vis_3d.py', 'tests/python/test_io_actions.py'], [],
     (['tests/python/test_io_actions.py'], IO_NODES + [CLOSE_NODE], [], [])),
    # R1-10: conftest.py and user_storage.py map to the full verified-light test_user_storage.py suite.
    (['tests/python/conftest.py'], [], ([], ['tests/python/test_user_storage.py'], [], [])),
    (['python/applications/gui/controllers/user_storage.py'], [],
     ([], ['tests/python/test_user_storage.py'], [], [])),
    # T1-5: pr_evidence.py maps to verified-light test_pr_evidence.py.
    (['engineering/scripts/pr_evidence.py'], [],
     ([], ['tests/python/engineering_tm1/test_pr_evidence.py'], [], [])),
    # A removed shard list still needs the CI coverage check.
    (['tests/python/native/test_cpp_quick_design.py', 'tests/python/integration_tm1/test_public_gui.py',
      'tests/python/_ci_shard0.txt', 'tests/python/native/_ci_suite.txt', 'tests/python/test_removed.py',
      'docs/architecture.md'],
     ['tests/python/test_removed.py', 'tests/python/_ci_shard0.txt'],
     ([], [], ['tests/python/native/test_cpp_quick_design.py', 'tests/python/integration_tm1/test_public_gui.py'],
      ['tests/python/_ci_shard0.txt', 'tests/python/native/_ci_suite.txt'])),
])
def test_pre_push_selects_light_consumers_and_defers_heavy_and_ci_items(paths, deleted, expected):
    files, nodes, heavy, ci = select(paths, lambda path: path not in deleted)
    assert (files, nodes, [path for path, _ in heavy], [path for path, _ in ci]) == expected


@pytest.mark.parametrize('tier', ['docs', 'application', 'full'])
@pytest.mark.parametrize('stage', ['summary', 'minimal'])
def test_gate_requires_exact_jobs_and_results(tier, stage):
    native = {'result': 'skipped' if tier == 'docs' else 'success'}
    needs = {'scope': {'result': 'success'}}
    if stage == 'summary':
        needs['native-macos'] = native
        needs['native-windows'] = native
    else:
        needs['minimal-postprocess-run'] = native
    require_jobs(tier, needs, stage)
    for name in needs:
        missing = {key: value for key, value in needs.items() if key != name}
        with pytest.raises(ValueError):
            require_jobs(tier, missing, stage)
        for result in ('failure', 'cancelled', 'skipped', 'success'):
            if result == needs[name]['result']:
                continue
            with pytest.raises(ValueError):
                require_jobs(tier, {**needs, name: {'result': result}}, stage)
    with pytest.raises(ValueError):
        require_jobs(tier, {**needs, 'unexpected': {'result': 'success'}}, stage)


def test_gate_rejects_unknown_tier():
    with pytest.raises(ValueError):
        require_jobs('unknown', {}, 'summary')


@pytest.mark.parametrize('failure_at,error', [
    pytest.param('lookup', HTTPError('', 502, 'Bad Gateway', None, None), id='lookup-502'),
    pytest.param('download', HTTPError('', 502, 'Bad Gateway', None, None), id='download-502'),
    pytest.param('lookup', IncompleteRead(b'partial', 5), id='lookup-incomplete'),
    pytest.param('download', SSLError('TLS read failed'), id='download-tls'),
])
def test_restore_pair_uses_next_run_after_request_error(monkeypatch, capsys, failure_at, error):
    hosts = {p: dict(image=p, python='3.13') for p in ci_scope.PLATFORMS}
    second_pair = {p: dict(host, id=i) for i, (p, host) in enumerate(hosts.items(), start=20)}
    first_lookup = error if failure_at == 'lookup' else hosts
    lookup = Mock(side_effect=[first_lookup, second_pair])
    download = Mock(return_value=True)
    if failure_at == 'download':
        # The first run's Windows archive fails after its macOS archive succeeds.
        download.side_effect = [True, error, True, True]
    monkeypatch.setattr(ci_scope, 'qualified_pair', lookup)
    monkeypatch.setattr(ci_scope, 'restore_native', download)

    assert ci_scope.restore_pair([11, 22], hosts)
    assert lookup.call_args_list == [call(11), call(22)]
    assert download.call_args_list[-2:] == [call(p, second_pair[p], hosts[p]) for p in ci_scope.PLATFORMS]
    assert any('run 11' in line and str(error) in line for line in capsys.readouterr().out.splitlines())


def test_short_archive_download_skips_run_and_complete_download_requires_digest(monkeypatch, capsys):
    hosts = {p: dict(image=p, python='3.13') for p in ci_scope.PLATFORMS}

    def pair(run_id):
        return {p: dict(host, id=run_id, digest='sha256:' + '0' * 64) for p, host in hosts.items()}

    def github(resource):
        length = {'artifacts/11/zip': 8, 'artifacts/22/zip': 3}[resource]
        wire = f'HTTP/1.1 200 OK\r\nContent-Length: {length}\r\n\r\nzip'.encode('ascii')
        socket = Mock()
        socket.makefile.return_value = BytesIO(wire)
        response = HTTPResponse(socket)
        response.begin()
        return response

    monkeypatch.setattr(ci_scope, 'qualified_pair', pair)
    monkeypatch.setattr(ci_scope, 'github', github)
    with pytest.raises(ValueError, match='Artifact 22 digest differs'):
        ci_scope.restore_pair([11, 22], hosts)
    assert any('run 11' in line and '5 more expected' in line for line in capsys.readouterr().out.splitlines())


def test_restore_pair_builds_both_when_all_lookups_return_502(monkeypatch, capsys):
    request = Mock(side_effect=HTTPError('', 502, 'Bad Gateway', None, None))
    monkeypatch.setattr(ci_scope, 'github', request)

    assert not ci_scope.restore_pair([11, 22], {})
    assert request.call_args_list == [call('runs/11'), call('runs/22')]
    assert 'Build both platforms.' in capsys.readouterr().out


def test_restore_pair_propagates_forbidden(monkeypatch):
    forbidden = HTTPError('', 403, 'Forbidden', None, None)
    request = Mock(side_effect=forbidden)
    monkeypatch.setattr(ci_scope, 'github', request)

    with pytest.raises(HTTPError) as caught:
        ci_scope.restore_pair([11, 22], {})
    assert caught.value is forbidden
    request.assert_called_once_with('runs/11')


@pytest.mark.parametrize('event', ['pull_request', 'push'])
def test_rename_from_code_to_docs_still_requires_full_ci(tmp_path, event, monkeypatch):
    from pathlib import Path
    import shutil
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[3]
    script = root / 'engineering' / 'scripts' / 'ci_scope.py'
    def git(*args):
        return subprocess.check_output(['git', '-c', 'user.name=CI Test',
                                       '-c', 'user.email=ci@example.invalid',
                                       *args], cwd=tmp_path, text=True).strip()

    git('init', '-q')
    workflows = tmp_path / '.github/workflows'
    workflows.mkdir(parents=True)
    (workflows / 'ci.yml').write_text('jobs: {}\n', encoding='utf-8')
    git('add', '.')
    git('commit', '-qm', 'Record the CI layout before the native jobs')
    previous = git('rev-parse', 'HEAD')
    shutil.copytree(root / '.github/workflows', workflows, dirs_exist_ok=True)
    (tmp_path / 'native/solver').mkdir(parents=True)
    (tmp_path / 'native/solver/model.cpp').write_text('unchanged content\n', encoding='utf-8')
    git('add', '.')
    git('commit', '-qm', 'Add source')
    base = git('rev-parse', 'HEAD')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('GITHUB_REPOSITORY_ID', '10')
    origin = dict(head_branch='main', head_sha=base, repository_id=10, head_repository_id=10)
    archives = [dict(expired=False, workflow_run=dict(origin, id=i, head_sha=sha))
                for i, sha in ((2, base), (1, base), (3, previous))]
    monkeypatch.setattr(ci_scope, 'records', lambda *args: archives)
    hosts = {p: dict(image=p, python='3.13.17') for p in ci_scope.PLATFORMS}
    matching = {p: dict(hosts[p], id=p) for p in hosts}
    # During an image rollout, the most recent main build can match only one platform.
    runs = {2: {**matching, 'windows-2025': dict(image='previous', python='3.13.17')}, 1: matching}
    monkeypatch.setattr(ci_scope, 'qualified_pair', runs.__getitem__)
    restored = []

    def restore(platform, source, tools):
        restored.append(source)
        return True

    monkeypatch.setattr(ci_scope, 'restore_native', restore)
    candidates = ci_scope.native_candidates(base)
    assert candidates == [2, 1]
    assert ci_scope.restore_pair(candidates, hosts)
    assert restored == list(matching.values())
    git('mv', 'native/solver/model.cpp', 'README.md')
    git('commit', '-qm', 'Move source')
    result = subprocess.check_output(
        [sys.executable, '-S', str(script), 'select', '--event', event,
         '--base', base, '--head', git('rev-parse', 'HEAD')], cwd=tmp_path, text=True)
    assert result.strip() == 'full'
    assert ci_scope.native_candidates(base) == []

    git('switch', '-q', '--detach', base)
    (tmp_path / 'native/solver/model.cpp').write_text('changed content\n', encoding='utf-8')
    git('commit', '-qam', 'Change the source at the same path')
    assert ci_scope.native_candidates(base) == []


def test_pre_push_hints_for_expval_and_review_tier():
    """T1-4: advisory EXPVAL pending and review_tier_hint (never 'none')."""
    from engineering.scripts import pre_push_check

    for path in ('native/numerics/pressure_reference.cpp', 'python/physical_models/nu_correlations.py'):
        hint = pre_push_check.expval_hint([path])
        assert hint is not None and 'EXPVAL pending' in hint
        assert pre_push_check.review_tier_hint([path]) == 'suggested cross-model'

    for path in ('AGENTS.md', 'python/development/runs/tools/audit_import_graph.py', 'engineering/scripts/pr_evidence.py'):
        assert pre_push_check.review_tier_hint([path]) == 'suggested dual-cross-model'

    assert pre_push_check.review_tier_hint(['engineering/scripts/build_native.py']) == 'suggested cross-model'
    assert pre_push_check.review_tier_hint(['docs/README.en.md']) == 'suggested same-model'
    assert pre_push_check.expval_hint(['docs/README.en.md']) is None
    assert 'docs/collaboration.zh-CN.md' not in pre_push_check.DUAL_CROSS_MODEL_PATHS
    missing = [path for path in pre_push_check.DUAL_CROSS_MODEL_PATHS if not (pre_push_check.ROOT / path).is_file()]
    assert missing == []


def test_direct_importer_tests_discovers_existing_deleted_and_unimported_modules(tmp_path):
    """T1-4 / Opus F5: AST direct-importer discovery returns paths and reports actual run status."""
    from engineering.scripts import pre_push_check

    # Real repository module (already in CONSUMERS) finds its direct test importers.
    real_importers = pre_push_check.direct_importer_tests(
        ['python/applications/gui/controllers/user_storage.py']
    )
    assert 'tests/python/test_user_storage.py' in real_importers
    assert 'tests/python/test_gui_restore_contract.py' in real_importers

    # Actual status helper distinguishes whole-file passes from mapped-node-only partial runs (R2-3).
    assert pre_push_check._importer_status('tests/python/test_user_storage.py', {}, set()) == 'not run'
    assert pre_push_check._importer_status(
        'tests/python/test_user_storage.py',
        {'tests/python/test_user_storage.py::test_a': ('passed', '')},
        {'tests/python/test_user_storage.py'},
    ) == 'passed'
    assert pre_push_check._importer_status(
        'tests/python/test_gui_restore_contract.py',
        {'tests/python/test_gui_restore_contract.py::test_a': ('pending heavy', 'not light')},
        {'tests/python/test_gui_restore_contract.py'},
    ) == 'pending heavy'

    # R2-3 negative: full_2d_stage.py maps only two functions in test_native_run_ownership.py (not the whole file).
    files, nodes, _, _ = pre_push_check.select(['python/cpp_interface/full_2d_stage.py'], lambda _: True)
    whole_files = set(files) | {n for n in nodes if '::' not in n}
    ownership = 'tests/python/native_adapters/test_native_run_ownership.py'
    assert ownership in pre_push_check.direct_importer_tests(['python/cpp_interface/full_2d_stage.py'])
    assert ownership not in whole_files
    partial_results = {node: ('passed', '') for node in nodes}
    status = pre_push_check._importer_status(ownership, partial_results, whole_files)
    assert status.startswith('partial (2 mapped node(s) passed; run full file)'), status

    # Synthetic repo: renamed/deleted module still finds importers; unimported module returns empty.
    tests_dir = tmp_path / 'tests/python'
    tests_dir.mkdir(parents=True)
    (tests_dir / 'test_old_consumer.py').write_text(
        'from tm1.solvers import legacy_removed\n', encoding='utf-8'
    )
    (tests_dir / 'test_unrelated.py').write_text('import math\n', encoding='utf-8')
    assert pre_push_check.direct_importer_tests(
        ['python/solvers/legacy_removed.py'], root=tmp_path
    ) == ['tests/python/test_old_consumer.py']
    assert pre_push_check.direct_importer_tests(
        ['python/solvers/no_importers_here.py'], root=tmp_path
    ) == []


def test_check_native_lib_links_rejects_junction_and_symlink_without_traversing(tmp_path):
    """T1-4: native/lib symlink or Windows directory junction fails; regular or absent directory passes."""
    import os
    import subprocess
    import sys

    from engineering.scripts import pre_push_check

    # Absent native/lib passes cleanly.
    assert pre_push_check.check_native_lib_links(tmp_path) == []

    # Regular directory passes cleanly.
    regular = tmp_path / 'native/lib/windows-x64'
    regular.mkdir(parents=True)
    assert pre_push_check.check_native_lib_links(tmp_path) == []

    # Create a real directory junction on Windows or symlink on POSIX under native/lib/.
    target = tmp_path / 'external_target'
    target.mkdir()
    child_link = tmp_path / 'native/lib/linked-host'
    if sys.platform == 'win32':
        subprocess.check_call(
            ['cmd', '/c', 'mklink', '/J', str(child_link), str(target)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    else:
        os.symlink(target, child_link)
    child_errors = pre_push_check.check_native_lib_links(tmp_path)
    assert child_errors and 'native/lib/linked-host' in child_errors[0]

    # Top-level native/lib itself as a junction/symlink also fails immediately without traversing.
    repo2 = tmp_path / 'repo2'
    (repo2 / 'native').mkdir(parents=True)
    top_link = repo2 / 'native/lib'
    if sys.platform == 'win32':
        subprocess.check_call(
            ['cmd', '/c', 'mklink', '/J', str(top_link), str(target)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    else:
        os.symlink(target, top_link)
    top_errors = pre_push_check.check_native_lib_links(repo2)
    assert top_errors and 'native/lib:' in top_errors[0]


def test_pre_push_check_record_matches_and_hook_round_trip(tmp_path, monkeypatch, capsys):
    """T1-4: check() writes the new record format and both record_matches() and hook() accept it."""
    from io import StringIO
    from pathlib import Path
    import shutil
    import subprocess
    import sys

    from engineering.scripts import pre_push_check

    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / '.venv-path').write_text(sys.executable + '\n', encoding='utf-8')
    (repo / 'engineering/scripts').mkdir(parents=True)
    real_root = Path(__file__).resolve().parents[3]
    shutil.copy2(real_root / 'engineering/scripts/check_docs.py', repo / 'engineering/scripts/check_docs.py')
    (repo / 'AGENTS.md').write_text('# Agents\n', encoding='utf-8')
    (repo / 'CLAUDE.md').write_text('@AGENTS.md\n', encoding='utf-8')
    (repo / 'docs').mkdir()
    (repo / 'docs/agent-hazards.md').write_text(
        '# Hazards\n\n<!-- retired-ids: H2, H3 -->\n\n| H1 | `tests/*` | s | c | a | ch | o | 2026-12-08 |\n',
        encoding='utf-8',
    )
    (repo / 'docs/guide.md').write_text('# 指南\n\n原文。\n', encoding='utf-8')
    (repo / 'docs/guide.en.md').write_text('# Guide\n\nOriginal.\n', encoding='utf-8')

    def git(*args):
        return subprocess.check_output(
            ['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', *args],
            cwd=repo, text=True,
        ).strip()

    git('init', '-q')
    git('add', '.')
    git('commit', '-qm', 'base')
    base = git('rev-parse', 'HEAD')
    git('update-ref', 'refs/remotes/origin/main', base)

    (repo / 'docs/guide.md').write_text('# 指南\n\n更新。\n', encoding='utf-8')
    (repo / 'docs/guide.en.md').write_text('# Guide\n\nUpdated.\n', encoding='utf-8')
    git('add', '.')
    git('commit', '-qm', 'update docs')
    head = git('rev-parse', 'HEAD')

    monkeypatch.setattr(pre_push_check, 'ROOT', repo)
    monkeypatch.setattr(pre_push_check, 'RECORDS', repo / '.cache/pre-push')
    monkeypatch.setattr(pre_push_check, 'HAZARDS', repo / 'docs/agent-hazards.md')

    assert pre_push_check.check('origin/main', 'HEAD') is True
    record_file = repo / '.cache/pre-push' / f'{head}.txt'
    record_text = record_file.read_text(encoding='utf-8')
    assert 'review_tier_hint: suggested same-model' in record_text
    assert pre_push_check.DIRECT_IMPORTERS_HEADER in record_text
    assert pre_push_check.record_matches(head, base) is True

    # hook() must accept the passing record without re-running check().
    called = []
    monkeypatch.setattr(pre_push_check, 'check', lambda *a, **k: called.append((a, k)) or False)
    monkeypatch.setattr(sys, 'stdin', StringIO(f'refs/heads/feat {head} refs/heads/feat {"0" * 40}\n'))
    pre_push_check.hook()
    assert called == []
    assert f'run record for {head[:12]} passed.' in capsys.readouterr().out

    # Negative: dropping the direct-importer section invalidates record_matches().
    record_file.write_text(record_text.replace(pre_push_check.DIRECT_IMPORTERS_HEADER, 'broken:'), encoding='utf-8')
    assert pre_push_check.record_matches(head, base) is False
