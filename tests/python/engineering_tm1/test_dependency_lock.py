"""The supported Mac/Windows environment must match the shared exact lock."""

from pathlib import Path
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import pytest

from tm1.development.runs.tools.check_locked_environment import (
    LockFileError,
    environment_issues,
    installed_versions,
    read_lock,
)


_ROOT = Path(__file__).resolve().parents[3]


def test_reference_packages_match_their_test_and_offline_consumers():
    project = tomllib.loads((_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    extras = project['optional-dependencies']
    reference = {'sympy', 'scikit-image', 'coolprop'}

    def package_names(entries):
        return {canonicalize_name(Requirement(raw).name) for raw in entries}

    assert 'io' not in extras
    assert package_names(extras['offline']) == {'coolprop'}
    assert reference.isdisjoint(package_names(project['dependencies']))
    assert reference <= package_names(extras['test'])


def test_declared_environment_is_fully_locked_and_installed():
    project = tomllib.loads(
        (_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    declared = list(project['dependencies'])
    for group in ('gui', 'offline', 'test', 'dev'):
        declared.extend(project['optional-dependencies'][group])

    locked = read_lock(_ROOT / 'engineering/requirements/base.txt')

    missing = sorted(
        req.name for raw in declared
        if canonicalize_name((req := Requirement(raw)).name) not in locked)
    assert not missing, f'declared dependencies missing from lock: {missing}'

    issues = environment_issues(locked, check_extras=False)
    assert not issues, 'environment differs from lock: ' + ', '.join(issues)


def test_windows_bo_lock_includes_base_and_bo_dependencies():
    project = tomllib.loads(
        (_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    base = read_lock(_ROOT / 'engineering/requirements/base.txt')
    windows_bo = read_lock(_ROOT / 'engineering/requirements/bo-windows.txt')

    assert set(base) <= set(windows_bo)
    missing = sorted(
        req.name for raw in project['optional-dependencies']['bo']
        if canonicalize_name((req := Requirement(raw)).name) not in windows_bo)
    assert not missing, f'The Windows BO lock is missing {missing}'


@pytest.mark.parametrize('platform, python_version', [
    ('darwin', '3.13'), ('win32', '3.12'), ('win32', '3.13'),
])
def test_supported_locks_satisfy_project_version_constraints(platform, python_version):
    config = tomllib.loads((_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    project = config['project']
    declared = [*project['dependencies'], *config['build-system']['requires']]
    for group in ('gui', 'offline', 'test', 'dev'):
        declared.extend(project['optional-dependencies'][group])
    bo_lock = ('engineering/requirements/bo-macos.txt' if platform == 'darwin'
               else 'engineering/requirements/bo-windows.txt')
    environment = {
        'sys_platform': platform,
        'platform_system': 'Darwin' if platform == 'darwin' else 'Windows',
        'platform_machine': 'arm64' if platform == 'darwin' else 'AMD64',
        'os_name': 'posix' if platform == 'darwin' else 'nt',
        'python_version': python_version,
        'python_full_version': python_version + '.0',
    }
    for filename, extra in (
        ('engineering/requirements/base.txt', []),
        ('engineering/requirements/agent.txt', project['optional-dependencies']['agent']),
        (bo_lock, project['optional-dependencies']['bo']),
        ('engineering/requirements/desktop.txt', project['optional-dependencies']['desktop-build']),
    ):
        locked = read_lock(_ROOT / filename, environment)
        for raw in (*declared, *extra):
            requirement = Requirement(raw)
            if requirement.marker and not requirement.marker.evaluate(environment):
                continue
            name = canonicalize_name(requirement.name)
            assert name in locked, f'{filename} on {platform}: missing {requirement}'
            version = next(iter(locked[name].specifier)).version
            assert version in requirement.specifier, (
                f'{filename} on {platform}/{python_version}: '
                f'{name}=={version} does not satisfy {requirement}')


def test_minimal_postprocess_lock_satisfies_core_file_dependencies():
    project = tomllib.loads((_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    locked = read_lock(_ROOT / 'engineering/requirements/postprocess.txt', {
        'sys_platform': 'linux', 'python_version': '3.13', 'python_full_version': '3.13.0',
        'platform_system': 'Linux', 'platform_machine': 'x86_64', 'os_name': 'posix',
    })
    core = {canonicalize_name(req.name): req for req in map(Requirement, project['dependencies'])}
    for name in ('numpy', 'h5py', 'pyyaml'):
        assert next(iter(locked[name].specifier)).version in core[name].specifier
    assert not {'numba', 'scipy', 'pyside6', 'torch', 'sympy', 'scikit-image', 'coolprop'} & set(locked)


def test_lock_reader_follows_includes_and_platform_markers(tmp_path):
    (tmp_path / 'base.txt').write_text(
        'alpha==1\ncolorama==0.4.6; sys_platform == "win32"\n',
        encoding='utf-8',
    )
    lock = tmp_path / 'combined.txt'
    lock.write_text(
        '-r base.txt\n--extra-index-url https://example.invalid/simple\nbeta==2\n',
        encoding='utf-8',
    )

    assert set(read_lock(lock, {'sys_platform': 'darwin'})) == {'alpha', 'beta'}
    assert set(read_lock(lock, {'sys_platform': 'win32'})) == {
        'alpha', 'beta', 'colorama'}


def test_windows_bo_environment_requires_the_windows_bo_lock():
    base = read_lock(_ROOT / 'engineering/requirements/base.txt', {'sys_platform': 'win32'})
    windows_bo = read_lock(_ROOT / 'engineering/requirements/bo-windows.txt', {'sys_platform': 'win32'})
    installed = {name: {next(iter(req.specifier)).version} for name, req in windows_bo.items()}
    assert environment_issues(windows_bo, installed) == []
    issues = environment_issues(base, installed)
    assert issues and all(issue.startswith('unexpected package: ') for issue in issues)
    assert any(issue.startswith('unexpected package: botorch==') for issue in issues)


def test_lock_reader_rejects_non_exact_and_duplicate_pins(tmp_path):
    lock = tmp_path / 'lock.txt'
    lock.write_text('alpha>=1\n', encoding='utf-8')
    with pytest.raises(LockFileError, match='exact == pin'):
        read_lock(lock)

    lock.write_text('alpha==1\nAlpha==2\n', encoding='utf-8')
    with pytest.raises(LockFileError, match='duplicate pin'):
        read_lock(lock)


def test_environment_issues_report_drift_but_ignore_pip():
    locked = {
        'alpha': Requirement('alpha==1'),
        'beta': Requirement('beta==2'),
    }
    installed = {
        'alpha': {'0.9'},
        'extra': {'3'},
        'pip': {'99'},
    }

    assert environment_issues(locked, installed) == [
        'version mismatch: alpha==1 (installed 0.9)',
        'missing: beta==2',
        'unexpected package: extra==3',
    ]


def test_installed_versions_ignores_source_tree_metadata(tmp_path, monkeypatch):
    egg_info = tmp_path / 'source-tree-only.egg-info'
    egg_info.mkdir()
    (egg_info / 'PKG-INFO').write_text(
        'Metadata-Version: 2.1\nName: source-tree-only\nVersion: 1\n',
        encoding='utf-8',
    )
    monkeypatch.syspath_prepend(tmp_path)

    assert 'source-tree-only' not in installed_versions()
