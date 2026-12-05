"""Preparation builds use locked EOS inputs without the full solver."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from engineering.scripts import build_native_dependencies as native


@pytest.fixture(params=['macos-arm64', 'windows-x64'])
def preparation_build(request, tmp_path, monkeypatch):
    host = request.param
    root = tmp_path / 'project'
    cache = root / '.cache/native-deps'
    python = root / 'configured python'
    lock = root / 'engineering/requirements/selected-role.txt'
    cmake = cache / 'tools/bin' / ('cmake.exe' if host == 'windows-x64' else 'cmake')
    cmake.parent.mkdir(parents=True)
    cmake.write_bytes(b'locked tool placeholder')
    generator = 'Visual Studio 18 2026' if host == 'windows-x64' else 'Unix Makefiles'
    for role in ('solver', 'preparation'):
        library = native.coolprop_library(cache, host, role)
        library.parent.mkdir(parents=True, exist_ok=True)
        library.write_bytes(b'locked static EOS input')
        archive_role = 'preparation' if host == 'macos-arm64' and role == 'preparation' else 'solver'
        flags = '-Os -DNDEBUG' if archive_role == 'preparation' else '-O3 -DNDEBUG'
        (native.coolprop_build_dir(cache, host, role) / 'coolprop-build.json').write_text(json.dumps(
            dict(role=archive_role, platform=host, version='8.0.0', revision='locked-eos',
                 compile_groups=[dict(language=language, compileCommandFragments=[dict(fragment=flags)])
                                 for language in ('C', 'CXX')],
                 toolchains=[dict(language='CXX', compiler=dict(path='/actual/compiler'))],
                 sdk=dict(source='actual configured SDK', cmake_cache=dict(CMAKE_GENERATOR=generator)))))
    library = native.coolprop_library(cache, host, 'preparation')
    monkeypatch.setattr(native, 'ROOT', root)
    monkeypatch.setattr(native, 'LOCK', {
        'archives': {'nanobind': {'version': '3.1.0'}},
        'cmake': {'version': '4.4.4', host: {
            'generator': generator, 'executable': cmake.relative_to(cache/'tools').as_posix()}},
        'sources': {'coolprop': {'version': '8.0.0', 'commit': 'locked-eos'}}})
    sources, commands = [], []
    monkeypatch.setattr(native, 'verify_sources', lambda cache, **kw: sources.append(kw))

    def forbidden(*args, **kwargs):
        pytest.fail('independent preparation entered a full-solver or LU operation')

    for name in ('apply_lu_patch', 'verify_lu_patch', 'fetch_source'):
        monkeypatch.setattr(native, name, forbidden)

    def run(command, *args, **kwargs):
        commands.append(tuple(str(value) for value in command))
        if '--version' in command:
            return 'cmake version 4.4.4\n'
        if '-c' in command:
            return '["8.0.0", "locked-eos"]\n'
        return ''

    monkeypatch.setattr(native, 'run', run)
    monkeypatch.setattr(native, 'verify_model_exports', Mock())
    monkeypatch.setattr(native, 'record_extension_build', Mock())
    monkeypatch.setattr(native, 'extension_build_record', Mock(return_value={}))
    return host, root, cache, python, lock, cmake, library, sources, commands


def test_preparation_build_checks_role_and_uses_only_standalone_target(preparation_build):
    host, root, cache, python, lock, cmake, library, sources, commands = preparation_build
    native.build(cache, host, python, lock, 'preparation')
    assert commands[:2] == [
        (str(python), '-m', 'tm1.development.runs.tools.check_locked_environment', str(lock)),
        (str(python), '-m', 'pip', 'check')]
    assert sources == [{'models_only': True}]
    generated = cache/'generated/tpmshx'
    assert (str(python), '-m', 'engineering.scripts.generate_native_model_coefficients', '--output',
            str(generated/'model_coefficients.hpp'), '--df-output', str(generated/'preparation_df_data.hpp')) in commands
    configure, = (command for command in commands if '-S' in command)
    assert configure[0] == str(cmake)
    assert configure[configure.index('-S')+1] == str(root/'native/preprocess')
    assert configure[configure.index('-B')+1] == str(cache/'build'/('preparation-'+host))
    assert f'-DTPMSHX_COOLPROP_LIBRARY={library}' in configure
    assert f'-DPython_EXECUTABLE={python}' in configure
    assert f'-Dnanobind_DIR={cache / "src/nanobind-3.1.0/cmake"}' in configure
    assert str(root/'native/solver') not in configure
    assert not any('SuperLU' in value for value in configure)
    build, = (command for command in commands if '--build' in command)
    assert build[build.index('--build')+1] == str(cache/'build'/('preparation-'+host))
    native.record_extension_build.assert_called_once_with(cache, host, 'preparation')


def test_preparation_verify_does_not_load_full_solver_programs(preparation_build):
    host, _, cache, _, _, cmake, _, sources, commands = preparation_build
    native.verify(cache, host, 'preparation')
    assert sources == [{'models_only': True}]
    assert commands[0] == (str(cmake), '--version')
    assert all(call.args[2] == 'preparation' for call in native.verify_model_exports.call_args_list)
    native.extension_build_record.assert_called_once_with(cache, host, 'preparation')
    suffix = '.exe' if host == 'windows-x64' else ''
    smoke_commands = [command for command in commands[1:] if '-c' not in command]
    probe_commands = [command for command in commands[1:] if '-c' in command]
    assert {Path(command[0]).name for command in smoke_commands} == {
        name + suffix for name in native.PREPARATION_CALLERS}
    assert len(probe_commands) == 1
    assert Path(probe_commands[0][-1]) == cache / 'build' / f'preparation-{host}' / native.image_name(host, 'preparation')


def test_pilot_build_keeps_solver_archive_and_builds_preparation_separately(preparation_build, monkeypatch):
    host, root, cache, python, lock, _, preparation_library, _, commands = preparation_build
    monkeypatch.setattr(native, 'apply_lu_patch', lambda cache: None)
    record = Mock()
    monkeypatch.setattr(native, 'record_extension_build', record)
    native.build(cache, host, python, lock, 'pilot')
    assert [call.args for call in record.call_args_list] == [(cache, host, 'solver'), (cache, host, 'preparation')]
    configure = [command for command in commands if '-S' in command]
    assert len(configure) == 2
    for command, name, source, role in zip(configure, ('pilot', 'preparation'),
            ('solver', 'preprocess'), ('solver', 'preparation')):
        assert command[command.index('-B')+1] == str(cache/'build'/f'{name}-{host}')
        assert command[command.index('-S')+1] == str(root/'native'/source)
        assert f'-DTPMSHX_COOLPROP_LIBRARY={native.coolprop_library(cache, host, role)}' in command
        assert f'-DPython_EXECUTABLE={python}' in command
        assert f'-Dnanobind_DIR={cache / "src/nanobind-3.1.0/cmake"}' in command
    solver_library = native.coolprop_library(cache, host, 'solver')
    assert (solver_library == preparation_library) is (host == 'windows-x64')


def test_missing_or_wrong_archive_record_stops_preparation_build(preparation_build):
    host, _, cache, python, lock, _, _, _, commands = preparation_build
    path = native.coolprop_build_dir(cache, host, 'preparation')/'coolprop-build.json'
    record = json.loads(path.read_text())
    record['revision'] = 'different-source'
    path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match='required role/source'):
        native.build(cache, host, python, lock, 'preparation')
    assert not any('-S' in command for command in commands)
    path.unlink()
    with pytest.raises(RuntimeError, match='metadata first'):
        native.build(cache, host, python, lock, 'preparation')


def test_effective_optimization_record_cannot_mislabel_solver_archive(preparation_build):
    host, _, cache, _, _, _, _, _, _ = preparation_build
    if host != 'macos-arm64':
        return
    path = native.coolprop_build_dir(cache, host, 'solver')/'coolprop-build.json'
    record = json.loads(path.read_text())
    record['compile_groups'][1]['compileCommandFragments'][0]['fragment'] = '-O3 -DNDEBUG -Os'
    path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match='effective optimization differs from solver'):
        native.coolprop_build_record(cache, host, 'solver')


def test_windows_coolprop_record_rejects_mismatched_generator(preparation_build):
    host, _, cache, python, lock, _, _, _, _ = preparation_build
    if host != 'windows-x64':
        return
    path = native.coolprop_build_dir(cache, host, 'solver') / 'coolprop-build.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    record['sdk']['cmake_cache']['CMAKE_GENERATOR'] = 'Visual Studio 17 2022'
    path.write_text(json.dumps(record), encoding='utf-8')
    for role in ('solver', 'preparation'):
        with pytest.raises(RuntimeError, match='Visual Studio 17 2022.*Visual Studio 18 2026'):
            native.coolprop_build_record(cache, host, role)
    with pytest.raises(RuntimeError, match='Visual Studio 17 2022.*Visual Studio 18 2026'):
        native.build(cache, host, python, lock, 'preparation')
    with pytest.raises(RuntimeError, match='Visual Studio 17 2022.*Visual Studio 18 2026'):
        native.publish(cache, host, python, lock, 'preparation')


@pytest.mark.parametrize('component', ['pilot', 'all'])
def test_full_verify_uses_independent_preparation_programs(preparation_build, monkeypatch, component):
    host, _, cache, _, _, _, _, _, _ = preparation_build
    programs, loads, exports = [], [], []

    def run(command, log, **kwargs):
        if '-c' in command:
            loads.append(Path(command[-1]))
            return '["8.0.0", "locked-eos"]\n'
        name = Path(command[0]).stem
        programs.append(Path(command[0]))
        if name == 'cmake':
            return 'cmake version 4.4.4\n'
        if name == 'eos_smoke':
            if '--version' in command:
                return '8.0.0\tlocked-eos\n'
            return 'id\tstatus\tT_K\trho_kg_m3\tcp_J_kgK\tmu_Pas\tk_W_mK\n' + ''.join(
                f'{name}\t0\t300\t1\t1\t1\t1\n' for name in ('co2', 'water'))
        return '{"status":"passed"}' if name == 'pressure_smoke' else ''

    monkeypatch.setattr(native, 'run', run)
    monkeypatch.setattr(native, 'verify_model_exports', lambda directory, host, kind, log: exports.append((directory, kind)))
    monkeypatch.setattr(native, 'extension_build_record', lambda *args: {})
    native.verify(cache, host, component)
    preparation = cache/'build'/f'preparation-{host}'
    assert loads == [preparation / native.image_name(host, 'preparation')]
    assert (preparation, 'preparation') in exports
    geometry = cache/'build'/f'geometry-{host}'
    assert ((geometry, 'geometry') in exports) is (component == 'all')
    assert {path.stem for path in programs if path.parent == geometry} == (
        {'geometry_kernel_smoke'} if component == 'all' else set())
    assert {path.stem for path in programs if path.parent == preparation} == set(native.PREPARATION_CALLERS)
    assert any(path.parent == cache/'build'/f'pilot-{host}' and path.stem == 'side_physics_smoke' for path in programs)
    assert sum(path.stem == 'temperature_driver_smoke' for path in programs) == 1
    result = cache/'build'/f'result-{host}'
    assert ((result, 'result') in exports) is (component == 'all')
    assert {path.stem for path in programs if path.parent == result} == (
        {'result_kernel_smoke', 'result_stage_smoke'} if component == 'all' else set())


@pytest.mark.parametrize('host,role', [('macos-arm64', 'preparation'), ('windows-x64', 'solver')])
def test_coolprop_record_uses_actual_cmake_flags_and_sdk(tmp_path, monkeypatch, host, role):
    cache = tmp_path/'cache'
    build = native.coolprop_build_dir(cache, host, role)
    archive = native.coolprop_library(cache, host, role)
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b'built archive')
    reply = build/'.cmake/api/v1/reply'
    reply.mkdir(parents=True)
    flags = '-Os -DNDEBUG' if host == 'macos-arm64' else '/O2 /Ob2 /DNDEBUG /MD'
    objects = [dict(kind=name, jsonFile=name+'.json') for name in ('codemodel', 'toolchains')]
    (reply/'index-now.json').write_text(json.dumps(dict(objects=objects)))
    (reply/'codemodel.json').write_text(json.dumps(dict(configurations=[dict(name='Release',
        targets=[dict(name='CoolProp', jsonFile='coolprop.json')])])))
    sdk = tmp_path/'SDKs/Test.sdk'
    sdk.mkdir(parents=True)
    (sdk/'SDKSettings.json').write_text('{"Version":"27.0","CanonicalName":"macosx27.0"}')
    toolchain = dict(language='CXX', compiler=dict(path='/actual/compiler', id='ActualCompiler',
        version='21.0', implicit=dict(includeDirectories=[(sdk/'usr/include').as_posix()])))
    (reply/'toolchains.json').write_text(json.dumps(dict(toolchains=[toolchain])))
    (reply/'coolprop.json').write_text(json.dumps(dict(artifacts=[dict(path=archive.relative_to(build).as_posix())],
        compileGroups=[dict(language=language, compileCommandFragments=[dict(fragment=flags)])
                       for language in ('C', 'CXX')])))
    generator = native.LOCK['cmake'][host]['generator']
    (build/'CMakeCache.txt').write_text(
        f'CMAKE_CXX_FLAGS_RELEASE:STRING={flags}\nCMAKE_OSX_SYSROOT:STRING=\nCMAKE_GENERATOR:INTERNAL={generator}\n')
    if host == 'windows-x64':
        (build/'CoolProp.vcxproj').write_text('<Project><PropertyGroup><WindowsTargetPlatformVersion>10.0.1</WindowsTargetPlatformVersion></PropertyGroup></Project>')
    native._record_coolprop_build(cache, host, role)
    record = native.coolprop_build_record(cache, host, role)
    assert record['compile_groups'][1]['compileCommandFragments'][0]['fragment'] == flags
    assert record['toolchains'][0]['compiler']['path'] == '/actual/compiler'
    assert record['consumed_archive'] == str(archive)
    if host == 'macos-arm64':
        assert record['sdk']['sdk_settings'][0]['version'] == '27.0'
    else:
        assert record['sdk']['windows_target_platform_versions'] == ['10.0.1']


def test_model_source_verification_excludes_pressure_solver_inputs(tmp_path, monkeypatch):
    checked = []
    lock = {'sources': {'coolprop': {'directory': 'CP', 'commit': 'locked'},
                       'eigen': {'directory': 'Eigen', 'commit': 'locked', 'cpm-name': 'Eigen'},
                       'superlu': {'directory': 'LU', 'commit': 'locked'},
                       'amgcl': {'directory': 'AMG', 'commit': 'locked'}}}
    monkeypatch.setattr(native, 'LOCK', lock)

    def run(command, log, *, cwd):
        checked.append(cwd.name)
        return 'locked\n' if 'rev-parse' in command else ''

    monkeypatch.setattr(native, 'run', run)
    native.verify_sources(tmp_path, models_only=True)
    assert set(checked) == {'CP', 'Eigen'}


def coolprop_cache_lock():
    return {'cmake': {'version': '4.4.4', 'macos-arm64': {'generator': 'Unix Makefiles'},
                      'windows-x64': {'generator': 'Visual Studio 18 2026'}},
            'sources': {
                'coolprop': {'version': '8.0.0', 'commit': 'locked-eos', 'cmake-options': ['A=ON', 'B=ON'],
                             'preparation-macos-options': ['OPT=-Os'], 'windows-options': ['MSVC=ON']},
                'superlu': {'version': '7.0.1', 'commit': 'locked-lu', 'scipy-patch-files': ['SRC/a.c']},
                'amgcl': {'version': '1.5.0', 'commit': 'locked-amg'},
                'eigen': {'commit': 'locked-eigen', 'cpm-name': 'Eigen'},
                'fmt': {'commit': 'locked-fmt', 'cpm-name': 'fmt'}}}


@pytest.mark.parametrize('host', ['macos-arm64', 'windows-x64'])
def test_coolprop_cache_key_excludes_pressure_solver_inputs(tmp_path, host):
    from engineering.scripts import build_coolprop

    baseline = build_coolprop.coolprop_cache_digest(tmp_path, coolprop_cache_lock(), host)

    def digest(change):
        lock = coolprop_cache_lock()
        change(lock)
        return build_coolprop.coolprop_cache_digest(tmp_path, lock, host)

    unchanged = (
        lambda lock: lock['sources']['superlu'].update(commit='other-lu', version='7.0.2'),
        lambda lock: lock['sources']['amgcl'].update(commit='other-amg'),
        lambda lock: lock.update(sources=dict(reversed(list(lock['sources'].items())))),
        lambda lock: lock['sources']['coolprop'].update(
            {'windows-options' if host == 'macos-arm64' else 'preparation-macos-options': ['OTHER=ON']}),
    )
    for change in unchanged:
        assert digest(change) == baseline
    changed = (
        lambda lock: lock['sources']['coolprop'].update(commit='other-eos'),
        lambda lock: lock['sources']['coolprop'].update(version='8.0.1'),
        lambda lock: lock['sources']['coolprop'].update({'cmake-options': ['B=ON', 'A=ON']}),
        lambda lock: lock['sources']['coolprop'].update(
            {'preparation-macos-options' if host == 'macos-arm64' else 'windows-options': ['OTHER=ON']}),
        lambda lock: lock['sources']['eigen'].update(commit='other-eigen'),
        lambda lock: lock['sources']['fmt'].update({'cpm-name': 'fmt-other'}),
        lambda lock: lock['sources'].update(json={'commit': 'locked-json', 'cpm-name': 'nlohmann_json'}),
        lambda lock: lock['cmake'].update(version='4.4.5'),
        lambda lock: lock['cmake'][host].update(generator='Ninja'),
    )
    digests = {digest(change) for change in changed}
    assert baseline not in digests and len(digests) == len(changed)


def test_coolprop_cache_key_includes_referenced_patch_bytes(tmp_path):
    from engineering.scripts import build_coolprop

    patch = tmp_path / 'engineering/native_build/patches/fmt.patch'
    patch.parent.mkdir(parents=True)
    patch.write_bytes(b'first patch\n')
    lock = coolprop_cache_lock()
    lock['sources']['fmt']['patch'] = 'engineering/native_build/patches/fmt.patch'
    first = build_coolprop.coolprop_cache_digest(tmp_path, lock, 'macos-arm64')
    assert first != build_coolprop.coolprop_cache_digest(tmp_path, coolprop_cache_lock(), 'macos-arm64')
    patch.write_bytes(b'second patch\n')
    assert build_coolprop.coolprop_cache_digest(tmp_path, lock, 'macos-arm64') != first
    with pytest.raises(ValueError, match='not built for linux-x86_64'):
        build_coolprop.coolprop_cache_digest(tmp_path, lock, 'linux-x86_64')


def test_coolprop_cache_key_command_reads_the_repository_lock():
    import subprocess
    import sys
    import tomllib

    from engineering.scripts import build_coolprop

    root = Path(build_coolprop.__file__).resolve().parents[2]
    lock = tomllib.loads((root / 'engineering/native_build/dependencies-lock.toml').read_text(encoding='utf-8'))
    for host in ('macos-arm64', 'windows-x64'):
        output = subprocess.run([sys.executable, root / 'engineering/scripts/build_coolprop.py', 'cache-key',
                                 '--host', host], check=True, capture_output=True, text=True).stdout
        assert output.strip() == build_coolprop.coolprop_cache_digest(root, lock, host)
