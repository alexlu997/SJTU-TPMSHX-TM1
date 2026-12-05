import asyncio
import builtins
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from mcp import Client, MCPError
import pytest

from tm1.applications import mcp_server as adapter
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.tool_projection import project_tools


def test_host_clears_calibration_before_import_and_builds_explicit_worker_environment(public_checkout, tmp_path):
    main = runpy.run_path(str(public_checkout / 'main.py'))['main']
    original_import = builtins.__import__
    chosen = {stage: tmp_path / stage for stage in ('solver', 'geometry', 'preparation', 'result')}

    def inspect_host(root, images, tables):
        assert root == public_checkout and images['geometry'] == chosen['geometry'] and tables is None
        env = adapter._worker_environment(chosen)
        assert {k: v for k, v in env.items() if k.startswith('TPMSHX_')} == {
            f'TPMSHX_{stage.upper()}_EXTENSION': str(path) for stage, path in chosen.items()}
        assert 'DEEPSEEK_API_KEY' not in env and 'OTEL_EXPORTER_OTLP_HEADERS' not in env
        assert env['OTEL_TRACES_EXPORTER'] == 'none' and env['OTEL_SDK_DISABLED'] == 'true'
        assert Path(env['XDG_CACHE_HOME']) == root / '.cache/agent-mcp/xdg'
        assert Path(env['MPLCONFIGDIR']) == root / '.cache/agent-mcp/mpl'
        return 0

    def inspect_import(name, *args, **kwargs):
        if name == 'tm1.applications.mcp_server':
            assert not any(k.upper().startswith('TPMSHX_') for k in os.environ)
            assert 'OTEL_EXPORTER_OTLP_HEADERS' not in os.environ
            return SimpleNamespace(run=inspect_host)
        return original_import(name, *args, **kwargs)

    with patch.dict(os.environ, {'TPMSHX_CHI_S': '99', 'tpmshx_DF_METHOD': 'test', 'DEEPSEEK_API_KEY': 'fake',
                                 'OTEL_EXPORTER_OTLP_HEADERS': 'fake'}, clear=True):
        with patch('builtins.__import__', inspect_import):
            assert main(['mcp', '--geometry-extension', str(chosen['geometry'])]) == 0


def test_mismatched_publication_fails_before_mcp_output(public_checkout, tmp_path):
    native, = (public_checkout / 'native/lib').iterdir()
    image, = native.glob('_tm1_geometry.*')
    override = tmp_path / image.name
    shutil.copyfile(image, override)
    record = json.loads((native / 'geometry-build.json').read_bytes())
    record['sha256'] = '0' * 64
    (tmp_path / 'geometry-build.json').write_text(json.dumps(record), encoding='utf-8')
    for selected in (override, tmp_path / 'absent'):
        run = subprocess.run([sys.executable, '-X', 'utf8', public_checkout / 'main.py', 'mcp',
                              '--geometry-extension', selected], cwd=tmp_path, input=b'', capture_output=True, timeout=30)
        assert run.returncode == 2 and not run.stdout and b'local session log' in run.stderr
        assert str(tmp_path).encode('utf-8') not in run.stderr and b'Traceback' not in run.stderr


def test_image_override_preserves_the_other_images_and_checkout_table_default(public_checkout, tmp_path, monkeypatch):
    monkeypatch.setattr(adapter.extensions, 'PUBLISHED_LIBRARY_DIR', public_checkout / 'native/lib')
    for key in tuple(os.environ):
        if key.upper().startswith('TPMSHX_'):
            monkeypatch.delenv(key)
    native, = (public_checkout / 'native/lib').iterdir()
    solver, = native.glob('_tm1_solver.*')
    override = tmp_path / solver.name
    shutil.copyfile(solver, override)
    shutil.copyfile(native / 'build.json', tmp_path / 'build.json')
    options = dict(geometry=None, solver=override, preparation=None, result=None)
    worker = Mock(hello=AsyncMock(side_effect=EOFError), close=AsyncMock())
    with patch.object(adapter.WorkerClient, 'start', AsyncMock(return_value=worker)) as start:
        with pytest.raises(EOFError):
            asyncio.run(adapter._serve(public_checkout, options, None, tmp_path))
    (command,), config = start.await_args
    assert command == [sys.executable, '-X', 'utf8', str(public_checkout / 'main.py'), 'worker',
                       '--job-store', str(tmp_path), '--native-library', str(override),
                       '--native-table-directory', str(public_checkout / '.cache/native-deps/tables')]
    assert config['cwd'] == public_checkout and config['log'] == tmp_path / 'worker.log'
    assert config['env']['TPMSHX_SOLVER_EXTENSION'] == str(override)
    assert all(Path(config['env'][f'TPMSHX_{s}_EXTENSION']).parent == native for s in ('GEOMETRY', 'PREPARATION', 'RESULT'))
    worker.close.assert_awaited_once()


def test_hello_rejects_an_unexpected_operation_interface_or_source():
    catalog = Catalog()
    revisions = {name: 'public-test-revision' for name in adapter.extensions._VERSIONS}
    libraries = [dict(name=name, abi_version=abi, source_commit=revisions[name])
                 for name, abi in adapter.extensions._VERSIONS.items()]
    hello = dict(protocol=adapter.VERSION, package_version='1', operations=catalog.operations,
                 routes=catalog.routes, native_libraries=libraries)
    adapter._check_hello(catalog, hello, revisions)
    for changed in (dict(operations=[]),
                    dict(native_libraries=[dict(libraries[0], abi_version=-1), *libraries[1:]]),
                    dict(native_libraries=[dict(libraries[0], source_commit=None), *libraries[1:]])):
        with pytest.raises(ValueError):
            adapter._check_hello(catalog, dict(hello, **changed), revisions)


def test_public_server_closes_a_bad_result_and_sanitizes_worker_loss(public_checkout):
    catalog = Catalog()
    tools = project_tools(catalog, catalog.operations, adapter._release_scope(public_checkout))
    worker = Mock()
    args = dict(topology='Gyroid', L_cell_mm=7, t_wall_mm=0.4, k_s_W_mK=16)
    marker = 'PRIVATE-WORKER-DETAIL'

    async def exchange():
        worker.call = AsyncMock(return_value={marker: 1})
        async with Client(adapter._server(tools, worker)) as client:
            with pytest.raises(MCPError) as bad:
                await client.call_tool('tm1_model_tpms_geometry', args)
            assert bad.value.code == -32603 and str(bad.value) == adapter.SERVER_ERROR and bad.value.data is None
            worker.disconnect.assert_called_once()
            worker.call.side_effect = ConnectionError(marker)
            with pytest.raises(MCPError) as lost:
                await client.call_tool('tm1_model_tpms_geometry', args)
            assert lost.value.code == -32603 and str(lost.value) == adapter.SERVER_ERROR and lost.value.data is None

    asyncio.run(exchange())
