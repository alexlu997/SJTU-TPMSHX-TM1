"""Exercise the released source command with SDK and raw stdio clients."""
import asyncio
from dataclasses import asdict
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import monotonic

from mcp import Client, StdioServerParameters, stdio_client
import pytest

from tm1.applications.worker import query
from tm1.file_io.config_io import load_config

ROOT = Path(__file__).resolve().parents[2]
GEOMETRY = 'tm1_model_tpms_geometry'
POINT = 'tm1_model_tpms_point'
MARKER = 'TM1_PRIVATE_TEST_MARKER_49'


def public_inputs(root):
    case = load_config(root / 'examples/three_module/air_2d.json')
    g = case.geometry
    cell = dict(topology=g.tpms, L_cell_mm=g.L_cell_mm, t_wall_mm=g.t_wall_mm, k_s_W_mK=g.k_s_W_mK)
    points = [dict(cell, fluid=f.type, u_mps=f.u_mps, T_in_K=f.T_in_K, P_in_Pa=f.P_in_Pa)
              for f in (case.fluid_A, case.fluid_B)]
    return cell, points, dict(co2_geometry=False, df_mode=case.df_mode, sco2_nu=asdict(case.sco2_nu))


def hostile_settings(directory):
    fake = str(directory / MARKER)
    return {'TPMSHX_CHI_S': '99', 'TPMSHX_DF_METHOD': MARKER,
            **{f'TPMSHX_{s}_EXTENSION': fake for s in ('GEOMETRY', 'PREPARATION', 'SOLVER', 'RESULT')},
            'TPMSHX_NATIVE_SOLVER_EXTENSION': fake, 'XDG_CACHE_HOME': fake, 'MPLCONFIGDIR': fake,
            'OTEL_EXPORTER_OTLP_ENDPOINT': fake}


def session_logs(root):
    return set((root / '.cache/agent-mcp/sessions').glob('*/jobs/worker.log'))


def assert_safe_output(output, checkout):
    for item in (MARKER, 'Traceback', 'ValidationError', 'input_value=',
                 'no pore space', 'usable pore space', '2*t < L', str(checkout)):
        assert item not in output


def test_sdk_discovery_and_calls_match_the_physical_owners(public_checkout, tmp_path, monkeypatch):
    cell, (side_a, side_b), hidden = public_inputs(public_checkout)
    for key in tuple(os.environ):
        if key.upper().startswith('TPMSHX_'):
            monkeypatch.delenv(key)
    native, = (public_checkout / 'native/lib').iterdir()
    suffix = '.pyd' if os.name == 'nt' else '.abi3.so'
    for stage in ('geometry', 'preparation', 'solver', 'result'):
        monkeypatch.setenv(f'TPMSHX_{stage.upper()}_EXTENSION', str(native / f'_tm1_{stage}{suffix}'))
    for name in ('XDG_CACHE_HOME', 'MPLCONFIGDIR'):
        monkeypatch.setenv(name, str(tmp_path / name))
    before = session_logs(public_checkout)
    expected_geometry = query.geometry(**cell, geometry_model='tpms')
    cases = [side_a, side_b, dict(side_b, fluid='water', topology='Diamond'), dict(side_a, T_in_K=450)]
    expected_points = [query.tpms_point(**point, **hidden) for point in cases]
    stderr = tmp_path / 'client-stderr'
    selected = tmp_path / f'_tm1_geometry{suffix}'
    shutil.copyfile(native / selected.name, selected)
    shutil.copyfile(native / 'geometry-build.json', tmp_path / 'geometry-build.json')
    options = StdioServerParameters(command=sys.executable, args=['-X', 'utf8', str(public_checkout / 'main.py'),
                                    'mcp', '--geometry-extension', str(selected)], env=hostile_settings(tmp_path), cwd=tmp_path)

    async def exchange():
        with stderr.open('w', encoding='utf-8') as log:
            start = monotonic()
            async with Client(stdio_client(options, errlog=log), read_timeout_seconds=135) as client:
                setup_s = monotonic() - start
                start = monotonic()
                cold = await client.call_tool(POINT, cases[0])
                cold_s = monotonic() - start
                assert cold.structured_content == expected_points[0]
                discovery = await client.list_tools()
                assert [tool.name for tool in discovery.tools] == [GEOMETRY, POINT]
                for tool, args in zip(discovery.tools, (cell, side_a), strict=True):
                    assert tool.annotations.read_only_hint is True
                    assert set(tool.input_schema['required']) == set(args) == tool.input_schema['properties'].keys()
                    assert tool.input_schema['additionalProperties'] is False
                    for field in args.keys() - {'topology', 'fluid'}:
                        assert tool.input_schema['properties'][field]['exclusiveMinimum'] == 0
                    assert '[m]' in tool.output_schema['properties']['D_h_m']['description']
                assert '[Pa/m]' in discovery.tools[1].output_schema['properties']['dP_per_L_Pa_m']['description']
                assert 'correlation' in discovery.tools[1].output_schema['properties']['re_window']['description']
                for size in (7, 7.0):
                    result = await client.call_tool(GEOMETRY, dict(cell, L_cell_mm=size))
                    assert not result.is_error
                    assert json.loads(result.content[0].text) == result.structured_content == expected_geometry
                for point, expected in zip(cases, expected_points, strict=True):
                    result = await client.call_tool(POINT, point)
                    assert not result.is_error
                    assert json.loads(result.content[0].text) == result.structured_content == expected
                    legend = result.content[1].text
                    assert '[m]' in legend and '[Pa/m]' in legend and 'correlation' in legend and 'heat duty' in legend
                print(f'{platform.system()} {sys.version.split()[0]} MCP SDK {version("mcp")} '
                      f'protocol {client.protocol_version}, SDK startup {setup_s:.3f} s, cold point {cold_s:.3f} s')

    asyncio.run(exchange())
    new_log, = session_logs(public_checkout) - before
    lines = new_log.read_text(encoding='utf-8').splitlines()
    print(next(line for line in lines if 'Worker hello ' in line))
    assert (public_checkout / '.cache/agent-mcp/xdg').is_dir()
    assert (public_checkout / '.cache/agent-mcp/mpl').is_dir()
    assert not (tmp_path / MARKER).exists()
    assert_safe_output(stderr.read_text(encoding='utf-8'), public_checkout)


def test_wire_rejections_dispatch_only_validated_inputs_and_keep_the_session(public_checkout, tmp_path):
    cell, (point, _), _hidden = public_inputs(public_checkout)
    before = session_logs(public_checkout)

    async def exchange():
        process = await asyncio.create_subprocess_exec(
            sys.executable, '-X', 'utf8', str(public_checkout / 'main.py'), 'mcp',
            cwd=tmp_path, env=dict(os.environ, **hostile_settings(tmp_path)), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        stderr = asyncio.create_task(process.stderr.read())
        output = []
        serial = 0

        async def request(method, params, *, raw_number=None):
            nonlocal serial
            serial += 1
            text = json.dumps(dict(jsonrpc='2.0', id=serial, method=method, params=params))
            if raw_number is not None:
                text = text.replace('"__number__"', raw_number)
            process.stdin.write((text + '\n').encode('utf-8'))
            await process.stdin.drain()
            line = (await process.stdout.readline()).decode('utf-8')
            output.append(line)
            value = json.loads(line)
            assert value['jsonrpc'] == '2.0' and value['id'] == serial
            return value

        async def call(name, args, *, raw_number=None):
            return await request('tools/call', {'name': name, 'arguments': args}, raw_number=raw_number)

        def rejected(response, code):
            result = response['result']
            assert result['isError'] is True
            error = json.loads(result['content'][0]['text'])
            assert error['code'] == code
            return error

        try:
            async with asyncio.timeout(135):
                malformed_lines = ((b'{', -32700),
                                   (json.dumps({'jsonrpc': '2.0', 'method': {MARKER: 1}}).encode(), -32600))
                for invalid, code in malformed_lines:
                    process.stdin.write(invalid + b'\n')
                    await process.stdin.drain()
                    line = (await process.stdout.readline()).decode('utf-8')
                    output.append(line)
                    error = json.loads(line)
                    assert error['jsonrpc'] == '2.0' and error['id'] is None and error['error']['code'] == code
                hello = await request('initialize', dict(protocolVersion='2025-11-25', capabilities={},
                                      clientInfo=dict(name='tm1-test', version='1')))
                assert hello['result']['protocolVersion'] == '2025-11-25'
                process.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
                # The first tool call comes before tools/list.
                ok = await call(GEOMETRY, cell)
                assert ok['result']['structuredContent']['D_h_m'] > 0
                log, = session_logs(public_checkout) - before
                count = log.read_text(encoding='utf-8').count('Worker read ')
                for name, args in ((GEOMETRY, cell), (POINT, point)):
                    for field in args.keys() - {'topology', 'fluid'}:
                        for bad in (0, -1):
                            error = rejected(await call(name, dict(args, **{field: bad})), 'protocol.invalid_arguments')
                            assert error['field'] == field
                for token in ('NaN', 'Infinity', '-Infinity', '1e400'):
                    rejected(await call(GEOMETRY, dict(cell, L_cell_mm='__number__'), raw_number=token),
                             'protocol.invalid_arguments')
                for args in ({}, dict(cell, L_cell_mm=True), dict(cell, L_cell_mm=MARKER),
                             dict(cell, geometry_model=MARKER), dict(cell, **{MARKER: 1})):
                    rejected(await call(GEOMETRY, args), 'protocol.invalid_arguments')
                malformed = await request('tools/call', {'name': {MARKER: True}, 'arguments': {}})
                assert malformed['error']['code'] == -32602
                for name in ('job.submit', 'protocol.hello', 'sys.shutdown', MARKER):
                    assert (await call(name, {}))['error']['code'] == -32602
                assert (await request(MARKER, {}))['error']['code'] == -32601
                assert log.read_text(encoding='utf-8').count('Worker read ') == count
                for name, args in ((GEOMETRY, cell), (POINT, dict(point, fluid='co2'))):
                    for wall in (cell['L_cell_mm'], cell['L_cell_mm'] + 1):
                        error = rejected(await call(name, dict(args, t_wall_mm=wall)), 'input.invalid')
                        assert error['field'] == 't_wall_mm'
                rejected(await call(GEOMETRY, dict(cell, t_wall_mm=3.5)), 'input.invalid')
                water = rejected(await call(POINT, dict(point, fluid='water')), 'input.invalid')
                assert 'T_in_K' in water['correction'] and 'P_in_Pa' in water['correction']
                ok = await call(POINT, dict(point, topology='Diamond', T_in_K=450))
                assert ok['result']['structuredContent']['Re'] > 0
                assert log.read_text(encoding='utf-8').count('Worker read ') == count + 7
        finally:
            process.stdin.close()
            async with asyncio.timeout(15):
                remaining = await process.stdout.read()
                await process.wait()
                diagnostics = await stderr
        assert process.returncode == 0 and not remaining
        assert_safe_output(''.join(output) + diagnostics.decode('utf-8'), public_checkout)

    asyncio.run(exchange())


@pytest.mark.parametrize('extra', [['--geometry-extension', 'relative'], ['--unknown']])
def test_host_options_require_absolute_paths(extra, tmp_path):
    run = subprocess.run([sys.executable, '-X', 'utf8', ROOT / 'main.py', 'mcp', *extra], cwd=tmp_path,
                         capture_output=True, encoding='utf-8', timeout=15)
    assert run.returncode == 2 and not run.stdout and 'usage:' not in run.stderr
