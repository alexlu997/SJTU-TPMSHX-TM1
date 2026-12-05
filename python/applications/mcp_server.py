"""Serve the public geometry and inlet tools from a source checkout."""
import asyncio
from dataclasses import asdict
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
from time import monotonic
from uuid import uuid4

from anyio.abc import ObjectReceiveStream
from mcp import MCPError
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.shared.message import SessionMessage
from mcp.types import CallToolResult, ErrorData, JSONRPCError, ListToolsResult, TextContent, Tool, ToolAnnotations
from pydantic import ValidationError

from tm1.applications.protocol import VERSION
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.framing import ProtocolError
from tm1.applications.protocol.tool_projection import ToolScope, project_tools
from tm1.applications.worker.client import WorkerClient, WorkerError
from tm1.cpp_interface import extensions
from tm1.file_io.config_io import load_config

LOG = logging.getLogger(__name__)
SERVER_ERROR = 'TM1 could not complete the request.'


class _RequestStream(ObjectReceiveStream):
    """Reply to SDK framing errors before discovery or request middleware."""

    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer

    @property
    def last_context(self):
        return self.reader.last_context

    async def receive(self):
        while True:
            message = await self.reader.receive()
            if not isinstance(message, Exception):
                return message
            issues = (message.errors(include_input=False, include_context=False, include_url=False)
                      if isinstance(message, ValidationError) else ())
            if any(issue['type'] == 'json_invalid' for issue in issues):
                error = ErrorData(code=-32700, message='Invalid JSON.')
            else:
                error = ErrorData(code=-32600, message='Invalid protocol request.')
            await self.writer.send(SessionMessage(JSONRPCError(jsonrpc='2.0', id=None, error=error)))

    async def aclose(self):
        await self.reader.aclose()


def _release_scope(root):
    case = load_config(root / 'examples/three_module/air_2d.json')
    cell = ('topology', 'L_cell_mm', 't_wall_mm', 'k_s_W_mK')
    return {
        'model.tpms_geometry': ToolScope(cell, {'geometry_model': 'tpms'}),
        'model.tpms_point': ToolScope((*cell, 'fluid', 'u_mps', 'T_in_K', 'P_in_Pa'),
                                     dict(co2_geometry=False, df_mode=case.df_mode, sco2_nu=asdict(case.sco2_nu))),
    }


def _publications(options):
    paths, revisions = {}, {}
    for stage, override in options.items():
        default = extensions._path(stage, None)
        path = override.resolve() if override is not None else default
        with path.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        record = extensions._record(stage, path, digest)
        if (not record or record.get('component') != stage or record.get('platform') != default.parent.name
                or not record.get('source_commit') or record.get('source_changes') != []):
            raise ValueError(f'Invalid native publication for {stage}: {path}')
        paths[stage] = path
        revisions[stage] = record['source_commit']
    return paths, revisions


def _worker_environment(paths):
    names = ('PATH', 'SystemRoot', 'WINDIR', 'HOME', 'USERPROFILE', 'TMP', 'TEMP', 'TMPDIR', 'LANG', 'LC_ALL',
             'XDG_CACHE_HOME', 'MPLCONFIGDIR', 'OTEL_SDK_DISABLED', 'OTEL_TRACES_EXPORTER', 'OTEL_METRICS_EXPORTER',
             'OTEL_LOGS_EXPORTER')
    env = {name: os.environ[name] for name in names if name in os.environ}
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    env.update({f'TPMSHX_{stage.upper()}_EXTENSION': str(path) for stage, path in paths.items()})
    return env


def _check_hello(catalog, hello, revisions):
    catalog.validate('protocol.hello', 'result', hello)
    if hello['protocol'] != VERSION or sorted(hello['operations']) != sorted(catalog.operations):
        raise ValueError('Unexpected worker protocol or operation set')
    images = {entry['name']: (entry['abi_version'], entry['source_commit']) for entry in hello['native_libraries']}
    expected = {stage: (extensions._VERSIONS[stage], revision) for stage, revision in revisions.items()}
    if images != expected:
        raise ValueError('Worker loaded different native publications')


def _tool_error(code, correction, field=None):
    value = dict(code=code, correction=correction)
    if field:
        value['field'] = field
    return CallToolResult(is_error=True, content=[TextContent(type='text', text=json.dumps(value))])


def _input_error(tool, code, details):
    fields = tool.input_schema['properties']
    field = details.get('field') or details.get('path')
    field = field.removeprefix('params.') if isinstance(field, str) else None
    field = field if field in fields else None
    if code == 'protocol.invalid_arguments':
        return _tool_error(code, 'Use the required fields, types and bounds from the tool schema.', field)
    if code in {'fluid.water_state', 'fluid.sco2_state', 'fluid.co2_state'}:
        return _tool_error('input.invalid', 'Use a valid pair of T_in_K and P_in_Pa for the selected fluid.')
    if code == 'input.invalid':
        correction = fields[field]['description'] if field else 'Check the cell dimensions and the inlet conditions.'
        return _tool_error(code, correction, field)
    return None


def _legend(tool):
    lines = [tool.description]
    for field, prop in tool.output_schema['properties'].items():
        description = prop['description']
        if 'items' in prop:
            description += ' ' + prop['items']['description']
        lines.append(f'{field}: {description}')
    return '\n'.join(lines)


async def _public_errors(ctx, call_next):
    try:
        return await call_next(ctx)
    except ValidationError:
        raise MCPError(-32602, 'Invalid request parameters.') from None
    except MCPError as error:
        messages = {-32601: 'Unknown method.', -32602: 'Invalid request parameters.', -32603: SERVER_ERROR}
        raise MCPError(error.code, messages.get(error.code, 'Invalid protocol request.')) from None
    except Exception:
        LOG.exception('MCP request failed')
        raise MCPError(-32603, SERVER_ERROR) from None


def _server(tools, worker):
    async def read(method, arguments):
        start = monotonic()
        try:
            return await worker.call(method, arguments)
        finally:
            LOG.info('Worker read %s %.3f s', method, monotonic() - start)

    async def list_tools(ctx, params):
        return ListToolsResult(tools=[
            Tool(name=name, description=tool.description, input_schema=tool.input_schema,
                 output_schema=tool.output_schema, annotations=ToolAnnotations(read_only_hint=tool.read_only))
            for name, tool in tools.items()])

    async def call_tool(ctx, params):
        tool = tools.get(params.name)
        if tool is None:
            raise MCPError(-32602, 'Unknown tool.')
        try:
            result = await tool.call(params.arguments, read)
        except ProtocolError as error:
            if error.data['details'].get('path', '').split('.')[0] == 'params':
                return _input_error(tool, error.data['code'], error.data['details'])
            worker.disconnect(error)
            raise
        except WorkerError as error:
            diagnostic = error.diagnostic
            public = _input_error(tool, diagnostic['code'], diagnostic['details'])
            if public is not None:
                return public
            worker.disconnect(error)
            raise
        return CallToolResult(structured_content=result, content=[
            TextContent(type='text', text=json.dumps(result, allow_nan=False)),
            TextContent(type='text', text=_legend(tool))])

    server = Server('TM1', on_list_tools=list_tools, on_call_tool=call_tool)
    # This source service does not export telemetry. Middleware owns public protocol errors.
    server.middleware[:] = [_public_errors]
    return server


async def _serve(root, options, tables, jobs):
    paths, revisions = _publications(options)
    if tables is None:
        tables = root / '.cache/native-deps/tables'
    command = [sys.executable, '-X', 'utf8', str(root / 'main.py'), 'worker', '--job-store', str(jobs),
               '--native-library', str(paths['solver']), '--native-table-directory', str(tables)]
    start = monotonic()
    worker = await WorkerClient.start(command, cwd=root, env=_worker_environment(paths), log=jobs / 'worker.log')
    try:
        catalog = Catalog()
        hello = await worker.hello()
        _check_hello(catalog, hello, revisions)
        LOG.info('Worker hello %.3f s, native libraries %s', monotonic() - start, hello['native_libraries'])
        tools = project_tools(catalog, hello['operations'], _release_scope(root))
        server = _server(tools, worker)
        async with stdio_server() as (reader, writer):
            await server.run(_RequestStream(reader, writer), writer, server.create_initialization_options())
    finally:
        await worker.close()


def run(root: Path, options, tables):
    jobs = root / '.cache/agent-mcp/sessions' / uuid4().hex / 'jobs'
    log_ready = False
    try:
        jobs.mkdir(parents=True)
        for name in ('XDG_CACHE_HOME', 'MPLCONFIGDIR'):
            Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
        logging.basicConfig(filename=jobs / 'worker.log', encoding='utf-8', level=logging.WARNING, force=True)
        log_ready = True
        logging.captureWarnings(True)
        LOG.setLevel(logging.INFO)
        asyncio.run(_serve(root, options, tables, jobs))
    except KeyboardInterrupt:
        return 0
    except Exception:
        # stderr belongs to the external client. Keep the cause in the session's local log.
        if log_ready:
            LOG.exception('MCP session failed')
        print('TM1 MCP could not start or continue. Check the local session log and native publications.',
              file=sys.stderr)
        return 2
    return 0
