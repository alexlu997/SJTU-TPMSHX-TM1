import asyncio
from dataclasses import asdict
from io import BytesIO
from queue import Queue
from unittest.mock import AsyncMock

import pytest

from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.framing import FrameDecoder, ProtocolError, encode
from tm1.applications.protocol.tool_projection import ToolScope, project_tools
from tm1.applications.worker.control import _read
from tm1.file_io.config_io import load_config
from .client import ROOT

GEOMETRY = 'model.tpms_geometry'
POINT = 'model.tpms_point'
CELL_NUMBERS = ('L_cell_mm', 't_wall_mm', 'k_s_W_mK')
CONDITIONS = ('u_mps', 'T_in_K', 'P_in_Pa')
CELL = ('topology', *CELL_NUMBERS)
INLET = (*CELL, 'fluid', *CONDITIONS)


@pytest.fixture
def public_case():
    config = load_config(ROOT / 'examples/three_module/air_2d.json')
    scope = {GEOMETRY: ToolScope(CELL, {'geometry_model': 'tpms'}),
             POINT: ToolScope(INLET, dict(co2_geometry=False, df_mode=config.df_mode, sco2_nu=asdict(config.sco2_nu)))}
    cell = {key: getattr(config.geometry, key) for key in CELL_NUMBERS}
    cell['topology'] = config.geometry.tpms
    points = [dict(cell, fluid=side.type, u_mps=side.u_mps, T_in_K=side.T_in_K, P_in_Pa=side.P_in_Pa)
              for side in (config.fluid_A, config.fluid_B)]
    return scope, cell, points


def test_projection_uses_the_declared_live_scope_and_catalog_schemas(public_case):
    scope, cell, points = public_case
    catalog = Catalog()
    tools = project_tools(catalog, catalog.operations, scope)
    assert list(tools) == ['tm1_model_tpms_geometry', 'tm1_model_tpms_point']
    assert list(project_tools(catalog, [POINT, 'job.submit'], scope)) == ['tm1_model_tpms_point']
    assert not project_tools(catalog, catalog.operations, {})
    for tool in tools.values():
        assert tool.read_only
        owner = catalog.schemas[tool.method]
        assert tool.description == owner['description']
        for part, schema in [('params', tool.input_schema), ('result', tool.output_schema)]:
            source = owner['$defs'][part]
            expected = scope[tool.method].visible if part == 'params' else source['required']
            assert schema['required'] == list(expected)
            assert schema['properties'].keys() == set(expected)
            assert schema['additionalProperties'] is False
            for key, prop in schema['properties'].items():
                original = source['properties'][key]
                if '$ref' in original:
                    original = catalog.registry.resolver(owner['$id']).lookup(original['$ref']).contents
                assert prop['description']
                for constraint in ('type', 'enum', 'exclusiveMinimum', 'minItems', 'maxItems'):
                    assert prop.get(constraint) == original.get(constraint)
                if 'x-unit' in original:
                    assert f"[{original['x-unit']}]" in prop['description']
                if 'items' in original:
                    assert prop['items']['type'] == original['items']['type']
                    assert f"[{original['items']['x-unit']}]" in prop['items']['description']
            assert all(key not in str(schema) for key in ('x-', 'tm1:', '$id', '$defs', '$ref'))
    geometry, point = tools.values()
    assert geometry.parameters(cell) == dict(cell, geometry_model='tpms')
    for args in [*points, dict(points[1], topology='Diamond', fluid='water'), dict(points[0], T_in_K=450)]:
        assert point.parameters(args) == dict(args, **scope[POINT].hidden)
    for size in (7, 7.0):
        args = geometry.parameters(dict(cell, L_cell_mm=size))
        assert type(args['L_cell_mm']) is type(size)

    # The catalog rejects a bad host default after the visible input passes.
    bad_scope = {**scope, GEOMETRY: ToolScope(CELL, {'geometry_model': 'unknown'})}
    with pytest.raises(ProtocolError, match='params.geometry_model'):
        project_tools(catalog, [GEOMETRY], bad_scope)['tm1_model_tpms_geometry'].parameters(cell)


def test_direct_call_checks_the_input_and_worker_reply(public_case):
    scope, cell, _ = public_case
    catalog = Catalog()
    tool = project_tools(catalog, catalog.operations, scope)['tm1_model_tpms_geometry']
    read = AsyncMock(return_value={key: 1. for key in tool.output_schema['required']})
    with pytest.raises(ProtocolError):
        asyncio.run(tool.call(dict(cell, t_wall_mm=0), read))
    for number in (float('nan'), float('inf'), float('-inf')):
        with pytest.raises(ProtocolError) as error:
            asyncio.run(tool.call(dict(cell, L_cell_mm=number), read))
        assert (error.value.number, error.value.data['code'], error.value.data['details']['path']) == (
            -32602, 'protocol.invalid_arguments', 'params.L_cell_mm')
    read.assert_not_awaited()
    assert asyncio.run(tool.call(cell, read)) == read.return_value
    read.assert_awaited_once_with(GEOMETRY, dict(cell, geometry_model='tpms'))
    read.return_value = {}
    with pytest.raises(ProtocolError, match='result'):
        asyncio.run(tool.call(cell, read))


def test_projection_resolves_local_references_and_rejects_name_collisions(public_case):
    scope, _, points = public_case
    catalog = Catalog()
    duplicate = {GEOMETRY: ToolScope((*CELL, 'topology'), scope[GEOMETRY].hidden)}
    with pytest.raises(ValueError, match='Duplicate visible field'):
        project_tools(catalog, catalog.operations, duplicate)
    # Expose the referenced object in this test to check its nested constraints and units.
    scope[POINT] = ToolScope((*INLET, 'sco2_nu'), {'co2_geometry': False, 'df_mode': 'cfd_smooth'})
    tool = project_tools(catalog, [POINT], scope)['tm1_model_tpms_point']
    projected = tool.input_schema['properties']['sco2_nu']
    assert '$ref' not in str(projected) and 'x-unit' not in str(projected)
    assert 'alpha_D' in str(projected) and '[1]' in str(projected)
    with pytest.raises(ProtocolError, match='params.sco2_nu'):
        tool.parameters(dict(points[0], sco2_nu={}))
    catalog.schemas[POINT]['x-tm1-tool'] = catalog.schemas[GEOMETRY]['x-tm1-tool']
    with pytest.raises(ValueError, match='Duplicate public tool name'):
        project_tools(catalog, catalog.operations, scope)


def test_projected_input_rejects_invalid_and_hidden_arguments(public_case):
    scope, cell, points = public_case
    catalog = Catalog()
    for tool in project_tools(catalog, catalog.operations, scope).values():
        args = cell if tool.method == GEOMETRY else points[0]
        bad = [None, [], {}, dict(args, L_cell_mm=True), dict(args, L_cell_mm='7'),
               dict(args, topology='other'), dict(args, extra=0)]
        bad.extend({k: v for k, v in args.items() if k != field} for field in args)
        bad.extend(dict(args, **{field: value}) for field, value in scope[tool.method].hidden.items())
        for value in bad:
            with pytest.raises(ProtocolError) as rejected:
                tool.parameters(value)
            assert rejected.value.data['code'] == 'protocol.invalid_arguments'


def test_nine_scalar_bounds_reject_before_worker_dispatch(public_case):
    scope, cell, points = public_case
    catalog = Catalog()
    frames = []
    fields = []
    for method, args in [(GEOMETRY, cell), (POINT, points[0])]:
        params = dict(args, **scope[method].hidden)
        for field in (CELL_NUMBERS if method == GEOMETRY else (*CELL_NUMBERS, *CONDITIONS)):
            catalog.validate(method, 'params', dict(params, **{field: .0001}))
            for value in [0, -1]:
                invalid = dict(params, **{field: value})
                with pytest.raises(ProtocolError) as rejected:
                    catalog.validate(method, 'params', invalid)
                path = 'params.' + field
                assert (rejected.value.number, rejected.value.data['details']['path']) == (-32602, path)
                frames.append(encode(dict(jsonrpc='2.0', id=str(len(fields)), method=method, params=invalid)))
                fields.append(path)
    # The real worker reader sends only error replies. No request enters the handler queue.
    events = Queue()
    _read(BytesIO(b''.join(frames)), catalog, events)
    assert len(fields) == 18
    for i, path in enumerate(fields):
        kind, frame = events.get_nowait()
        assert kind == 'reply'
        reply, = FrameDecoder().feed(frame)
        error = reply['error']
        assert (reply['id'], error['code'], error['data']['code'], error['data']['details']['path']) == (
            str(i), -32602, 'protocol.invalid_arguments', path)
    assert events.get_nowait() == ('eof', (0, None)) and events.empty()
