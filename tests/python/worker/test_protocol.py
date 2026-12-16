import dataclasses
from io import BytesIO
import json
import struct

import pytest
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.envelope import FROM_CHILD, TO_CHILD, notification, private_notifications
from tm1.applications.protocol.framing import FrameDecoder, MAX_FRAME, ProtocolError, encode
from tm1.data_types import compute_config as configs
from .client import HELLO, ROOT, worker


def test_fragmented_and_maximum_frame():
    frame = encode('a' * (MAX_FRAME - 2))
    decoder = FrameDecoder()
    assert len(frame) == MAX_FRAME + 4
    for chunk in (frame[:1], frame[1:3], frame[3:16]):
        assert list(decoder.feed(chunk)) == []
    exact_integer = 2**53 + 1
    assert list(decoder.feed(frame[16:] + encode('水') + encode(exact_integer))) == [
        'a' * (MAX_FRAME - 2), '水', exact_integer]
    decoder.finish()
    with pytest.raises(ProtocolError):
        encode('x' * MAX_FRAME)
    with pytest.raises(ValueError):
        encode(float('nan'))


@pytest.mark.parametrize('payload,number,code', [
    (b'', -32600, 'protocol.bad_frame'), (MAX_FRAME + 1, -32600, 'protocol.frame_too_large'),
    (None, -32600, 'protocol.bad_frame'), (b'"\xff"', -32700, 'protocol.bad_frame'),
    (b'1e400', -32700, 'protocol.bad_frame'), (b'NaN', -32700, 'protocol.bad_frame'),
    (b'1' + b'0' * 400, -32700, 'protocol.bad_frame'),
    (b'42', -32600, 'protocol.bad_frame'), (b'{"jsonrpc":"2.0","method":"sys.shutdown"}', -32600, 'protocol.bad_frame'),
])
def test_client_channel_errors_close(tmp_path, payload, number, code):
    with worker(tmp_path) as client:
        if payload is None:
            data = b'\x00\x00\x00\x02x'
        elif isinstance(payload, int):
            data = struct.pack('>I', payload)
        else:
            data = struct.pack('>I', len(payload)) + payload
        client.process.stdin.write(data)
        client.process.stdin.close()
        msg = client.validate(client.read_frame())
        assert msg['id'] is None
        assert (msg['error']['code'], msg['error']['data']['code']) == (number, code)
        assert client.process.wait(timeout=10) == 2


def test_unknown_method_invalid_arguments_and_version(tmp_path):
    with worker(tmp_path) as client:
        for method, params, number in [('child.ready', {}, -32601), ('protocol.hello', {'client': True}, -32602),
                                       ('protocol.hello', dict(HELLO, protocols=['old']), -32000)]:
            identifier = client.send(method, params)
            msg = client.validate(client.read_frame())
            assert msg['id'] == identifier and msg['error']['code'] == number
            if number == -32601:
                assert msg['error']['data']['code'] == 'protocol.invalid_arguments'
            if number == -32602:
                assert msg['error']['data']['details']['path'].startswith('params')
        assert msg['error']['data']['code'] == 'protocol.version_unsupported'
        assert client.process.wait(timeout=10) == 2


def test_schema_files_and_config_mapping():
    catalog = Catalog()
    schema_dir = ROOT / 'python/applications/protocol/schemas/v1'
    names = sorted(p.stem for p in (schema_dir / 'public').glob('*.json'))
    assert names == sorted([*catalog.operations, 'job.event'])
    assert set(catalog.operations) == {'protocol.hello', 'model.tpms_geometry', 'model.suggest_grid',
                                       'model.tpms_point', 'case.resolve_inlet_flow', 'case.preflight',
                                       'design.sensitivity_sweep', 'optimization.load_design', 'job.submit', 'job.status', 'job.events',
                                       'job.pause', 'job.cancel', 'record.list', 'record.read'}
    assert {p.stem for p in (schema_dir / 'private').glob('*.json')} == {'sys.shutdown', *TO_CHILD, *FROM_CHILD}
    assert catalog.routes == ['optimization.export_ntop', 'optimization.fine_check', 'optimization.repeat',
                              'optimization.resume', 'optimization.study', 'quick_design.search', 'run.full', 'run.resume']
    for method in [*catalog.operations, *catalog.routes]:
        assert callable(catalog.handler(method))
    def check_units(node, siblings=None):
        if isinstance(node, list):
            for item in node:
                check_units(item, siblings)
        if not isinstance(node, dict):
            return
        types = node.get('type', [])
        if types == 'number' or isinstance(types, list) and 'number' in types:
            assert ('x-unit' in node) != ('x-unit-from' in node)
            if 'x-unit' in node:
                assert isinstance(node['x-unit'], str) and node['x-unit'].strip()
            else:
                sibling = siblings[node['x-unit-from']]
                assert sibling.get('type') == 'string' or (
                    'enum' in sibling and any(isinstance(unit, str) for unit in sibling['enum'])
                    and all(unit is None or isinstance(unit, str) for unit in sibling['enum']))
        for key, value in node.items():
            if key == 'properties':
                for child in value.values():
                    check_units(child, value)
            elif key in ('anyOf', 'oneOf', 'allOf'):
                check_units(value, siblings)
            else:
                check_units(value)

    for file in schema_dir.glob('*/*.json'):
        check_units(json.loads(file.read_text(encoding='utf-8')))
    schema = json.loads((schema_dir / 'common/compute_config.json').read_text(encoding='utf-8'))
    for cls in vars(configs).values():
        if dataclasses.is_dataclass(cls) and isinstance(cls, type) and cls.__module__ == configs.__name__:
            assert set(schema['$defs'][cls.__name__]['properties']) == {field.name for field in dataclasses.fields(cls)}
    config = configs.ComputeConfig().to_dict()
    catalog.validate('case.preflight', 'params', {'config': config})
    selection = dict(study_dir='study', design_index=0, current_config=config)
    for part, example in [('params', selection), ('result', {'config': config})]:
        catalog.validate('optimization.load_design', part, example)
        with pytest.raises(ProtocolError):
            catalog.validate('optimization.load_design', part, dict(example, unexpected=True))
    param_selection = dict(selection, condition_id='C1', grid='fine')
    param_result = dict(
        config=config, condition_id='C1', grid='fine',
        design_variant='rounded', rounding_applied=True,
        raw_x_decision=[6.05, 0.325], rounded_x_decision=[6.1, 0.35],
        low_re_heat_share={'A': 0.0, 'B': 0.0},
        point_verification_status='passed_formal', recommendation_track='formal',
        verification_coverage='partial', is_recommended=True, is_verified_pareto=True,
        is_coarse_pareto=True, is_formal_coarse_pareto=True,
    )
    catalog.validate('optimization.load_design', 'params', param_selection)
    catalog.validate('optimization.load_design', 'result', param_result)
    with pytest.raises(ProtocolError):
        catalog.validate('optimization.load_design', 'params', dict(selection, grid='medium'))
    study = dict(config=config, conditions=None, field_spec={}, method='sobol', n_init=2, n_iter=0,
                 q_batch=1, seed=7, mass_requirements=None, output_dir='new')
    study_files = dict(input='optimization-input.json', report='optimization.json')
    catalog.validate('optimization.study', 'args', dict(study, allow_low_re_corners=True, max_low_re_heat_share=.03))
    for invalid in (dict(allow_low_re_corners=1), dict(max_low_re_heat_share=-.01),
                    dict(max_low_re_heat_share=1.01), dict(max_low_re_heat_share=True)):
        with pytest.raises(ProtocolError):
            catalog.validate('optimization.study', 'args', dict(study, **invalid))
    param_study = dict(
        format='optimization_parametric_v1',
        config=config,
        conditions=None,
        parametric_space=dict(
            variables=['L_dom_m', 'H_dom_m'],
            bounds=[[0.7, 1.3], [0.35, 0.65]],
            port_template='full_open',
            arrangement='cross',
        ),
        parametric_requirements=dict(
            objective_mode='pareto_q_dp',
            conditions={'current': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}},
        ),
        method='qlognehvi',
        n_init=2,
        n_iter=1,
        q_batch=1,
        seed=7,
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
        allow_nu_re_extrapolation=False,
        output_dir='new',
    )
    catalog.validate('optimization.study', 'args', param_study)
    # Old PR 4b 0.05 value and omitted max_low_re_heat_share both validate on parametric path.
    catalog.validate('optimization.study', 'args', dict(param_study, max_low_re_heat_share=0.05))
    catalog.validate('optimization.study', 'args', {k: v for k, v in param_study.items() if k != 'max_low_re_heat_share'})
    catalog.validate('optimization.study', 'args', dict(
        param_study,
        fine_check=dict(enabled=True, k_fine=3, max_extra_after_flips=2, fine_metric_tol=0.01),
    ))
    for bad_param in (
        dict(param_study, field_spec={}),
        dict(param_study, mass_requirements=None),
        dict(param_study, max_low_re_heat_share=1.01),
        dict(param_study, max_low_re_heat_share=-0.01),
        dict(param_study, max_low_re_heat_share=True),
        dict(param_study, allow_nu_re_extrapolation=True),
        dict(param_study, method='qlognparego'),
        dict(param_study, fine_check=dict(enabled=True, fine_metric_tol=0.02)),
        dict(param_study, fine_check=dict(enabled=True, k_fine=True)),
        dict(param_study, fine_check=dict(enabled=True, k_fine=4)),
        dict(param_study, fine_check=dict(enabled=True, max_extra_after_flips=3)),
        dict(param_study, fine_check=dict(enabled=True, k_fine=3, max_extra_after_flips=2, max_fine_checks=6)),
        dict(study, parametric_space=param_study['parametric_space']),
    ):
        with pytest.raises(ProtocolError):
            catalog.validate('optimization.study', 'args', bad_param)
    fc_args = dict(study_dir='study', mode='single', design_index=0, output_dir='out', expected_revision=0,
                   fine_grid=[16, 12, 8], fine_metric_tol=0.01, workers=1)
    fc_outputs = dict(report='out/optimization.json', fine_check='out/fine_checks/design_0000/fine_check.json')
    catalog.validate('optimization.fine_check', 'args', fc_args)
    catalog.validate('optimization.fine_check', 'outputs', fc_outputs)
    for bad_fc in (
        dict(fc_args, design_index=0.0),
        dict(fc_args, fine_metric_tol=0.02),
        dict(fc_args, mode='auto', design_index=None, k_fine=4),
        dict(fc_args, mode='auto', design_index=None, max_extra_after_flips=3),
        dict(fc_args, unexpected=True),
    ):
        with pytest.raises(ProtocolError):
            catalog.validate('optimization.fine_check', 'args', bad_fc)
    export = dict(study_dir='study', design_index=1, out_parent='parent', counts=[2, 3])
    export_files = dict(directory='new', csv_L='Lfield.csv', csv_t='tfield.csv', csv_geometry='geometry.csv',
                        csv_controls='controls.csv', provenance='provenance.json')
    for route, args, outputs in [('optimization.study', study, study_files),
                                 ('optimization.resume', dict(checkpoint_file='optimization.json', output_dir='new'), study_files),
                                 ('optimization.repeat', dict(input_file='optimization-input.json', output_dir='new'), study_files),
                                 ('optimization.export_ntop', export, export_files)]:
        for part, example in [('args', args), ('outputs', outputs)]:
            catalog.validate(route, part, example)
            with pytest.raises(ProtocolError):
                catalog.validate(route, part, dict(example, unexpected=True))
    for method, part, wrong in [('optimization.load_design', 'params', dict(selection, design_index=2.0)),
                                ('optimization.study', 'args', dict(study, workers=2.0)),
                                ('optimization.export_ntop', 'args', dict(export, counts=[2, 3.0]))]:
        with pytest.raises(ProtocolError):
            catalog.validate(method, part, wrong)
    for route, args in (('run.full', dict(config=config, output_dir='output')),
                        ('run.resume', dict(checkpoint_file='checkpoint.h5', output_dir='next'))):
        for part, example in [('args', args), ('outputs', {'result': 'results.h5'})]:
            catalog.validate(route, part, example)
            with pytest.raises(ProtocolError):
                catalog.validate(route, part, dict(example, unexpected=True))
    search = dict(cases_file='cases.csv', mode='auto', arrangement='cross', cell=None,
                  nodes=dict(topologies=['Diamond'], L_cell_mm=[], t_wall_mm=[.4]), refine=False,
                  rho_s_kg_m3=7900., k_s_W_mK=16., prop_model='mean', height_m=None, jobs=None, output_dir='new')
    for part, example in [('args', search), ('outputs', {'record': 'quick_design.json'})]:
        catalog.validate('quick_design.search', part, example)
        with pytest.raises(ProtocolError):
            catalog.validate('quick_design.search', part, dict(example, unexpected=True))
    workbook = {key: value for key, value in search.items() if key != 'output_dir'}
    catalog.validate('quick_design.search', 'args', dict(workbook, workbook_file='a.xlsx'))
    # An integer field takes a Python int only: 2.0 would reach joblib and RunControl as a float.
    for wrong in (dict(search, output_dir=None), dict(search, workbook_file='a.xlsx'), dict(search, jobs=0),
                  dict(search, jobs=2.0), dict(search, jobs=True), dict(search, refine=1), workbook):
        with pytest.raises(ProtocolError):
            catalog.validate('quick_design.search', 'args', wrong)
    job = {'job_id': 'one'}
    with pytest.raises(ProtocolError):
        catalog.validate('job.submit', 'params', dict(route='run.full', idempotency_key='key', args={}, cpu_limit=2.0))
    for method, params in (
            ('job.submit', dict(route='run.full', idempotency_key='key', args={}, cpu_limit=None)),
            ('job.events', dict(job, after_seq=0, until_seq=2, limit=100)),
            ('job.status', job), ('job.pause', job), ('job.cancel', job)):
        catalog.validate(method, 'params', params)
        with pytest.raises(ProtocolError):
            catalog.validate(method, 'params', dict(params, unexpected=True))
    config['solver']['outer_tol_K'] = True
    with pytest.raises(ProtocolError):
        catalog.validate('case.preflight', 'params', {'config': config})


def test_fixed_port_counts_cross_the_preflight_and_run_boundaries():
    from tests.python.cases_3d import air_air_config

    catalog = Catalog()
    cfg = air_air_config()
    cfg.flags.fixed_port_x_cells = (2, 3, 5, 3, 2)
    doc = cfg.to_dict()
    catalog.validate('case.preflight', 'params', {'config': doc})
    catalog.validate('run.full', 'args', {'config': doc, 'output_dir': 'out'})
    for cells in ([2, 3, 5, 3], [1, 4, 5, 3, 2], [2, True, 5, 3, 2], [2, 3., 5, 3, 2]):
        bad = dict(doc, flags=dict(doc['flags'], fixed_port_x_cells=cells))
        with pytest.raises(ProtocolError):
            catalog.validate('case.preflight', 'params', {'config': bad})
    doc['flags']['port_wall_refine'] = True
    with pytest.raises(ProtocolError):
        catalog.validate('run.full', 'args', {'config': doc, 'output_dir': 'out'})


def test_private_and_event_examples():
    catalog = Catalog()
    examples = {
        'child.start': dict(pause_requested=False, cancel_requested=False,
                            host=dict(native_library='selected', native_table_directory=None)),
        'child.pause': {}, 'child.cancel': {}, 'child.ready': {}, 'child.terminal': {},
        'child.event': dict(type='progress', data={'percent': 2}),
        'job.event': dict(job_id='a', seq=1, time_utc='2026-11-29T00:00:00Z', type='warning',
                          data=dict(code=None, message='range', details={})),
    }
    for method, params in examples.items():
        direction = {'job.event'} if method == 'job.event' else TO_CHILD if method in TO_CHILD else FROM_CHILD
        message = dict(jsonrpc='2.0', method=method, params=params)
        assert notification(message, direction, catalog) == (method, params)
        with pytest.raises(ProtocolError):
            notification(dict(message, params=dict(params, unexpected=True)), direction, catalog)
    reader = BytesIO(encode(dict(jsonrpc='2.0', method='child.ready', params={})))
    with pytest.raises(ProtocolError):
        list(private_notifications(reader, TO_CHILD, catalog))
    assert reader.closed
    catalog.validate('sys.shutdown', 'params', {})
    with pytest.raises(ProtocolError):
        catalog.validate('sys.shutdown', 'params', {'unexpected': 1})


def test_followup_item1_fine_dp_metric_tol_route_schemas():
    """Item 1: route schemas accept fine_dp_metric_tol in (0, 0.02] and reject > 0.02 or <= 0."""
    catalog = Catalog()
    catalog.validate('optimization.fine_check', 'args', {
        'study_dir': 'study',
        'mode': 'auto',
        'fine_metric_tol': 0.01,
        'fine_dp_metric_tol': 0.02,
    })
    for bad in (0.0, -0.01, 0.021, True):
        with pytest.raises(ProtocolError):
            catalog.validate('optimization.fine_check', 'args', {
                'study_dir': 'study',
                'mode': 'auto',
                'fine_dp_metric_tol': bad,
            })

    # Verify all three route schemas carry fine_dp_metric_tol default=0.02 and maximum=0.02.
    routes_dir = ROOT / 'python' / 'applications' / 'protocol' / 'schemas' / 'v1' / 'routes'
    fc_route = json.loads((routes_dir / 'optimization.fine_check.json').read_text(encoding='utf-8'))['$defs']['args']['properties']
    opt_study_fc = json.loads((routes_dir / 'optimization.study.json').read_text(encoding='utf-8'))['$defs']['parametric_fine_check']['properties']
    qd_v3d = json.loads((routes_dir / 'quick_design.search.json').read_text(encoding='utf-8'))['$defs']['verify_3d_options']['properties']
    for props in (fc_route, opt_study_fc, qd_v3d):
        assert props['fine_dp_metric_tol']['maximum'] == 0.02
        assert props['fine_dp_metric_tol']['default'] == 0.02
        assert props['fine_metric_tol']['maximum'] == 0.01

    # Validate real route payloads for quick_design.search and optimization.study fine_dp_metric_tol.
    qd_base = {'screening_record': 'quick_design.json', 'output_dir': 'out', 'verify_3d': {'enabled': True}}
    catalog.validate('quick_design.search', 'args', {**qd_base, 'verify_3d': {'enabled': True, 'fine_dp_metric_tol': 0.02}})
    catalog.validate('quick_design.search', 'args', {**qd_base, 'verify_3d': {'enabled': True, 'fine_dp_metric_tol': 0.005}})
    for bad in (0.0, 0.021, True):
        with pytest.raises(ProtocolError):
            catalog.validate('quick_design.search', 'args', {**qd_base, 'verify_3d': {'enabled': True, 'fine_dp_metric_tol': bad}})

    opt_study_base = {
        'format': 'optimization_parametric_v1',
        'config': configs.ComputeConfig().to_dict(),
        'conditions': None,
        'parametric_space': {'variables': ['L_cell_mm', 't_wall_mm'], 'bounds': [[4.0, 8.0], [0.3, 0.6]]},
        'parametric_requirements': {
            'objective_mode': 'pareto_q_dp',
            'conditions': {'C1': {'dP_A_max_Pa': 50000.0, 'dP_B_max_Pa': 50000.0}},
        },
        'method': 'sobol',
        'n_init': 2,
        'n_iter': 0,
        'q_batch': 1,
        'seed': 7,
        'output_dir': 'out',
    }
    catalog.validate('optimization.study', 'args', {**opt_study_base, 'fine_check': {'enabled': True, 'fine_dp_metric_tol': 0.02}})
    catalog.validate('optimization.study', 'args', {**opt_study_base, 'fine_check': {'enabled': True, 'fine_dp_metric_tol': 0.005}})
    for bad in (0.0, 0.021, True):
        with pytest.raises(ProtocolError):
            catalog.validate('optimization.study', 'args', {**opt_study_base, 'fine_check': {'enabled': True, 'fine_dp_metric_tol': bad}})


def test_followup_r3_l3_protocol_failure_summary_counter_names():
    """r3 R2-L3: docs/protocol.md lists all six exact failure_model_summary iteration counter keys."""
    text = (ROOT / 'docs' / 'protocol.md').read_text(encoding='utf-8')
    for key in (
        'trigger_active_iterations',
        'active_iterations',
        'no_fittable_channel_iterations',
        'margin_active_iterations',
        'residual_active_iterations',
        'fallback_iterations',
    ):
        assert f'`{key}`' in text
