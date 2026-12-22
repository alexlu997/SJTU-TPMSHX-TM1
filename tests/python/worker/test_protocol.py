import struct

import pytest
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.framing import FrameDecoder, MAX_FRAME, ProtocolError, encode
from tm1.data_types import compute_config as configs

from .client import HELLO, worker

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

def test_catalog_handlers_and_validation():
    catalog = Catalog()
    assert set(catalog.operations) == {
        'protocol.hello', 'model.tpms_geometry', 'model.suggest_grid',
        'model.tpms_point', 'case.resolve_inlet_flow', 'case.preflight',
        'case.preview_grid', 'geometry.export_lattice_mesh',
        'design.sensitivity_sweep', 'optimization.load_design',
        'job.submit', 'job.status', 'job.events', 'job.pause', 'job.cancel',
        'result.export_field_block', 'result.export_surface_mesh', 'result.release_block',
    }
    assert catalog.routes == [
        'optimization.export_ntop', 'optimization.fine_check', 'optimization.repeat',
        'optimization.resume', 'optimization.study', 'quick_design.search', 'run.full', 'run.resume',
    ]
    for method in [*catalog.operations, *catalog.routes]:
        assert callable(catalog.handler(method))
    config = configs.ComputeConfig().to_dict()
    catalog.validate('case.preflight', 'params', {'config': config})
    with pytest.raises(ProtocolError):
        catalog.validate('case.preflight', 'params', {})
    with pytest.raises(ProtocolError):
        catalog.validate('case.preflight', 'params', {'config': {'x': float('nan')}})
