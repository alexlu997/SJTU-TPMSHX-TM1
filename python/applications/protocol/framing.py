"""Read and write length-prefixed UTF-8 JSON."""
import json
import math
import struct

MAX_FRAME = 16 * 1024 * 1024


class ProtocolError(ValueError):
    def __init__(self, number, code, message, **details):
        super().__init__(message)
        self.number = number
        self.data = dict(code=code, message=message, details=details)

    def reply(self, request_id):
        return error_reply(request_id, self.number, self.data)


def error_reply(request_id, number, data):
    return dict(jsonrpc='2.0', id=request_id,
                error=dict(code=number, message=data['message'], data=data))


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('JSON number must be finite')
    return number


def _integer(value):
    _finite(value)
    return int(value)


def decode_json(payload):
    """Read UTF-8 JSON and require finite numbers."""
    return json.loads(payload.decode('utf-8'), parse_constant=_finite, parse_float=_finite,
                      parse_int=_integer)


def json_bytes(message):
    return json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode(
        'utf-8', 'backslashreplace')


def encode(message):
    data = json_bytes(message)
    if len(data) > MAX_FRAME:
        raise ProtocolError(-32603, 'protocol.frame_too_large', 'Frame exceeds 16 MiB')
    return struct.pack('>I', len(data)) + data


class FrameDecoder:
    """Yield complete messages in order. Keep the incomplete tail between reads."""

    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data):
        self.buffer.extend(data)
        while len(self.buffer) >= 4:
            length, = struct.unpack_from('>I', self.buffer)
            if length == 0:
                raise ProtocolError(-32600, 'protocol.bad_frame', 'Empty frame')
            if length > MAX_FRAME:
                raise ProtocolError(-32600, 'protocol.frame_too_large', 'Frame exceeds 16 MiB')
            if len(self.buffer) < 4 + length:
                return
            payload = self.buffer[4:4 + length]
            del self.buffer[:4 + length]
            try:
                yield decode_json(payload)
            except (ValueError, RecursionError) as exc:
                raise ProtocolError(-32700, 'protocol.bad_frame', str(exc)) from exc

    def finish(self):
        if self.buffer:
            raise ProtocolError(-32600, 'protocol.bad_frame', 'End of pipe inside a frame')


def read_frames(reader):
    decoder = FrameDecoder()
    while chunk := reader.read(65536):
        yield from decoder.feed(chunk)
    decoder.finish()
