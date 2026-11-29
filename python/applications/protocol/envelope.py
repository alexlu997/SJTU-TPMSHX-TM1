"""Check the message direction and the JSON-RPC envelope."""
from .framing import ProtocolError, read_frames


def _invalid():
    raise ProtocolError(-32600, 'protocol.bad_frame', 'Invalid JSON-RPC message')


def request(message):
    if (not isinstance(message, dict) or message.get('jsonrpc') != '2.0'
            or not isinstance(message.get('id'), str) or not isinstance(message.get('method'), str)
            or message.keys() - {'jsonrpc', 'method', 'id', 'params'}):
        _invalid()
    return message['id'], message['method'], message.get('params', {})


def reply(message):
    if not isinstance(message, dict) or message.get('jsonrpc') != '2.0' or not isinstance(message.get('id'), str):
        _invalid()
    if message.keys() == {'jsonrpc', 'id', 'result'}:
        return message['id'], False, message['result']
    if message.keys() == {'jsonrpc', 'id', 'error'}:
        error = message['error']
        if (isinstance(error, dict) and type(error.get('code')) is int and isinstance(error.get('message'), str)
                and isinstance(data := error.get('data'), dict) and isinstance(data.get('code'), str)
                and isinstance(data.get('message'), str) and isinstance(data.get('details'), dict)):
            return message['id'], True, data
    _invalid()


def notification(message, methods, catalog):
    if (not isinstance(message, dict) or message.get('jsonrpc') != '2.0'
            or message.keys() != {'jsonrpc', 'method', 'params'}
            or not isinstance(message['method'], str) or message['method'] not in methods):
        _invalid()
    catalog.validate(message['method'], 'params', message['params'])
    return message['method'], message['params']


TO_CHILD = {'child.start', 'child.pause', 'child.cancel'}
FROM_CHILD = {'child.ready', 'child.event', 'child.terminal'}


def private_notifications(reader, methods, catalog):
    """Close this input on EOF or on the first invalid private message."""
    with reader:
        for message in read_frames(reader):
            yield notification(message, methods, catalog)
