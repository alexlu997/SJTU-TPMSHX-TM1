"""Test client that checks each response against the installed protocol schema."""
from contextlib import contextmanager
from pathlib import Path
import struct
import subprocess
import sys
from time import monotonic, sleep
from uuid import uuid4

from tm1.applications.protocol import VERSION
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.envelope import notification, reply
from tm1.applications.protocol.framing import FrameDecoder, encode

ROOT = Path(__file__).resolve().parents[3]
HELLO = dict(client='tests', protocols=[VERSION])


class Client:
    def __init__(self, process, catalog):
        self.process = process
        self.catalog = catalog
        self.methods = {}
        self.events = []

    def send(self, method, params):
        identifier = uuid4().hex
        self.methods[identifier] = method
        self.process.stdin.write(encode(dict(jsonrpc='2.0', id=identifier, method=method, params=params)))
        self.process.stdin.flush()
        return identifier

    def read_frame(self):
        header = self.process.stdout.read(4)
        assert len(header) == 4, f'Worker exited with {self.process.poll()}'
        size, = struct.unpack('>I', header)
        decoder = FrameDecoder()
        message, = decoder.feed(header + self.process.stdout.read(size))
        decoder.finish()
        return message

    def validate(self, message):
        if 'method' in message:
            _, event = notification(message, {'job.event'}, self.catalog)
            self.events.append(event)
        elif message.get('id') is None:
            assert message.keys() == {'jsonrpc', 'id', 'error'} and message['jsonrpc'] == '2.0'
            assert type(message['error']['code']) is int
            data = message['error']['data']
            assert data.keys() == {'code', 'message', 'details'} and isinstance(data['details'], dict)
            assert isinstance(data['code'], str) and data['message'] == message['error']['message']
        else:
            identifier, failed, value = reply(message)
            method = self.methods.pop(identifier)
            if not failed:
                self.catalog.validate(method, 'result', value)
                if 'job_id' in value and 'route' in value:
                    self.catalog.validate(value['route'], 'outputs', value['outputs'])
        return message

    def call(self, method, params):
        identifier = self.send(method, params)
        message = self.response(identifier)
        assert 'result' in message, message
        return message['result']

    def response(self, identifier):
        message = self.validate(self.read_frame())
        while 'method' in message:
            message = self.validate(self.read_frame())
        assert message['id'] == identifier, message
        return message

    def wait_state(self, job_id, states, timeout=60):
        deadline = monotonic() + timeout
        while True:
            snapshot = self.call('job.status', dict(job_id=job_id))
            if snapshot['state'] in states:
                return snapshot
            assert monotonic() < deadline, snapshot
            sleep(.025)


@contextmanager
def worker(store, *, catalog=None, native_library=None, native_table_directory=None, executable=None, env=None,
           example_records=None):
    args = [executable or sys.executable, str(ROOT / 'main.py'), 'worker', '--job-store', str(store)]
    if example_records is not None:
        args.extend(('--example-records', str(example_records)))
    if native_library:
        args.extend(('--native-library', str(native_library)))
    if native_table_directory:
        args.extend(('--native-table-directory', str(native_table_directory)))
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as process:
        client = Client(process, catalog or Catalog())
        try:
            yield client
        finally:
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
            if process.stdout and not process.stdout.closed:
                process.stdout.close()
            assert process.wait(timeout=10) in (0, 2)
