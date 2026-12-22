import asyncio
from collections import deque
from contextlib import suppress
from uuid import uuid4

from tm1.applications.protocol import VERSION
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.envelope import notification, reply
from tm1.applications.protocol.framing import FrameDecoder, ProtocolError, encode

_CLIENT_NOTIFICATIONS = {'job.event'}

class WorkerError(Exception):

    def __init__(self, diagnostic):
        super().__init__(diagnostic['code'])
        self.diagnostic = diagnostic

class WorkerClient:
    def __init__(self, process, *, on_event=None, max_events=256):
        self.process = process
        self.pending = {}
        self.failure = None
        self.on_event = on_event
        self.events = deque(maxlen=max_events)
        self._catalog = Catalog()
        self.reader = asyncio.create_task(self._receive())

    @classmethod
    async def start(cls, command, *, cwd, env, log, on_event=None, max_events=256):
        with log.open('ab') as stderr:
            process = await asyncio.create_subprocess_exec(
                *command, cwd=cwd, env=env, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=stderr)
        return cls(process, on_event=on_event, max_events=max_events)

    async def hello(self):
        return await self.call('protocol.hello', {'client': 'mcp', 'protocols': [VERSION]}, timeout=60)

    async def call(self, method, params, *, timeout=120):
        if self.failure is not None:
            raise ConnectionError('Worker channel closed') from self.failure
        identifier = uuid4().hex
        frame = encode(dict(jsonrpc='2.0', id=identifier, method=method, params=params))
        response = asyncio.get_running_loop().create_future()
        self.pending[identifier] = response
        try:
            async with asyncio.timeout(timeout):
                self.process.stdin.write(frame)
                await self.process.stdin.drain()
                return await response
        except OSError as error:
            if not isinstance(error, TimeoutError):
                self.disconnect(error)
            raise
        finally:
            self.pending.pop(identifier, None)
            if not response.done():
                response.cancel()
            elif not response.cancelled():
                response.exception()

    async def _receive(self):
        decoder = FrameDecoder()
        try:
            while chunk := await self.process.stdout.read(65536):
                for message in decoder.feed(chunk):
                    if isinstance(message, dict) and 'id' not in message and 'method' in message:
                        method, params = notification(message, _CLIENT_NOTIFICATIONS, self._catalog)
                        self.events.append((method, params))
                        if self.on_event is not None:
                            self.on_event(method, params)
                        continue
                    identifier, failed, value = reply(message)
                    waiting = self.pending.get(identifier)
                    if waiting is None or waiting.done():
                        continue  # A cancelled or timed-out read can still have a reply.
                    if failed:
                        waiting.set_exception(WorkerError(value))
                    else:
                        waiting.set_result(value)
            decoder.finish()
        except (OSError, ProtocolError) as error:
            self.disconnect(error)
        finally:
            self.disconnect(EOFError('End of worker output'))

    def disconnect(self, cause):
        if self.failure is None:
            self.failure = cause
            self.process.stdin.close()
            for response in self.pending.values():
                if not response.done():
                    response.set_exception(ConnectionError('Worker channel closed'))

    async def close(self):
        try:
            async with asyncio.timeout(10):
                if self.failure is None:
                    with suppress(OSError, WorkerError):
                        await self.call('sys.shutdown', {})
                self.process.stdin.close()
                await self.process.wait()
        except TimeoutError:
            self.process.stdin.close()
            if self.process.returncode is None:
                with suppress(ProcessLookupError):
                    self.process.kill()
            await self.process.wait()
        finally:
            await self.reader
