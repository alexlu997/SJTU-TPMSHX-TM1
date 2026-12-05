"""Send framed read requests to one owned worker and match their replies."""
import asyncio
from contextlib import suppress
from uuid import uuid4

from tm1.applications.protocol import VERSION
from tm1.applications.protocol.envelope import reply
from tm1.applications.protocol.framing import FrameDecoder, ProtocolError, encode


class WorkerError(Exception):
    """Keep a worker diagnostic on the host side of the client boundary."""

    def __init__(self, diagnostic):
        super().__init__(diagnostic['code'])
        self.diagnostic = diagnostic


class WorkerClient:
    def __init__(self, process):
        self.process = process
        self.pending = {}
        self.failure = None
        self.reader = asyncio.create_task(self._receive())

    @classmethod
    async def start(cls, command, *, cwd, env, log):
        # Open the log before spawn to capture errors before the worker takes its pipes.
        with log.open('ab') as stderr:
            process = await asyncio.create_subprocess_exec(
                *command, cwd=cwd, env=env, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=stderr)
        return cls(process)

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
        """Close the input and fail all reads if this channel is unusable."""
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
