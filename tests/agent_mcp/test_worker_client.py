import asyncio
import sys
from unittest.mock import Mock

import pytest

from tm1.applications.protocol.envelope import request
from tm1.applications.protocol.framing import FrameDecoder, encode
from tm1.applications.worker.client import WorkerClient


def test_cancelled_and_timed_out_reads_do_not_receive_late_or_crossed_replies():
    async def exchange():
        pipe = asyncio.StreamReader()
        sent = asyncio.Queue()
        process = Mock(stdout=pipe)
        process.stdin.write = sent.put_nowait

        async def drain():
            pass

        process.stdin.drain = drain
        client = WorkerClient(process)

        async def next_id():
            message, = FrameDecoder().feed(await sent.get())
            return request(message)[0]

        def answer(identifier, value):
            pipe.feed_data(encode(dict(jsonrpc='2.0', id=identifier, result=value)))

        first = asyncio.create_task(client.call('model.tpms_point', {}))
        cancelled = await next_id()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        with pytest.raises(TimeoutError):
            await client.call('model.tpms_point', {}, timeout=0)
        expired = await next_id()
        reads = [asyncio.create_task(client.call('model.tpms_geometry', {})) for _ in range(2)]
        a, b = await next_id(), await next_id()
        assert len({cancelled, expired, a, b}) == 4
        for identifier, value in ((expired, 8), (b, 2), (cancelled, 9), (a, 1)):
            answer(identifier, value)
        assert await asyncio.gather(*reads) == [1, 2]
        broken = asyncio.create_task(client.call('model.tpms_point', {}))
        await next_id()
        pipe.feed_eof()
        with pytest.raises(ConnectionError):
            await broken
        with pytest.raises(ConnectionError):
            await client.hello()
        await client.reader
        assert not client.pending

    asyncio.run(exchange())


def test_process_loss_captures_early_stderr_and_reaps_its_worker(tmp_path):
    async def exchange():
        log = tmp_path / 'worker.log'
        worker = await WorkerClient.start(
            [sys.executable, '-I', '-c', 'import sys;print("early-worker-marker", file=sys.stderr);sys.exit(9)'],
            cwd=tmp_path, env={}, log=log)
        try:
            with pytest.raises((ConnectionError, OSError)):
                await worker.hello()
        finally:
            await worker.close()
        assert worker.process.returncode == 9
        assert 'early-worker-marker' in log.read_text(encoding='utf-8')

    asyncio.run(exchange())
