import time

import pytest

from autofusex.workloads.fuzz.scheduling.compiled_queue import CompiledArtifactQueue, QueueFull


def test_compiled_queue_is_bounded_and_fifo(tmp_path):
    q = CompiledArtifactQueue(tmp_path / 'compiled.sqlite', max_items=1)
    first = {'artifact': 'a.npz', 'backend': 'af-mlir'}
    identity = q.put(first)
    with pytest.raises(QueueFull):
        q.put({'artifact': 'b.npz'})
    item = q.claim('consumer-1')
    assert item['id'] == identity and item['metadata'] == first
    assert q.ack(identity, 'consumer-1')
    assert q.claim('consumer-1') is None


def test_expired_claim_is_recovered(tmp_path):
    q = CompiledArtifactQueue(tmp_path / 'compiled.sqlite', lease_seconds=.01)
    identity = q.put({'artifact': 'a.npz'})
    assert q.claim('dead-consumer')['id'] == identity
    time.sleep(.03)
    item = q.claim('live-consumer')
    assert item['id'] == identity
    assert q.requeue(identity, 'live-consumer')
