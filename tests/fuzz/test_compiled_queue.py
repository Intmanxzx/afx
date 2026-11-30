import time

import pytest

from autofusex.workloads.fuzz.scheduling.compiled_queue import CompiledArtifactQueue, QueueFull
from autofusex.workloads.fuzz.scheduling.stages import can_split_backend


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


def test_split_requires_transferable_compilation():
    assert not can_split_backend(type('C', (), {'independent_compile': True, 'transferable_compilation': False})())
    assert can_split_backend(type('C', (), {'independent_compile': True, 'transferable_compilation': True})())


def test_torch_adapter_does_not_claim_npu_standalone_support(monkeypatch):
    from autofusex.contracts.execution import ExecutionConfig
    from autofusex.workloads.fuzz.torch_backend import TorchAdapter
    adapter = TorchAdapter(ExecutionConfig('af-mlir', 'npu:0', 1))
    assert not adapter.capabilities.transferable_compilation
