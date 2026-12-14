"""Bounded runtime reuse must not depend on worker creation order."""
from types import SimpleNamespace

from autofusex.execution.scheduling.budgets import Budget
from autofusex.workloads.fuzz.scheduling.pool import Pool


def worker(key, last_used, *, busy=False, dead=False):
    return dict(key=key, last_used=last_used, busy=busy,
                child=SimpleNamespace(poll=lambda: 1 if dead else None))


def test_duplicate_runtime_is_evicted_before_only_copy(tmp_path):
    pool = Pool(Budget(cpu_workers=2), tmp_path, 0, [])
    unique = worker(('af-mlir', 'npu:0', 4, False, 7), 1)
    duplicate = worker(('cpu', 'cpu', 4, False, 7), 20)
    twin = worker(duplicate['key'], 30, busy=True)
    pool.workers = [unique, duplicate, twin]
    try:
        assert pool._eviction_candidate() is duplicate
    finally:
        pool.workers.clear(); pool.close()


def test_lru_uses_last_completion_not_creation_order(tmp_path):
    pool = Pool(Budget(cpu_workers=1), tmp_path, 0, [])
    old_hot = worker(('af-mlir', 'npu:0', 4, False, 7), 50)
    new_cold = worker(('af-legacy', 'npu:0', 4, False, 7), 20)
    pool.workers = [old_hot, new_cold]
    try:
        assert pool._eviction_candidate() is new_cold
        new_cold['busy'] = True
        assert pool._eviction_candidate() is old_hot
        old_hot['busy'] = True
        assert pool._eviction_candidate() is None
    finally:
        pool.workers.clear(); pool.close()


def test_dead_idle_worker_precedes_live_duplicate(tmp_path):
    pool = Pool(Budget(cpu_workers=1), tmp_path, 0, [])
    live = worker(('cpu', 'cpu', 4, False, 7), 1)
    twin = worker(live['key'], 2)
    dead = worker(('af-mlir', 'npu:0', 4, False, 7), 3, dead=True)
    pool.workers = [live, twin, dead]
    try:
        assert pool._eviction_candidate() is dead
        dead['busy'] = True
        assert pool._eviction_candidate() is live
    finally:
        pool.workers.clear(); pool.close()


def test_queue_and_device_boundaries_do_not_count_as_duplicate(tmp_path):
    pool = Pool(Budget(cpu_workers=2), tmp_path, 0, [])
    same_backend = [worker(('af-mlir', device, threads, dump, queue), i)
                    for i, (device, threads, dump, queue) in enumerate([
                        ('npu:0', 4, False, 7), ('npu:1', 4, False, 7),
                        ('npu:0', 4, False, 8), ('npu:0', 2, False, 7),
                        ('npu:0', 4, True, 7)])]
    pool.workers = same_backend
    try:
        assert pool._eviction_candidate() is same_backend[0]
    finally:
        pool.workers.clear(); pool.close()


def test_eviction_at_capacity_keeps_hot_worker_and_exact_reuse(tmp_path):
    pool = Pool(Budget(cpu_workers=1), tmp_path, 0, [])
    cpu_key = ('cpu', 'cpu', 4, False, 7)
    hot = worker(('af-mlir', 'npu:0', 4, False, 7), 50)
    cold = worker(('af-legacy', 'npu:0', 4, False, 7), 20)
    # Exercise real spawning, but no Torch/NPU imports or jobs are required.
    retired = []
    original = pool._retire
    pool._retire = lambda w: retired.append(w)
    pool.workers = [hot, cold]
    try:
        created = pool._worker(cpu_key)
        assert retired == [cold]
        assert len(pool.workers) == pool.worker_capacity == 2
        assert hot in pool.workers
        assert pool._worker(cpu_key) is created
        assert pool._worker(hot['key']) is hot
        assert pool.stats == dict(spawned=1, reused=2, recycled={'evicted': 1})
        snapshot = pool.stats_snapshot()
        assert snapshot['eviction']['total'] == 1
        assert snapshot['eviction']['reasons'] == {'evicted': 1}
        assert snapshot['eviction']['last']['reason'] == 'evicted'
        snapshot['recycled']['evicted'] = 99
        snapshot['eviction']['reasons']['evicted'] = 99
        assert pool.stats['recycled']['evicted'] == 1
        assert pool.eviction['reasons']['evicted'] == 1
    finally:
        pool.workers = [w for w in pool.workers if w is not hot and w is not cold]
        pool._retire = original
        pool.close()


def test_compare_inherited_error_does_not_recycle_healthy_cpu_worker(tmp_path, monkeypatch):
    from autofusex.workloads.fuzz.scheduling import pool as module
    from autofusex.execution.scheduling import budgets
    pool = Pool(Budget(cpu_workers=1), tmp_path, 0, [])
    key = ('cpu', 'cpu', 1, False)
    cpu = worker(key, 1)
    cpu.update(socket=SimpleNamespace(settimeout=lambda _: None), identity='cpu', count=0,
               scratch=SimpleNamespace(name=str(tmp_path)))
    cpu['child'].pid = 123
    pool.workers = [cpu]
    retired = []
    monkeypatch.setattr(pool, '_retire', lambda w: retired.append(w))
    monkeypatch.setattr(module, 'send', lambda *a: None)
    monkeypatch.setattr(budgets, 'group_rss', lambda _: 1024)
    monkeypatch.setattr(budgets, 'scratch_size', lambda _: 0)
    try:
        for status in ['error', 'unsupported', 'fail', 'ok']:
            monkeypatch.setattr(module, 'receive', lambda _, status=status:
                                dict(ok=True, value=dict(result=dict(status=status))))
            response = pool._run('compare', key, dict(kind='compare'), 30)
            assert response['value']['result']['status'] == status
            assert response['worker_recycle_reason'] is None
            assert not retired and not cpu['busy']
        assert pool.stats['reused'] == 4
        # The compare stage itself failing still retires the process.
        monkeypatch.setattr(module, 'receive', lambda _: dict(ok=False, value={}, error='compare failed'))
        response = pool._run('compare', key, dict(kind='compare'), 30)
        assert response['worker_recycle_reason'] == 'stage_failed'
        assert retired == [cpu] and not pool.workers
    finally:
        pool.workers.clear(); pool.close()


def test_compare_inherited_error_still_obeys_memory_guard(tmp_path, monkeypatch):
    from autofusex.workloads.fuzz.scheduling import pool as module
    from autofusex.execution.scheduling import budgets
    pool = Pool(Budget(cpu_workers=1), tmp_path, 0, [])
    key = ('cpu', 'cpu', 1, False)
    cpu = worker(key, 1)
    cpu.update(socket=SimpleNamespace(settimeout=lambda _: None), identity='cpu', count=0,
               scratch=SimpleNamespace(name=str(tmp_path)))
    cpu['child'].pid = 123
    pool.workers = [cpu]
    retired = []
    monkeypatch.setattr(pool, '_retire', lambda w: retired.append(w))
    monkeypatch.setattr(module, 'send', lambda *a: None)
    monkeypatch.setattr(module, 'receive', lambda _: dict(ok=True, value=dict(result=dict(status='error'))))
    monkeypatch.setattr(budgets, 'group_rss', lambda _: 5*1024**3)
    monkeypatch.setattr(budgets, 'scratch_size', lambda _: 0)
    try:
        response = pool._run('compare', key, dict(kind='compare'), 30)
        assert response['worker_recycle_reason'] == 'memory_budget'
        assert retired == [cpu] and not pool.workers
    finally:
        pool.workers.clear(); pool.close()
