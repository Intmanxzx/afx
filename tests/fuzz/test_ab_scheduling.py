import os
import sys
import pytest
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.scheduling import replay_stage
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


def test_stage_declares_resources_and_seed_identity():
    from autofusex.workloads.fuzz.nnsmith.v3.case_spec import decode
    stage, job = replay_stage(ABSeed.create(1))
    assert stage.kind.value == 'ab_replay'
    assert stage.case_id == decode(job['case']).case_id
    assert stage.requirements.devices == ()
    assert stage.requirements.memory_bytes > 0
    assert set(job) == {'kind', 'case', 'compiler', 'capture_dynamic_outputs'}


@pytest.mark.parametrize('option', [{'cpu_tokens':0}, {'memory_bytes':False},
    {'cache_bytes':-1}, {'compiler':'npu'}, {'capture_dynamic_outputs':1}])
def test_invalid_admission_rejected(option):
    with pytest.raises(ValueError): replay_stage(ABSeed.create(1), **option)


def test_real_pool_seed_job_reuses_worker_and_releases_reservation(tmp_path, monkeypatch):
    from autofusex.execution.scheduling.budgets import Budget
    from autofusex.workloads.fuzz.scheduling.pool import Pool
    # macOS has no /proc. This substitutes ONLY RSS observation, not worker
    # spawning, transport, compilation, execution or resource admission.
    if sys.platform != 'linux':
        monkeypatch.setattr('autofusex.execution.scheduling.budgets.group_rss', lambda pid: 0)
    seed = ABSeed.create(9, targets=['aten.relu.default'],
        sampling=SamplingConfig(dim_min=2, dim_max=4, max_nodes=2, dtype_mode='float32'))
    fd = os.open(os.devnull, os.O_RDONLY)
    pool = Pool(Budget(), tmp_path, fd, [])
    try:
        results = []
        for _ in range(2):
            stage, job = replay_stage(seed, compiler='eager')
            assert pool.reserve(stage) is not None
            try:
                result = pool.submit(stage, job, timeout=30).result(timeout=40)
                assert result['ok'], result
                assert result['value']['status'] == 'passed'
                assert result['value']['uploaded'] is False
                results.append(result)
            finally:
                pool.release(stage.identity)
        assert not pool.leases
        assert results[0]['worker_id'] == results[1]['worker_id']
        assert results[1]['worker_use_count'] == 2
        assert pool.stats['reused'] == 1
    finally:
        pool.close()
        os.close(fd)
    assert pool.workers == []


def test_ab_admission_respects_existing_pool_capacity(tmp_path):
    from autofusex.execution.scheduling.budgets import Budget
    from autofusex.workloads.fuzz.scheduling.pool import Pool
    fd = os.open(os.devnull, os.O_RDONLY)
    pool = Pool(Budget(cpu_workers=1), tmp_path, fd, [])
    first, _ = replay_stage(ABSeed.create(1))
    second, _ = replay_stage(ABSeed.create(2))
    try:
        assert pool.reserve(first) is not None
        assert pool.reserve(second) is None
        pool.release(first.identity)
        assert pool.reserve(second) is not None
        pool.release(second.identity)
        oversized, _ = replay_stage(ABSeed.create(3), cpu_tokens=2)
        with pytest.raises(ValueError, match='exceeds total capacity'):
            pool.reserve(oversized)
        assert not pool.leases
    finally:
        pool.close()
        os.close(fd)


def test_campaign_streams_real_seed_jobs_with_bounded_admission(tmp_path, monkeypatch):
    from autofusex.execution.scheduling.budgets import Budget
    from autofusex.workloads.fuzz.scheduling.pool import Pool
    from autofusex.workloads.fuzz.nnsmith.v3.scheduling import campaign
    if sys.platform != 'linux':
        monkeypatch.setattr('autofusex.execution.scheduling.budgets.group_rss', lambda pid: 0)
    seeds = [ABSeed.create(i, targets=['aten.relu.default'],
        sampling=SamplingConfig(dim_min=2, dim_max=4, max_nodes=2, dtype_mode='float32'))
        for i in range(4)]
    fd = os.open(os.devnull, os.O_RDONLY)
    pool = Pool(Budget(cpu_workers=2), tmp_path, fd, [])
    try:
        rows = list(campaign(pool, iter(seeds), compiler='eager', timeout=30))
        assert sorted(row['index'] for row in rows) == list(range(4))
        assert all(row['status'] == 'passed' for row in rows)
        assert all(row['seed'] == str(seeds[row['index']]) for row in rows)
        assert all(row['uploaded'] is False for row in rows)
        assert not pool.leases
        assert pool.stats['spawned'] == 2
        assert pool.stats['reused'] == 2
        from autofusex.workloads.fuzz.nnsmith.v3.campaign_archive import save_campaign
        import json
        archive = tmp_path / 'actual-campaign.jsonl'
        summary = save_campaign(campaign(pool, iter(seeds), compiler='eager'), archive)
        assert summary['counts']['passed'] == 4
        saved = [json.loads(line) for line in archive.read_text().splitlines()]
        assert saved[-1]['complete'] is True
        assert all(record['result']['worker']['value']['runtime']['npu_validated'] is False
                   for record in saved if record['kind'] == 'case')
        stream = campaign(pool, iter(seeds), compiler='eager', timeout=30)
        first = next(stream)
        assert first['status'] == 'passed'
        stream.close()
        assert not pool.leases
    finally:
        pool.close()
        os.close(fd)


def test_campaign_records_worker_failure_and_continues():
    from concurrent.futures import Future
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3.scheduling import campaign
    class FakePool:
        budget = SimpleNamespace(cpu_workers=1, compile_threads=1)
        def __init__(self): self.leases = {}; self.calls = 0
        def reserve(self, stage): self.leases[stage.identity] = {}; return {}
        def submit(self, stage, job, timeout):
            self.calls += 1
            future = Future()
            if self.calls == 1: future.set_exception(TimeoutError('worker timed out'))
            else: future.set_result({'ok': True, 'value': {'status': 'passed'}})
            return future
        def release(self, identity): return self.leases.pop(identity)
        def cancel(self, identity): raise AssertionError('no unfinished stages')
    pool = FakePool()
    rows = list(campaign(pool, [ABSeed.create(1), ABSeed.create(2)]))
    assert [r['status'] for r in rows] == ['failed', 'passed']
    assert rows[0]['error_type'] == 'TimeoutError'
    assert not pool.leases


@pytest.mark.parametrize('timeout', [0, -1, True, float('nan'), float('inf')])
def test_campaign_rejects_invalid_timeout(timeout):
    from autofusex.workloads.fuzz.nnsmith.v3.scheduling import campaign
    with pytest.raises(ValueError, match='timeout'):
        list(campaign(None, [], timeout=timeout))
