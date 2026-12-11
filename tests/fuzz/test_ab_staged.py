"""Exercise the real production feeder and the staged artifact/worker boundary."""
from dataclasses import asdict
import json

import pytest

from autofusex.contracts.execution import EvaluationConfig, ExecutionConfig
from autofusex.workloads.fuzz.scheduling import campaign
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger
from autofusex.workloads.fuzz.seed_dispatch import managed_seed


@pytest.mark.parametrize(('profile', 'mode', 'prefix'), [
    (None, 'static', 'E'), (None, 'dynamic', 'F'), ('001', 'static', 'A001'), ('001', 'dynamic', 'B001'),
])
def test_campaign_refill_profile(tmp_path, monkeypatch, profile, mode, prefix):
    monkeypatch.setattr(campaign.secrets, 'randbelow', lambda _: 7)
    ledger = TaskLedger(tmp_path / 'tasks.sqlite')
    execution = ExecutionConfig('cpu', 'cpu', scheduling='staged')
    campaign.initialize(ledger, [execution], EvaluationConfig(), 1, shape_mode=mode,
                        **({'profile_code': profile} if profile else {}))
    assert campaign.refill(ledger)
    with ledger._connection() as conn:
        token = conn.execute('SELECT seed FROM tasks').fetchone()[0]
    assert managed_seed(token).short.startswith(prefix)
    assert campaign.read(ledger)['profile_code'] == (profile or '000')
    assert not campaign.refill(ledger)


@pytest.mark.parametrize('dynamic', [False, True])
def test_staged_ab_roundtrip(tmp_path, dynamic):
    pytest.importorskip('torch')
    pytest.importorskip('nnsmith.stateful')
    from autofusex.client.platform_transport import case_payload
    from autofusex.execution.storage import ResultRepository
    from autofusex.server.ingest import validate_case
    from autofusex.workloads.fuzz.nnsmith.v3.profiles import get_profile
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.scheduling.artifacts import bundle_from
    from autofusex.workloads.fuzz.scheduling.stage_worker import perform

    seed = str(ABSeed.create(3, dynamic=dynamic, profile_code='001'))
    common = {'directory': str(tmp_path),
              'config': asdict(ExecutionConfig('cpu', 'cpu', compile_threads=1, scheduling='staged')),
              'evaluation': asdict(EvaluationConfig())}
    manifest = perform(dict(common, kind='generate', seed=seed))
    assert 'spec' in manifest, manifest
    assert json.loads(manifest['spec'])['profile_digest'] == get_profile('001').digest
    with pytest.raises(ValueError, match='digest mismatch'):
        bundle_from(dict(manifest, workload_id='0' * 64), str(tmp_path))
    reference = perform(dict(common, kind='reference', bundle=manifest, output_file='reference.npz'))
    assert reference['result']['status'] == 'ok', reference['result']
    actual = perform(dict(common, kind='first_call_combined', bundle=manifest, output_file='actual.npz'))
    comparison = perform(dict(common, **actual, kind='compare', bundle=manifest,
                              reference=reference['outputs']))['result']
    assert comparison['status'] == 'ok', comparison
    assert all(row['correctness'] == 'pass' for row in comparison['shape_results'])
    db = tmp_path / 'results.sqlite'
    ResultRepository(db).save(comparison, environment={})
    payload = validate_case(case_payload(manifest['spec'], seed))
    assert payload['case_key'] == seed
    assert payload['shape_count'] == len(comparison['shape_results'])


def test_opt_in_campaign_drains_to_local_results(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    pytest.importorskip('nnsmith.stateful')
    from autofusex.execution.scheduling.budgets import Budget
    from autofusex.execution.storage.queries import ResultQueries
    from autofusex.workloads.fuzz.scheduling.hosting import launch

    monkeypatch.setattr(campaign.secrets, 'randbelow', lambda _: 3)
    monkeypatch.delenv('AFX_TASK_HOME', raising=False)
    # The production RSS sampler reads /proc; this test also runs on macOS.
    from pathlib import Path
    if not Path('/proc').is_dir():
        monkeypatch.setattr('autofusex.execution.scheduling.budgets.group_rss', lambda _: 0)
    monkeypatch.setenv('AUTOFUSEX_HOME', str(tmp_path / 'home'))
    ledger = TaskLedger(tmp_path / 'tasks.sqlite')
    db = tmp_path / 'results.sqlite'
    execution = ExecutionConfig('cpu', 'cpu', compile_threads=1, scheduling='staged', no_upload=True)
    launch(ledger, db, [], foreground=True, budget=Budget(),
           campaign=([execution], EvaluationConfig(), 1, [], None, None, None, None, 'static', '001'))
    items = ResultQueries(db).page()['items']
    assert len(items) == 1
    assert items[0]['seed_short'] == 'A0010000000000003'
    assert items[0]['status'] == 'ok'


def test_ab_observation_keeps_scalar_and_expanded_singleton(tmp_path):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.staged_values import assert_close, pack, unpack
    from autofusex.workloads.fuzz.scheduling.artifacts import read_observations, write_observations

    x = torch.tensor([3.0])
    view = x.as_strided((1,), (0,))
    sample = pack(([view], (2, None, x, torch.empty(2, 0))))
    ref = write_observations(tmp_path / 'state.npz', [sample])
    restored, = read_observations(tmp_path, ref)
    assert_close(restored, sample)
    assert unpack(*restored)[1][0] == 2
    with pytest.raises(ValueError, match='alias topology mismatch'):
        assert_close(pack(([view.clone()], (2, None, x, torch.empty(2, 0)))), restored)
