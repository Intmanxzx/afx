import json
import pytest
from autofusex.workloads.fuzz.nnsmith.v3.campaign_archive import save_campaign
from autofusex.workloads.fuzz.nnsmith.v3.case_spec import ABCaseSpec
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed


def row(index, status='passed'):
    spec = ABCaseSpec(ABSeed.create(index))
    return dict(index=index, status=status, seed=str(spec.seed), case_id=spec.case_id, uploaded=False)


def test_completion_order_archive_preserves_seed_and_counts(tmp_path):
    path = tmp_path / 'results.jsonl'
    summary = save_campaign(iter([row(1, 'failed'), row(0)]), path)
    values = [json.loads(line) for line in path.read_text().splitlines()]
    assert values[-1] == summary
    assert summary['complete'] and summary['counts'] == dict(passed=1, nonfinite=0, failed=1, unavailable=0)
    assert values[1]['result'] == row(1, 'failed')
    assert values[2]['result'] == row(0)


def test_interruption_retains_rows_without_completion_and_closes_stream(tmp_path):
    closed = []
    def stream():
        try:
            yield row(0)
            raise RuntimeError('worker transport failed')
        finally: closed.append(True)
    path = tmp_path / 'interrupted.jsonl'
    with pytest.raises(RuntimeError, match='transport'):
        save_campaign(stream(), path)
    values = [json.loads(line) for line in path.read_text().splitlines()]
    assert [v['kind'] for v in values] == ['header', 'case']
    assert closed == [True]


def test_existing_archive_never_overwritten(tmp_path):
    path = tmp_path / 'existing.jsonl'; path.write_text('original')
    with pytest.raises(FileExistsError): save_campaign(iter([]), path)
    assert path.read_text() == 'original'


@pytest.mark.parametrize('rows', [[row(1)], [row(0), row(0)],
    [dict(row(0), case_id='wrong')], [dict(row(0), uploaded=True)],
    [dict(row(0), status='unknown')]])
def test_invalid_results_cannot_finish_archive(tmp_path, rows):
    path = tmp_path / 'invalid.jsonl'
    with pytest.raises(ValueError): save_campaign(iter(rows), path)
    assert all(json.loads(line)['kind'] != 'summary' for line in path.read_text().splitlines())


def test_cleanup_failure_cannot_publish_completion(tmp_path):
    class Records:
        def __iter__(self): return iter([row(0)])
        def close(self): raise RuntimeError('cleanup failed')
    path = tmp_path / 'cleanup.jsonl'
    with pytest.raises(RuntimeError, match='cleanup'):
        save_campaign(Records(), path)
    assert all(json.loads(line)['kind'] != 'summary' for line in path.read_text().splitlines())
