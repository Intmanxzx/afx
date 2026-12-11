"""Local batch replay uses the durable client retest queue, never a fuzz run."""
import json
from unittest.mock import Mock

import pytest

from autofusex.client.daemon import Manager
from autofusex.client.modern_cli import _default_task, parser
from autofusex.client.replay import submit, admit_local, status
from autofusex.execution.scheduling.budgets import Budget, write_policy
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger


@pytest.fixture
def configured(tmp_path):
    manager = Manager(tmp_path)
    spec = _default_task()
    spec['execution'].update(devices=['npu:0', 'npu:1'], backends=['cpu', 'af-mlir'],
                             resources={'policy': 'manual', 'workers': 1, 'compile_threads': 1})
    (tmp_path/'task.json').write_text(json.dumps(spec))
    (tmp_path/'client.json').write_text(json.dumps({'mode': 'local'}))
    (tmp_path/'retest/shared').mkdir(parents=True)
    write_policy(TaskLedger(tmp_path/'retest/shared/tasks.sqlite'), Budget(cpu_workers=1, compile_threads=1))
    yield manager
    manager.pool.shutdown()


def seeds():
    return [str(SamplingConfig().seed(i)) for i in (3, 4)]


def test_batch_shared_retest_and_private_results(configured, tmp_path):
    manager = configured
    # An unrelated active fuzz run must not own any of the replay tasks.
    manager.processes['active'] = object()
    private = tmp_path/'diagnosis/results.sqlite'
    result = manager.dispatch(dict(action='replay', seeds=seeds(), backends=['cpu','af-mlir'],
                                   database=str(private), no_upload=True, dump=True))
    assert len(result['task_ids']) == 4
    assert result['queue'] == str(tmp_path/'retest/shared/tasks.sqlite')
    assert result['database'] == str(private)
    ledger = TaskLedger(result['queue'])
    rows = [ledger.get(i) for i in result['task_ids']]
    assert {r['seed'] for r in rows} == set(seeds())
    assert {json.loads(r['execution'])['backend'] for r in rows} == {'cpu','af-mlir'}
    assert all(json.loads(r['execution'])['result_database'] == str(private) for r in rows)
    assert all(json.loads(r['execution'])['no_upload'] for r in rows)
    assert all(json.loads(r['execution'])['dump'] for r in rows)
    assert set(ledger.classes().values()) == {'retest'}
    assert len({json.loads(r['execution'])['batch_id'] for r in rows}) == 1
    assert len(result['debug_directories']) == 1
    assert manager.dispatch(dict(action='replay_status',request_id=result['request_id'])) == result


def test_invalid_batch_is_not_partially_admitted(configured):
    ledger = TaskLedger(configured.store.home/'retest/shared/tasks.sqlite')
    for batch in ([], seeds()+['invalid'], ['invalid']):
        with pytest.raises(ValueError):
            submit(configured.store, batch)
    assert ledger.page()['items'] == []


def test_no_history_required_and_only_explicit_cases(configured):
    result = submit(configured.store, seeds()+seeds(), backends=['cpu'])
    assert len(result['task_ids']) == 2
    assert result['no_upload']
    executor = Mock()
    assert admit_local(configured.store.home, executor)
    assert executor.submit_all.call_args[0][0][0]['queue'] == result['queue']
    # Repeated recovery never adds tasks or changes identities.
    admit_local(configured.store.home, executor)
    assert len(TaskLedger(result['queue']).page()['items']) == 2


def test_no_upload_completion_never_calls_transport(configured, monkeypatch):
    result = submit(configured.store, seeds(), backends=['cpu'], no_upload=True)
    ledger = TaskLedger(result['queue'])
    with ledger._connection() as db:
        db.execute("UPDATE tasks SET state='cancelled'")
    def forbidden(*args, **kwargs):
        raise AssertionError('private replay attempted network access')
    monkeypatch.setattr('autofusex.client.platform_transport.API', forbidden)
    assert admit_local(configured.store.home, Mock()) is False
    assert json.loads(next((configured.store.home/'retest').glob('local-*.json')).read_text())['finished']
    assert status(configured.store.home, result['request_id'])['states'] == ['cancelled','cancelled']


def test_backend_and_device_validation(configured):
    for options in ({'backends':['unknown']}, {'device':'npu:2'}, {'database':str(configured.store.home/'manager.sqlite')}):
        with pytest.raises(ValueError):
            submit(configured.store, seeds(), **options)


def test_cli_batch_and_multiple_backends():
    args = parser().parse_args(['replay', *seeds(), '--backend','cpu','--backend','af-mlir',
                                '--database','/tmp/private.sqlite','--no-upload','--wait'])
    assert args.seeds == seeds()
    assert args.backends == ['cpu','af-mlir']
    assert args.no_upload and args.wait


def test_removed_fuzz_replay():
    from autofusex.workloads.fuzz.cli import main
    with pytest.raises(SystemExit) as exc:
        main(['replay', *seeds()])
    assert exc.value.code == 2


def test_multiple_private_requests_keep_shared_queue_binding(configured, tmp_path):
    one = submit(configured.store, seeds(), backends=['cpu'], database=str(tmp_path/'one.sqlite'))
    two = submit(configured.store, seeds(), backends=['cpu'], database=str(tmp_path/'two.sqlite'))
    executor = Mock()
    assert admit_local(configured.store.home, executor)
    receipts = [call.args[0][0] for call in executor.submit_all.call_args_list]
    assert len(receipts) == 2
    assert {r['database'] for r in receipts} == {str(tmp_path/'retest/shared/results.sqlite')}
    ledger = TaskLedger(one['queue'])
    assert {json.loads(ledger.get(i)['execution'])['result_database'] for i in one['task_ids']+two['task_ids']} == {str(tmp_path/'one.sqlite'),str(tmp_path/'two.sqlite')}


def test_managed_upload_is_scoped_to_batch(configured, monkeypatch):
    from autofusex.client import platform_transport as transport
    home = configured.store.home
    (home/'client.json').write_text(json.dumps({'mode':'managed','endpoint':'https://fixture.invalid','token':'fixture'}))
    spec = json.loads((home/'task.json').read_text());spec['results']['upload'] = True
    (home/'task.json').write_text(json.dumps(spec))
    result = submit(configured.store, seeds(), backends=['cpu'])
    assert not result['no_upload']
    ledger = TaskLedger(result['queue'])
    with ledger._connection() as db:
        for i, task_id in enumerate(result['task_ids']):
            db.execute("UPDATE tasks SET state='completed',attempt_id=? WHERE id=?", ('attempt-'+str(i),task_id))
    mapper = Mock()
    monkeypatch.setattr(transport, 'Mapper', lambda path: mapper)
    upload = Mock(return_value={'attempt-0':'accepted','attempt-1':'duplicate'})
    monkeypatch.setattr(transport, 'upload_new', upload)
    assert not admit_local(home, Mock())
    assert upload.call_args.kwargs['attempt_ids'] == ['attempt-0','attempt-1']
    mapper.conn.close.assert_called_once()


def test_compact_ab_replay_uses_existing_queue(configured):
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed

    token = str(ABSeed.create(3, dynamic=True, profile_code='001'))
    result = submit(configured.store, [token], backends=['cpu'], no_upload=True)
    task = TaskLedger(result['queue']).get(result['task_ids'][0])
    assert task['seed'] == token
    assert json.loads(task['execution'])['scheduling'] == 'staged'
    assert not json.loads(task['execution'])['static_only']
    assert json.loads(task['execution'])['no_upload']
