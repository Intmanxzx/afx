import json
import sqlite3
import uuid
from types import SimpleNamespace

from autofusex.execution.storage import ResultRepository
from autofusex.execution.storage.completion import upload_ready
from autofusex.execution.storage.lifecycle import stamp
from autofusex.execution.storage.stage_facts import save_case
from autofusex.workloads.fuzz.scheduling.stages import BackendSession, Case, Kind, StageTask
from fuzz_fixtures import CURRENT_SEED


def test_case_fact_transaction_includes_auxiliary_reference(tmp_path):
    database = tmp_path/'results.sqlite'
    case_id = str(uuid.uuid4())
    target, auxiliary = [str(uuid.uuid4()) for _ in range(2)]
    tasks, sessions, stages = [], {}, {}
    for identity, backend in [(target, 'af-mlir'), (auxiliary, 'eager-npu')]:
        execution = dict(backend=backend, scheduling='staged', round_id=case_id, save_results=True)
        result = dict(seed=CURRENT_SEED, workload_id='a'*64, oracle_id='torch-eager-cpu/1',
                      backend=backend, execution=execution, evaluation={}, status='ok', shape_results=[])
        ResultRepository(database).save(result, attempt_id=identity)
        task = dict(attempt_id=identity, execution=json.dumps(execution))
        session = BackendSession(str(uuid.uuid4()), task)
        stage = StageTask(Kind.RECORD, case_id, session_id=session.identity, attempt_id=identity, state='succeeded')
        sessions[session.identity] = session; stages[stage.identity] = stage
        if identity == target: tasks.append(task)
    case = Case(case_id, CURRENT_SEED, stamp(), tasks, str(tmp_path), stages=stages)
    def ready():
        with sqlite3.connect(database) as db:
            db.row_factory = sqlite3.Row
            return [upload_ready(db, r) for r in db.execute('SELECT * FROM attempts ORDER BY rowid')]
    assert ready() == [False, False]
    save_case(database, case, sessions, 'window', case.admitted, SimpleNamespace(cpu_capacity=1, devices=[]))
    assert ready() == [True, True]
    assert all(ResultRepository(database).detail(i)['stage_timeline'] for i in [target, auxiliary])
    # Old clients omitted auxiliary mappings, but the case commit and reference
    # result are sufficient; historical completed receipts must still drain.
    with sqlite3.connect(database) as db:
        db.execute('DELETE FROM stage_attempts_v1 WHERE attempt_id=?',(auxiliary,))
    assert ready() == [True, True]


def test_failed_record_blocks_every_backend_of_case(tmp_path):
    database = tmp_path/'results.sqlite'
    identity, case_id = [str(uuid.uuid4()) for _ in range(2)]
    execution = dict(backend='af-mlir', scheduling='staged', round_id=case_id, save_results=True)
    ResultRepository(database).save(dict(seed=CURRENT_SEED,workload_id='a'*64,oracle_id='torch-eager-cpu/1',
        backend='af-mlir',execution=execution,evaluation={},status='ok',shape_results=[]),attempt_id=identity)
    task = dict(attempt_id=identity,execution=json.dumps(execution))
    failed = StageTask(Kind.RECORD,case_id,attempt_id=str(uuid.uuid4()),state='failed')
    case = Case(case_id,CURRENT_SEED,stamp(),[task],str(tmp_path),stages={failed.identity:failed})
    save_case(database,case,{},'window',case.admitted,SimpleNamespace(cpu_capacity=1,devices=[]))
    with sqlite3.connect(database) as db:
        db.row_factory=sqlite3.Row
        assert not upload_ready(db,db.execute('SELECT * FROM attempts').fetchone())


def test_recovery_does_not_acknowledge_result_before_case_facts(tmp_path):
    from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
    from autofusex.contracts.serialization import fingerprint
    from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger
    from autofusex.workloads.fuzz.scheduling.supervisor import _has_result
    ledger=TaskLedger(tmp_path/'tasks.sqlite')
    identity=ledger.enqueue(CURRENT_SEED,ExecutionConfig('cpu','cpu',scheduling='staged'),EvaluationConfig())
    task=ledger.claim(identity)
    execution=json.loads(task['execution'])
    case_id=str(uuid.uuid4())
    execution.update(round_id=case_id,expected_backends='["cpu"]')
    database=tmp_path/'results.sqlite'
    ResultRepository(database).save(dict(seed=CURRENT_SEED,workload_id=fingerprint({'generation_failed':CURRENT_SEED}),
        oracle_id='generation-failed/1',backend='cpu',execution=execution,evaluation=json.loads(task['evaluation']),
        status='error',error_stage='generation',shape_results=[]),attempt_id=task['attempt_id'])
    assert not _has_result(database,task)
    record=StageTask(Kind.RECORD,case_id,attempt_id=task['attempt_id'],state='succeeded')
    case=Case(case_id,CURRENT_SEED,stamp(),[task],str(tmp_path),stages={record.identity:record})
    save_case(database,case,{},'window',case.admitted,SimpleNamespace(cpu_capacity=1,devices=[]))
    assert _has_result(database,task)


def test_no_upload_survives_storage_and_blocks_explicit_sync(tmp_path):
    from autofusex.client.platform_transport import prepare_upload
    database = tmp_path/'private.sqlite'
    identity = str(uuid.uuid4())
    ResultRepository(database).save(dict(seed=CURRENT_SEED, workload_id='a'*64,
        oracle_id='torch-eager-cpu/1', backend='cpu',
        execution=dict(no_upload=True), evaluation={}, status='ok', shape_results=[]),
        attempt_id=identity)
    with sqlite3.connect(database) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute('SELECT * FROM attempts').fetchone()
        context = json.loads(conn.execute('SELECT payload FROM contexts WHERE id=?', (row['execution_id'],)).fetchone()[0])
        assert context['no_upload'] is True
        mapper = SimpleNamespace(conn=conn)
        for override in (None, {'run_uuid': 'explicit', 'kind': 'retest'}):
            bodies, statuses = prepare_upload(mapper, None, [row], key_prefix='fuzz', run_override=override)
            assert bodies == []
            assert statuses == {identity: 'local_only'}
