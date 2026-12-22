import json

from autofusex.server import auth, mainline, ops, testdev
from autofusex.server.store import Store, now_ms


def _fixture(tmp_path):
    store = Store(tmp_path / 'data')
    auth.add_user(store, 'dev', 'developer')
    user = auth.authenticate(store, 'Bearer ' + auth.issue_token(store, 'dev'))
    ops.heartbeat(store, user, {'machine_id': 'machine-m', 'hostname': 'npu'})
    with store.write() as conn:
        conn.execute("INSERT INTO testdev_cases(case_id,path,suite,iter_name,feature_name,case_name,source_commit,content_sha256,framework,evidence,classified_by,updated_at) VALUES(1,'a.py','AutoFuse','it','feat','tc_a','c','h','TF','{}','auto',1)")
        conn.execute("INSERT INTO testdev_cases(case_id,path,suite,iter_name,feature_name,case_name,source_commit,content_sha256,framework,evidence,classified_by,updated_at) VALUES(2,'b.py','AutoFuse','it','feat','tc_b','c','h','PyTorch','{}','auto',1)")
        conn.execute("INSERT INTO cases(case_id,case_key,case_source,case_revision,is_dynamic,shape_count,first_seen_at,updated_at) VALUES(10,'M:testdev:1','model',1,0,1,1,1)")
        conn.execute("INSERT INTO cases(case_id,case_key,case_source,case_revision,is_dynamic,shape_count,first_seen_at,updated_at) VALUES(11,'M:testdev:2','model',1,0,1,1,1)")
        for n, issue_id in ((1, 'F1'), (2, 'F2')):
            conn.execute("INSERT INTO issues(issue_no,issue_id,dimension,backend,signature,category,title,status,case_count,first_seen_at,last_seen_at,updated_at) VALUES(?,?, 'function','af-legacy',?,?,?,'open',1,1,1,1)",
                         (n, issue_id, b'sig' + bytes([n]), 'cat', 'title ' + issue_id))
        conn.execute("INSERT INTO issue_current(case_id,backend,npu_arch,issue_id,exec_id) VALUES(10,'af-legacy','Ascend910_9362','F1',1)")
        conn.execute("INSERT INTO issue_current(case_id,backend,npu_arch,issue_id,exec_id) VALUES(11,'af-legacy','Ascend910_9362','F2',1)")
        conn.execute("INSERT INTO testdev_runs(run_id,status,created_by,created_at,label,environments,run_kind) VALUES(100,'pending','dev',1,'old','[\"machine-m\"]','batch')")
        conn.execute("INSERT INTO testdev_tasks(run_id,case_id,case_path,source_commit,framework,status,created_at) VALUES(100,1,'a.py','c','TF','pending',1)")
    return store, user


def test_mainline_dispatch_and_finalize(tmp_path):
    store, user = _fixture(tmp_path)
    created = mainline.create_run(store, user, {'machine_id': 'machine-m', 'update_packages': False})
    run_id = created['run_id']
    assert created['status'] == 'running'
    assert created['task_count'] == 2
    claimed = testdev.claim_tasks(store, user, machine_id='machine-m', run_kinds=['mainline'])
    tasks = {task['case_name']: task for task in claimed['tasks']}
    assert set(tasks) == {'tc_a', 'tc_b'}
    testdev.complete_task(store, user, tasks['tc_a']['task_id'], result='pass', log='ok')
    testdev.complete_task(store, user, tasks['tc_b']['task_id'], result='fail', log='write result : result=[fail], err_percent=[accuracy], err_msg=[precision failed]\n')
    rows = {row['issue_id']: row for row in store.reader().execute(
        "SELECT issue_id,mainline_status,mainline_passed_cases,mainline_failed_cases,mainline_failure_reason FROM issues").fetchall()}
    assert rows['F1']['mainline_status'] == 'pass'
    assert rows['F1']['mainline_passed_cases'] == 1 and rows['F1']['mainline_failed_cases'] == 0
    assert rows['F2']['mainline_status'] == 'fail'
    assert rows['F2']['mainline_failed_cases'] == 1
    assert 'M:testdev:2' in rows['F2']['mainline_failure_reason']
    latest = mainline.latest(store)
    run = latest['run']
    assert run['status'] == 'done'
    assert (run['total_issues'], run['passed_issues'], run['failed_issues']) == (2, 1, 1)
    assert (run['passed_cases'], run['failed_cases']) == (1, 1)
    assert latest['failures'][0]['issue_id'] == 'F2'
