import sqlite3
from contextlib import closing
from autofusex.client.store import Store
from autofusex.client.cleanup import sweep, retry_delay
from autofusex.execution.storage.repository import _connect
from autofusex.execution.storage.stage_facts import initialize


def test_idle_client_migrates_copies_even_when_retention_disabled(tmp_path):
    store=Store(tmp_path)
    (tmp_path/'task.json').write_text('{"cleanup":{"runs_days":0,"debug_days":0}}')
    path=tmp_path/'retest/shared/results.sqlite'
    with closing(_connect(path,writable=True)) as db,db:
        initialize(db)
        db.executemany("INSERT INTO fact_outbox_v1(kind,identity,payload) VALUES ('stage',?,'{}')", [(str(i),) for i in range(5000)])
        db.execute("INSERT INTO stage_facts_v1 VALUES ('canonical','w','c',NULL,NULL,'{}')")
    first=sweep(store)
    assert first['legacy_fact_copies_removed']==4096
    assert first['migration_pending']
    assert retry_delay(first)==30
    second=sweep(store)
    assert second['legacy_fact_copies_removed']==904
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('select count(*) from fact_outbox_v1').fetchone()[0]==0
        assert db.execute('select count(*) from stage_facts_v1').fetchone()[0]==1
        assert db.execute('select ack from fact_ack_v1').fetchone()[0]==0
