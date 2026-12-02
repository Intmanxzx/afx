import sqlite3

from autofusex.execution.storage.retention_cursor import preserve


def test_pruned_archive_never_reuses_uploaded_cursor():
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE attempts(id TEXT PRIMARY KEY)')
        db.executemany('INSERT INTO attempts VALUES (?)', [('a',), ('b',), ('c',)])
        preserve(db)
        db.execute("DELETE FROM attempts WHERE id IN ('b','c')")
        db.execute("INSERT INTO attempts VALUES ('d')")
        assert db.execute("SELECT rowid FROM attempts WHERE id='d'").fetchone()[0] == 4
        db.execute('DELETE FROM attempts')
        preserve(db)
        db.execute("INSERT INTO attempts VALUES ('e')")
        assert db.execute('SELECT rowid FROM attempts').fetchone()[0] == 5
        db.execute("INSERT OR IGNORE INTO attempts VALUES ('e')")
        db.execute("INSERT INTO attempts VALUES ('f')")
        assert db.execute('SELECT rowid FROM attempts ORDER BY rowid').fetchall() == [(5,), (6,)]


def test_pruning_and_highwater_rollback_together():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE attempts(id TEXT PRIMARY KEY)')
    db.execute("INSERT INTO attempts VALUES ('a')")
    db.commit()
    db.execute('BEGIN IMMEDIATE')
    preserve(db)
    db.execute('DELETE FROM attempts')
    db.rollback()
    assert db.execute('SELECT id FROM attempts').fetchall() == [('a',)]
    preserve(db)
    db.execute("INSERT INTO attempts VALUES ('b')")
    assert db.execute("SELECT rowid FROM attempts WHERE id='b'").fetchone()[0] == 2
    db.close()
