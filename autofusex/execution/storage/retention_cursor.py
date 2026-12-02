"""Preserve upload cursor ordering when pruning the newest result rows."""


def preserve(conn):
    """Call within the pruning transaction, before deleting attempts.

    The trigger covers all writers, including archive import. A one-row
    high-water mark contains no result data and survives an empty archive.
    """
    conn.execute('CREATE TABLE IF NOT EXISTS retention_rowid_v1 '
                 '(id INTEGER PRIMARY KEY CHECK(id=1), high INTEGER NOT NULL)')
    conn.execute('INSERT OR IGNORE INTO retention_rowid_v1 VALUES (1,0)')
    conn.execute('UPDATE retention_rowid_v1 SET high=max(high, '
                 '(SELECT coalesce(max(rowid),0) FROM attempts)) WHERE id=1')
    conn.execute('''CREATE TRIGGER IF NOT EXISTS retention_attempt_rowid_v1
        AFTER INSERT ON attempts BEGIN
        UPDATE attempts SET rowid=(SELECT high+1 FROM retention_rowid_v1 WHERE id=1)
        WHERE id=NEW.id AND NEW.rowid <= (SELECT high FROM retention_rowid_v1 WHERE id=1);
        UPDATE retention_rowid_v1 SET high=max(high,
            (SELECT rowid FROM attempts WHERE id=NEW.id)) WHERE id=1;
        END''')
