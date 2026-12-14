"""Durable bounded queue for compiled execution artifacts.

The queue stores only metadata and a reference to an artifact file.  Payloads
stay on disk, claims are lease based, and abandoned claims are recoverable.
"""
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path


class QueueFull(Exception):
    pass


class CompiledArtifactQueue:
    def __init__(self, path, *, max_items=32, lease_seconds=300):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_items = int(max_items)
        self.lease_seconds = float(lease_seconds)
        self._lock = threading.RLock()
        self._db = self._connect()
        with self._lock:
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS artifacts (
                    id TEXT PRIMARY KEY, payload TEXT NOT NULL, state TEXT NOT NULL,
                    owner TEXT, leased_at REAL, created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS artifacts_ready ON artifacts(state, created_at);
            """)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA journal_mode=WAL')
        return db

    def close(self):
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def _recover(self, db):
        cutoff = time.time() - self.lease_seconds
        db.execute("UPDATE artifacts SET state='ready', owner=NULL, leased_at=NULL"
                   " WHERE state='leased' AND leased_at < ?", (cutoff,))

    def size(self):
        with self._lock:
            db = self._db
            self._recover(db)
            return db.execute("SELECT count(*) FROM artifacts WHERE state IN ('ready','leased')").fetchone()[0]

    def put(self, metadata):
        with self._lock:
            db = self._db
            self._recover(db)
            count = db.execute("SELECT count(*) FROM artifacts WHERE state IN ('ready','leased')").fetchone()[0]
            if count >= self.max_items:
                raise QueueFull('compiled artifact queue is full')
            identity = str(uuid.uuid4())
            now = time.time()
            db.execute("INSERT INTO artifacts(id,payload,state,created_at) VALUES(?,?, 'ready', ?)",
                       (identity, json.dumps(metadata, sort_keys=True), now))
            return identity

    def claim(self, owner):
        with self._lock:
            db = self._db
            db.execute('BEGIN IMMEDIATE')
            try:
                self._recover(db)
                row = db.execute("SELECT * FROM artifacts WHERE state='ready' ORDER BY created_at LIMIT 1").fetchone()
                if row is None:
                    db.execute('COMMIT')
                    return None
                now = time.time()
                changed = db.execute("UPDATE artifacts SET state='leased',owner=?,leased_at=? WHERE id=? AND state='ready'",
                                     (owner, now, row['id'])).rowcount
                if changed != 1:
                    db.execute('ROLLBACK')
                    return None
                db.execute('COMMIT')
                return dict(id=row['id'], metadata=json.loads(row['payload']))
            except BaseException:
                if db.in_transaction:
                    db.execute('ROLLBACK')
                raise

    def ack(self, identity, owner):
        with self._lock:
            db = self._db
            return db.execute("DELETE FROM artifacts WHERE id=? AND state='leased' AND owner=?",
                              (identity, owner)).rowcount == 1

    def requeue(self, identity, owner):
        with self._lock:
            db = self._db
            return db.execute("UPDATE artifacts SET state='ready',owner=NULL,leased_at=NULL"
                              " WHERE id=? AND state='leased' AND owner=?", (identity, owner)).rowcount == 1

    def clear(self):
        with self._lock:
            db = self._db
            rows = db.execute('SELECT payload FROM artifacts').fetchall()
            db.execute('DELETE FROM artifacts')
            return [json.loads(row['payload']) for row in rows]

    def metadata(self):
        with self._lock:
            db = self._db
            self._recover(db)
            return [json.loads(row['payload']) for row in db.execute("SELECT payload FROM artifacts")]
