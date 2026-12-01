"""Durable refresh jobs; completion is committed atomically with the changes."""
from autofusex.server import db as read_db
import json
import threading
import uuid
from collections import Counter
from contextlib import contextmanager
from .store import now_ms
from .classification_rules import merge_builtins, plan
from .reclassification import apply_rule_changes


class RefreshJobs:
    def __init__(self, store):
        self.store = store
        self.lock = threading.Lock()
        self.thread = None
        self.phase = {}
        self.admission = threading.Lock()
        self.preview_active = False

    def list(self):
        return [self.get(r[0]) for r in read_db.fetch_all(self.store.reader(), 'classification_jobs.list',
            'SELECT job_id FROM classification_jobs ORDER BY created_at DESC LIMIT 30')]

    def get(self, job_id):
        row = read_db.fetch_one(self.store.reader(), 'classification_jobs.get.1', 'SELECT * FROM classification_jobs WHERE job_id=?', (job_id,))
        if row is None: raise LookupError('refresh job not found')
        result = dict(row)
        result.pop('rules')
        result['result'] = json.loads(result['result']) if result['result'] else None
        if job_id in self.phase: result['phase'] = self.phase[job_id]
        return result

    def busy(self):
        return self.preview_active or read_db.fetch_one(self.store.reader(), 'classification_jobs.busy.1', "SELECT 1 FROM classification_jobs WHERE status IN ('queued','running') LIMIT 1") is not None

    @contextmanager
    def exclusive(self):
        if not self.admission.acquire(blocking=False):
            raise ValueError('已有预览或刷新任务正在执行，请等待任务结束')
        try:
            if self.busy():
                raise ValueError('已有预览或刷新任务正在执行，请等待任务结束')
            self.preview_active = True
            try:
                yield
            finally:
                self.preview_active = False
        finally:
            self.admission.release()

    def preview(self, actor, rules):
        with self.exclusive():
            return self._preview(actor, rules)

    def submit(self, actor, request_key, rules, preview_id=None):
        if not self.admission.acquire(blocking=False):
            raise ValueError('已有预览或刷新任务正在执行，请等待任务结束')
        try:
            return self._submit(actor, request_key, rules, preview_id)
        finally:
            self.admission.release()

    def _preview(self, actor, rules):
        rules = merge_builtins(rules)
        changes = plan(self.store, rules)
        preview_id = str(uuid.uuid4())
        with self.store.write() as conn:
            conn.execute('INSERT INTO classification_previews VALUES(?,?,?,?,?)',
                         (preview_id, actor, json.dumps(rules, sort_keys=True), json.dumps(changes), now_ms()))
        return {'preview_id': preview_id, 'changes': changes, 'count': len(changes), 'applied': False}

    def _submit(self, actor, request_key, rules, preview_id=None):
        rules = json.dumps(merge_builtins(rules), sort_keys=True)
        with self.store.write() as conn:
            snapshot = None
            if preview_id:
                snapshot = read_db.fetch_one(conn, 'classification_jobs._submit.2', 'SELECT * FROM classification_previews WHERE preview_id=? AND actor=?', (preview_id, actor))
                if snapshot is None or snapshot['rules'] != rules:
                    raise ValueError('预览不存在或规则已变化，请重新预览')
            old = read_db.fetch_one(conn, 'classification_jobs._submit.1', 'SELECT job_id,rules,preview_id FROM classification_jobs WHERE actor=? AND request_key=?', (actor, request_key))
            if old:
                if old['rules'] != rules or old['preview_id'] != preview_id: raise ValueError('request key reused with different rules or preview')
                job_id = old['job_id']
            else:
                if read_db.fetch_one(conn, 'classification_jobs._submit.3', "SELECT 1 FROM classification_jobs WHERE status IN ('queued','running')"):
                    raise ValueError('已有分类刷新任务，请在任务列表查看状态')
                job_id = str(uuid.uuid4())
                conn.execute('INSERT INTO classification_jobs(job_id,actor,request_key,rules,status,phase,created_at,updated_at,preview_id) VALUES(?,?,?,?,?,?,?,?,?)',
                             (job_id, actor, request_key, rules, 'queued', 'queued', now_ms(), now_ms(), preview_id))
        self.start()
        return self.get(job_id)

    def start(self):
        with self.lock:
            if self.thread and self.thread.is_alive(): return
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def _run(self):
        # Queued/running rows survive process restarts. No edits can have been
        # committed without the completed status, so retry is safe.
        try:
            while True:
                with self.store.connect() as conn:
                    row = read_db.fetch_one(conn, 'classification_jobs._run.1', "SELECT * FROM classification_jobs WHERE status IN ('queued','running') ORDER BY created_at LIMIT 1")
                if row is None: return
                job_id = row['job_id']
                try:
                    if row['preview_id']:
                        with self.store.connect() as conn:
                            snapshot = read_db.fetch_one(conn, 'classification_jobs._run.3', 'SELECT changes FROM classification_previews WHERE preview_id=?', (row['preview_id'],))
                        if snapshot is None: raise ValueError('预览快照不存在，请重新预览')
                        changes = json.loads(snapshot['changes'])
                        self._update(job_id, status='running', phase='applying', scanned=len(changes))
                    else:
                        self._update(job_id, status='running', phase='scanning')
                        changes = plan(self.store, json.loads(row['rules']), progress=lambda n,m: self._update(job_id, scanned=n, matched=m))
                    self._update(job_id, phase='applying', matched=len(changes))
                    result = json.dumps({'count':len(changes), 'batch_id':job_id,
                                         'rules':dict(Counter(c['rule_id'] for c in changes)), 'samples':changes[:50]})
                    def complete(conn):
                        conn.execute("UPDATE classification_jobs SET status='completed',phase='completed',result=?,updated_at=? WHERE job_id=?", (result,now_ms(),job_id))
                    apply_rule_changes(self.store, job_id, changes,
                                       progress=lambda phase: self.phase.update({job_id:phase}), complete=complete)
                except Exception as exc:
                    self._update(job_id, status='failed', phase='failed', error=str(exc)[:2000])
                finally:
                    self.phase.pop(job_id, None)
        finally:
            # Serialize worker exit with submit so a just-enqueued row cannot
            # be left without a worker.
            with self.lock:
                self.thread = None
                with self.store.connect() as conn:
                    pending = read_db.fetch_one(conn, 'classification_jobs._run.2', "SELECT 1 FROM classification_jobs WHERE status IN ('queued','running')")
                if pending:
                    self.thread = threading.Thread(target=self._run, daemon=True)
                    self.thread.start()

    def _update(self, job_id, **values):
        with self.store.write() as conn:
            values['updated_at'] = now_ms()
            conn.execute('UPDATE classification_jobs SET '+','.join(k+'=?' for k in values)+' WHERE job_id=?', (*values.values(),job_id))
