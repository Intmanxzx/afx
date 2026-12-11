"""Frozen case membership and demand-driven production of manual retests."""
import json
import secrets
from itertools import islice
from tempfile import SpooledTemporaryFile

from autofusex.server import case_queries, db, search
from autofusex.server.issues import IssueError
from autofusex.server.store import now_ms

PAGE_SIZE = 128
DEMAND_WINDOW_MS = 300_000
MAX_READY_TARGET = 4096
MAX_CASES_PER_WRITE = 256


def demand(conn, owner, batch, backends, arch=None, sources=None):
    """Count each recently polling eligible machine once, at its latest claim limit."""
    return db.scalar(conn, 'retests.demand', """SELECT COALESCE(SUM(d.capacity),0)
        FROM retest_claim_demand d JOIN clients c USING(client_id)
        JOIN retest_batch_users u ON u.user_id=c.user_id AND u.requested_by=? AND u.batch=?
        WHERE d.claimed_at>? AND c.deleted_at IS NULL AND (? IS NULL OR c.npu_arch=?)
        AND EXISTS (SELECT 1 FROM json_each(d.backends) b WHERE b.value IN (SELECT value FROM json_each(?)))
        AND EXISTS (SELECT 1 FROM json_each(d.sources) s WHERE s.value IN (SELECT value FROM json_each(?)))""",
        (owner, batch, now_ms()-DEMAND_WINDOW_MS, arch, arch, json.dumps(list(backends)),
         json.dumps(sources or ['nnsmith','baize_torch'])))


def fill(conn, owner, batch, options, shortage):
    # Estimate fanout before selecting cases. Stop early at the actual task budget.
    fanout = len(options['backends']) * options.get('repetitions', 1)
    remaining = min(MAX_CASES_PER_WRITE, max(1, (shortage + fanout - 1) // fanout))
    created = skipped = 0
    while remaining > 0 and created < shortage:
        tasks, missing, consumed = produce(conn, owner, batch, remaining)
        if not consumed:
            break
        remaining -= consumed
        created += tasks
        skipped += missing
    return created, skipped


def prepare(store, principal, source):
    principal.require_write()
    if 'filters' in source:
        cohort = case_queries.selection(search.visual_query(**source['filters']))
        sql, args = cohort.sql, cohort.args
    elif 'previous_batch' in source:
        sql = "SELECT DISTINCT case_id FROM retest_tasks WHERE requested_by=? AND batch=? AND issue_id=''"
        args = (principal.user_id, source['previous_batch'])
    else:
        from autofusex.server.baize_imports import register_for_retest
        selected = list(dict.fromkeys(source['cases']))
        register_for_retest(store, principal, selected)
        sql = 'SELECT c.case_id FROM json_each(?) j JOIN cases c ON c.case_key=j.value ORDER BY j.key'
        args = (json.dumps(selected),)
    # Hold a read snapshot during the expensive search. The spool rolls over
    # to disk for large plans, keeping the writer available to other clients.
    with SpooledTemporaryFile(max_size=256*1024, mode='w+t', encoding='ascii') as pages:
        conn = store.reader()
        with db.snapshot(conn):
            if 'previous_batch' in source:
                existing = db.fetch_one(conn, 'retests.previous_plan', 'SELECT p.plan_id,p.cases FROM retest_producers b '
                    'JOIN retest_plans p USING(plan_id) WHERE b.owner=? AND b.batch=?', args)
                if existing:
                    if not db.scalar(conn, 'retests.previous_exclusions', 'SELECT 1 FROM retest_exclusions WHERE owner=? AND batch=? LIMIT 1', args):
                        return dict(plan_id=existing[0], count=existing[1])
                    sql = ("SELECT j.value FROM retest_plan_pages q JOIN json_each(q.ids) j WHERE q.plan_id=? "
                           "AND NOT EXISTS (SELECT 1 FROM retest_exclusions x WHERE x.owner=? AND x.batch=? AND x.case_id=j.value) "
                           "ORDER BY q.page,j.key")
                    args = (existing[0], *args)
            count = 0
            with db.scan(conn, 'retests.freeze_plan', sql, args, batch_size=PAGE_SIZE) as rows:
                while members := [row[0] for row in islice(rows, PAGE_SIZE)]:
                    pages.write(json.dumps(members) + '\n')
                    count += len(members)
        if 'cases' in source and count != len(selected):
            raise IssueError('not_found', 'unknown selected case', 404)
        plan = secrets.token_hex(16)
        pages.seek(0)
        with store.write() as conn:
            conn.execute('DELETE FROM retest_plans WHERE created_at<? AND NOT EXISTS '
                         '(SELECT 1 FROM retest_producers p WHERE p.plan_id=retest_plans.plan_id)', (now_ms()-3600000,))
            conn.execute('INSERT INTO retest_plans VALUES(?,?,?,?)', (plan, principal.user_id, now_ms(), count))
            conn.executemany('INSERT INTO retest_plan_pages VALUES(?,?,?)',
                             ((plan, page, ids) for page, ids in enumerate(pages)))
    return dict(plan_id=plan, count=count)


def produce(conn, owner, batch, limit=PAGE_SIZE):
    row = db.fetch_one(conn, 'retests.plan_page', 'SELECT b.*,p.cases,q.ids FROM retest_producers b '
        'JOIN retest_plans p USING(plan_id) JOIN retest_plan_pages q ON q.plan_id=b.plan_id AND q.page=b.next_page '
        "WHERE b.owner=? AND b.batch=? AND b.state='active'", (owner,batch))
    if not row:
        return 0, 0, 0
    options = json.loads(row['options'])
    offset = row['processed'] % PAGE_SIZE
    page = json.loads(row['ids'])
    ids = page[offset:offset+limit]
    now = now_ms()
    # Resolve heads, revision and Baize fallback once for this entire cursor page.
    targets = db.fetch_all(conn, 'retests.page_targets', '''WITH members AS MATERIALIZED (
        SELECT c.case_id,c.case_revision,c.case_source,j.key AS position FROM json_each(?) j JOIN cases c ON c.case_id=j.value WHERE NOT EXISTS (SELECT 1 FROM retest_exclusions x WHERE x.owner=? AND x.batch=? AND x.case_id=c.case_id)),
      heads AS MATERIALIZED (SELECT h.case_id,h.backend,h.npu_arch FROM members m JOIN execution_heads h USING(case_id)),
      available AS MATERIALIZED (SELECT DISTINCT npu_arch FROM clients c JOIN retest_batch_users u USING(user_id)
        WHERE u.requested_by=? AND u.batch=? AND c.deleted_at IS NULL AND c.last_seen_at>? AND c.npu_arch NOT IN ('','unknown')),
      pairs AS (SELECT m.*,b.value AS backend,b.key AS lane FROM members m CROSS JOIN json_each(?) b)
      SELECT p.case_id,p.case_revision,p.backend,COALESCE(?,h.npu_arch,f.npu_arch,a.npu_arch) AS arch
      FROM pairs p LEFT JOIN heads h ON ? IS NULL AND h.case_id=p.case_id AND h.backend=p.backend
      LEFT JOIN (SELECT DISTINCT case_id,npu_arch FROM heads WHERE backend<>'cpu' AND npu_arch<>'') f
        ON ? IS NULL AND h.case_id IS NULL AND f.case_id=p.case_id
      LEFT JOIN available a ON ? IS NULL AND h.case_id IS NULL AND f.case_id IS NULL AND p.case_source='baize_torch'
      ORDER BY p.position,p.lane,arch''', (json.dumps(ids), owner, batch, owner,batch, now-300000, json.dumps(options['backends']),
                                         *(options.get('npu_arch'),)*4))
    skipped = sum(t['arch'] is None for t in targets)
    created = conn.executemany('''INSERT INTO retest_tasks(issue_id,round_no,case_id,case_revision,npu_arch,
        backends,required_backend,required_version,required_sha256,status,created_at,task_kind,requested_by,batch,
        force_coverage,update_latest_result) VALUES('',0,?,?,?,?,?,'*','*','pending',?,'retest',?,?,?,?)''',
        ((t['case_id'],t['case_revision'],t['arch'],'cpu,'+t['backend'],t['backend'],now,owner,batch,
          options.get('force', False),options.get('update_latest_result', False)) for t in targets if t['arch'] is not None
         for _ in range(options.get('repetitions',1)))).rowcount
    processed = row['processed'] + len(ids)
    conn.execute('UPDATE retest_producers SET next_page=next_page+?,processed=?,skipped=skipped+?,state=? WHERE owner=? AND batch=?',
                 (offset+len(ids)==len(page), processed, skipped, 'ready' if processed == row['cases'] else 'active', owner,batch))
    return created, skipped, len(ids)


def refill(conn, user, arch, installed, sources):
    # Probe a bounded window of work eligible for this claimant. Other backends'
    # idle tasks must not prevent this one from pulling the next cursor page.
    jobs = db.fetch_all(conn, 'retests.refill_candidates', """SELECT b.owner,b.batch,b.options FROM retest_producers b
      JOIN retest_batch_users u ON u.requested_by=b.owner AND u.batch=b.batch
      WHERE b.state='active' AND u.user_id=? AND EXISTS (SELECT 1 FROM json_each(b.options,'$.backends')
        WHERE value IN (SELECT value FROM json_each(?))) AND (json_extract(b.options,'$.npu_arch') IS NULL OR json_extract(b.options,'$.npu_arch')=?)
      ORDER BY b.next_page,b.owner,b.batch""", (user,json.dumps(list(installed)),arch))
    for job in jobs:
        options = json.loads(job['options'])
        backends = sorted(set(options['backends']).intersection(installed))
        capacity = demand(conn,job['owner'],job['batch'],backends,arch,sources)
        low = min(MAX_READY_TARGET//2, max(1, 2*capacity))
        ready = db.scalar(conn, 'retests.ready_count', """SELECT COUNT(*) FROM (
          SELECT 1 FROM retest_tasks t JOIN cases c USING(case_id)
          WHERE t.requested_by=? AND t.batch=? AND t.issue_id='' AND t.status='pending' AND t.npu_arch=?
          AND (t.lease_expires_at IS NULL OR t.lease_expires_at<=?)
          AND t.required_backend IN (SELECT value FROM json_each(?)) AND c.case_source IN (SELECT value FROM json_each(?)) LIMIT ?)""",
          (job['owner'], job['batch'], arch, now_ms(), json.dumps(backends), json.dumps(sources), low))
        if ready < low:
            fill(conn,job['owner'],job['batch'],options,2*low-ready)
            break
