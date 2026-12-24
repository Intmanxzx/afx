"""Explicit user-directed membership changes; automatic clustering stays separate."""
import uuid

from autofusex.server import db, issue_reports, issues, regression
from autofusex.server.store import now_ms

TYPES = {'F', 'A', 'P', 'C', 'MF', 'MA', 'MP', 'HF', 'HA', 'HP'}
DIMENSIONS = {'F': 'function', 'A': 'accuracy', 'P': 'performance', 'C': 'case_issue'}
LETTERS = {dimension: letter for letter, dimension in DIMENSIONS.items()}


def state(conn, case_id, arch=None):
    """One assignable source per chip, with the owner preferred over loose evidence."""
    current = db.fetch_all(conn, 'issue_assignment.members',
        'SELECT c.*, i.dimension FROM issue_current c JOIN issues i USING(issue_id) WHERE c.case_id=?', (case_id,))
    owners = {row['npu_arch']: dict(row) for row in current}
    candidates = sorted(unassigned_candidates(conn, case_id), key=lambda m: (m['backend'] != 'af-legacy', m['backend']))
    for candidate in candidates:
        owners.setdefault(candidate['npu_arch'], candidate)
    members = [owners[chip] for chip in sorted(owners) if arch in (None, chip)]
    dimensions = {m['dimension'] for m in members}
    return dict(members=members, dimensions=sorted(LETTERS[d] for d in dimensions if d in LETTERS))


def unassigned_candidates(conn, case_id):
    """Non-passing heads first, then the latest failing verify/regression evidence."""
    from autofusex.server import issues
    backends = issues.config(conn)['backends']
    found = {}
    placeholders = ','.join('?' for _ in backends)
    for row in db.fetch_all(conn, 'issue_assignment.unassigned_heads',
        f"SELECT h.backend,h.npu_arch,h.exec_id,e.function_status FROM execution_heads h "
        "JOIN executions e ON e.exec_id=h.exec_id JOIN cases c ON c.case_id=h.case_id "
        "AND c.case_revision=e.case_revision "
        f"WHERE h.case_id=? AND h.backend IN ({placeholders}) "
        "AND (e.function_status<>'pass' OR COALESCE(e.accuracy_status,'')<>'pass') "
        "AND NOT EXISTS(SELECT 1 FROM issue_current ic WHERE ic.case_id=h.case_id "
        "AND ic.npu_arch=h.npu_arch) ORDER BY h.backend,h.npu_arch",
        (case_id, *backends)):
        found[(row['backend'], row['npu_arch'])] = dict(
            case_id=case_id, backend=row['backend'], npu_arch=row['npu_arch'], issue_id=None,
            exec_id=row['exec_id'], evidence_exec_id=row['exec_id'],
            dimension='accuracy' if row['function_status'] == 'pass' else 'function')
    for row in db.fetch_all(conn, 'issue_assignment.unassigned_evidence',
        "SELECT ic.backend,ic.npu_arch,i.dimension,MAX(ic.round_no) AS round_no,"
        " MAX(ic.last_exec_id) AS evidence_exec_id,"
        " COALESCE((SELECT h.exec_id FROM execution_heads h WHERE h.case_id=ic.case_id "
        "  AND h.backend=ic.backend AND h.npu_arch=ic.npu_arch),"
        " (SELECT e.exec_id FROM executions e WHERE e.case_id=ic.case_id AND e.backend=ic.backend "
        "  AND e.npu_arch=ic.npu_arch ORDER BY e.exec_id DESC LIMIT 1)) AS exec_id "
        "FROM issue_cases ic JOIN issues i USING(issue_id) JOIN cases c ON c.case_id=ic.case_id "
        "WHERE ic.case_id=? AND ic.role IN ('affected','regression') AND ic.result='fail' "
        "AND ic.stale=0 AND ic.case_revision=c.case_revision AND ic.backend<>'' AND i.duplicate_of IS NULL "
        "GROUP BY ic.backend,ic.npu_arch ORDER BY ic.backend,ic.npu_arch", (case_id,)):
        key = (row['backend'], row['npu_arch'])
        # The manual decision is pinned to the current head so a refresh of the same
        # head keeps it; the failing round execution remains the affected evidence.
        if key not in found and row['exec_id'] is not None:
            found[key] = dict(case_id=case_id, backend=row['backend'], npu_arch=row['npu_arch'], issue_id=None,
                              exec_id=row['exec_id'], evidence_exec_id=row['evidence_exec_id'] or row['exec_id'],
                              dimension=row['dimension'])
    return list(found.values())


def assign(store, principal, case_id, body):
    principal.require_write()
    body = dict(body)
    request_key = body.pop('request_key', None)

    def action(conn):
        case = db.fetch_one(conn, 'issue_assignment.case', 'SELECT * FROM cases WHERE case_id=?', (case_id,))
        if case is None:
            raise issues.IssueError('not_found', 'case not found', 404)
        members = state(conn, case_id, body.get('npu_arch'))['members']
        skip_existing = body.get('skip_existing', False)
        if skip_existing and (body.get('task_id') is None or not body.get('target_issue_id')):
            raise issues.IssueError('invalid', 'skipping requires a round task and its current issue')
        task = None
        if body.get('task_id') is not None:
            task = db.fetch_one(conn, 'issue_assignment.round_task',
                "SELECT t.*,r.kind FROM retest_tasks t JOIN issues i ON i.issue_id=t.issue_id JOIN issue_rounds r ON r.issue_id=t.issue_id AND r.round_no=t.round_no "
                "LEFT JOIN round_transfers x ON x.task_id=t.task_id "
                "WHERE t.task_id=? AND t.case_id=? AND t.case_revision=? AND t.npu_arch=? "
                "AND i.status NOT IN ('closed','resolved') AND i.duplicate_of IS NULL "
                "AND t.status IN ('done','invalid','cancelled') "
                "AND ((x.task_id IS NOT NULL AND t.detail='pending_issue_assignment') OR "
                "(t.round_no=i.round_no AND (COALESCE(t.result,'')<>'pass') "
                "AND r.outcome IS NOT 'passed' AND i.status<>'summarizing'))",
                (body['task_id'], case_id, case['case_revision'], body.get('npu_arch')))
            if task is None or body.get('target_issue_id') == task['issue_id']:
                raise issues.IssueError('conflict', 'select an unresolved target in the current round and a different issue', 409)
            owner = next(iter(members), {})
            if skip_existing:
                if owner.get('issue_id') != body['target_issue_id']:
                    raise issues.IssueError('conflict', 'case membership changed; reload before skipping', 409)
                if task['result'] == 'skip' and task['detail'] != 'verification_error_changed':
                    raise issues.IssueError('conflict', 'round task has already been skipped', 409)
            elif owner.get('issue_id') not in (None, task['issue_id']):
                raise issues.IssueError('conflict', 'case already belongs to another issue', 409)
            evidence = db.fetch_one(conn, 'issue_assignment.task_evidence',
                'SELECT MAX(x.exec_id) FROM retest_task_execs x JOIN executions e USING(exec_id) '
                'WHERE x.task_id=? AND e.backend=?', (task['task_id'], task['required_backend']))[0]
            head = db.fetch_one(conn, 'issue_assignment.task_head',
                'SELECT exec_id FROM execution_heads WHERE case_id=? AND npu_arch=? AND backend=?',
                (case_id, task['npu_arch'], task['required_backend']))
            if head or evidence:
                members = [dict(backend=task['required_backend'], npu_arch=task['npu_arch'], issue_id=owner.get('issue_id'),
                                exec_id=head[0] if head else evidence, evidence_exec_id=evidence)]
        if not members:
            raise issues.IssueError('conflict',
                'case has no current issue membership and no failing result to assign', 409)
        if body.get('expected_issue_ids') is not None and set(body['expected_issue_ids']) != {
                r['issue_id'] for r in members if r['issue_id']}:
            raise issues.IssueError('conflict', 'case membership changed; reload before moving', 409)
        target_id = body.get('target_issue_id')
        operation_id = uuid.uuid4().hex
        stamp = now_ms()
        if target_id:
            if body.get('issue_type') or body.get('report'):
                raise issues.IssueError('invalid', 'existing target determines type and report')
            target = db.fetch_one(conn, 'issue_assignment.target', 'SELECT * FROM issues WHERE issue_id=?', (target_id,))
            if target is None:
                raise issues.IssueError('not_found', 'target issue not found', 404)
            if target['duplicate_of']:
                raise issues.IssueError('conflict', 'target issue has been merged', 409)
        else:
            kind = body.get('issue_type')
            if kind not in TYPES:
                raise issues.IssueError('invalid', 'issue_type is required to create an issue')
            report = body.get('report')
            if kind.startswith('H') and (not isinstance(report, str) or not report.strip()):
                raise issues.IssueError('invalid', 'a difficult issue requires an analysis report')
            title = body.get('title')
            if not isinstance(title, str) or not title.strip() or len(title) > 300:
                raise issues.IssueError('invalid', 'new issue title must contain 1..300 characters')
            cursor = conn.execute("INSERT INTO issues(issue_id,dimension,backend,signature,category,title,log_summary,status,"
                "first_seen_at,last_seen_at,updated_at,issue_type,comparison_scope) VALUES(?,?,?,?,?,?,?,'open',?,?,?,?,?)",
                ('pending-' + operation_id, DIMENSIONS[kind[-1]], members[0]['backend'], uuid.uuid4().bytes,
                 'manual', title, title, stamp, stamp, stamp, kind, 'mlir' if kind.startswith('M') else 'general'))
            target_id = kind + str(cursor.lastrowid)
            conn.execute('UPDATE issues SET issue_id=?,pair_no=? WHERE issue_no=?', (target_id, cursor.lastrowid, cursor.lastrowid))
        kind = 'skip_problem' if skip_existing else 'mark_problem' if task else 'case_move'
        conn.execute('INSERT INTO issue_operations(operation_id,actor,kind,source_issue_id,target_issue_id,reason,at) VALUES(?,?,?,?,?,?,?)',
                     (operation_id, principal.user_id, kind, task['issue_id'] if task else None, target_id, body.get('reason', ''), stamp))
        if not body.get('target_issue_id') and body.get('report'):
            issue_reports.append_report(conn, target_id, body['report'], principal.user_id, operation_id)
        if task:
            from autofusex.server.retests import _maybe_finish, record_issue_result
            if task['detail'] == 'pending_issue_assignment':
                # Historical and current rounds can both show the pending decision.
                conn.execute("UPDATE round_transfers SET target_issue_id=?,actor=? WHERE task_id IN ("
                             "SELECT task_id FROM retest_tasks WHERE issue_id=? AND case_id=? "
                             "AND case_revision=? AND npu_arch=? AND required_backend=? "
                             "AND detail='pending_issue_assignment')",
                             (target_id, principal.user_id, task['issue_id'], case_id,
                              case['case_revision'], task['npu_arch'], task['required_backend']))
                return dict(case_id=case_id, issue_id=target_id, operation_id=operation_id, moved_memberships=0)
            conn.execute('INSERT INTO round_transfers VALUES(?,?,?,?,?)',
                         (task['task_id'], target_id, principal.user_id, task['result'], task['detail']))
            detail = 'already_assigned' if skip_existing else 'pending_issue_assignment'
            conn.execute("UPDATE retest_tasks SET status='done',result='skip',detail=? WHERE task_id=?", (detail, task['task_id']))
            role = 'regression' if task['kind'] == 'regress' else 'affected'
            if skip_existing:
                record_issue_result(conn, task, role, 'skip')
            else:
                conn.execute("UPDATE issue_cases SET result='skip',pick_reason='transferred' WHERE issue_id=? AND round_no=? AND role=? AND case_id=? AND npu_arch=? AND backend=?",
                             (task['issue_id'], task['round_no'], role, case_id, task['npu_arch'], task['required_backend']))
            conn.execute('UPDATE issue_rounds SET finished_at=NULL,outcome=NULL WHERE issue_id=? AND round_no=?',
                         (task['issue_id'], task['round_no']))
            regression.refresh(conn, case_id, task['npu_arch'])
            _maybe_finish(conn, task['issue_id'], task['round_no'])
            return dict(case_id=case_id, issue_id=target_id, operation_id=operation_id, moved_memberships=0)
        changed = move_members(conn, case_id, case['case_revision'], members, target_id, operation_id, principal.user_id, stamp)
        return dict(case_id=case_id, issue_id=target_id, operation_id=operation_id, moved_memberships=changed)
    return issues.idempotent(store, principal, 'assign:' + str(case_id), request_key, body, action)


def inherit_transfer(conn, task, revision, result, detail):
    """Keep the new execution verdict as evidence for the pending transfer."""
    return conn.execute(
        "INSERT INTO round_transfers(task_id,target_issue_id,actor,original_result,original_detail) "
        "SELECT ?,x.target_issue_id,x.actor,?,? FROM retest_tasks old JOIN round_transfers x USING(task_id) "
        "JOIN issue_current cur ON cur.case_id=old.case_id AND cur.npu_arch=old.npu_arch "
        "AND cur.backend=old.required_backend AND cur.issue_id=old.issue_id "
        "WHERE old.issue_id=? AND old.case_id=? AND old.case_revision=? AND old.npu_arch=? "
        "AND old.required_backend=? AND old.round_no<? AND old.status='done' "
        "AND old.detail='pending_issue_assignment' ORDER BY old.round_no DESC,old.task_id DESC LIMIT 1",
        (task['task_id'], result, detail, task['issue_id'], task['case_id'], revision,
         task['npu_arch'], task['required_backend'], task['round_no'])).rowcount


def move_members(conn, case_id, revision, members, target_id, operation_id, actor, stamp, *, movement_source='manual'):
    changed = 0
    for member in members:
        exec_id = member['exec_id']
        conn.execute('INSERT INTO issue_manual_assignments VALUES(?,?,?,?,?) '
                     'ON CONFLICT(case_id,npu_arch) DO UPDATE SET backend=excluded.backend,exec_id=excluded.exec_id,issue_id=excluded.issue_id',
                     (case_id, member['backend'], member['npu_arch'], exec_id, target_id))
        evidence_exec_id = member.get('evidence_exec_id') or exec_id
        conn.execute("INSERT INTO issue_cases(issue_id,case_id,role,npu_arch,backend,case_revision,first_exec_id,last_exec_id,added_at) "
            "VALUES(?,?,'affected',?,?,?,?,?,?) ON CONFLICT(issue_id,role,case_id,npu_arch,backend) "
            "DO UPDATE SET case_revision=excluded.case_revision,last_exec_id=excluded.last_exec_id,stale=0", (target_id, case_id, member['npu_arch'], member['backend'],
              revision, evidence_exec_id, evidence_exec_id, stamp))
        conn.execute('INSERT INTO issue_current(case_id,backend,npu_arch,issue_id,exec_id) VALUES(?,?,?,?,?) '
                     'ON CONFLICT(case_id,npu_arch) DO UPDATE SET backend=excluded.backend,issue_id=excluded.issue_id,exec_id=excluded.exec_id',
                     (case_id, member['backend'], member['npu_arch'], target_id, exec_id))
        if member['issue_id'] == target_id:
            continue
        conn.execute('INSERT INTO issue_movements(operation_id,case_id,backend,npu_arch,from_issue_id,to_issue_id,exec_id,actor,source,at) '
            'VALUES(?,?,?,?,?,?,?,?,?,?)', (operation_id, case_id, member['backend'], member['npu_arch'], member['issue_id'],
              target_id, evidence_exec_id, actor, movement_source, stamp))
        changed += 1
    sources = {m['issue_id'] for m in members if m['issue_id']} - {target_id}
    for identity in sources | {target_id}:
        conn.execute("UPDATE issues SET membership_status=CASE WHEN duplicate_of IS NOT NULL THEN 'merged' "
            "WHEN EXISTS(SELECT 1 FROM issue_current WHERE issue_id=?) THEN 'active' ELSE 'empty' END, "
            "case_count=(SELECT COUNT(DISTINCT case_id) FROM issue_cases WHERE issue_id=? AND role='affected'),updated_at=? WHERE issue_id=?",
            (identity, identity, stamp, identity))
    for identity in sources:
        issues.close_unclaimed_empty(conn, identity)
    for arch in {member['npu_arch'] for member in members}:
        regression.refresh(conn, case_id, arch)
    return changed


def finalize_skips(conn, source, actor):
    """Apply the latest valid case/chip decision in the closing transaction."""
    rows = db.fetch_all(conn, 'issue_assignment.final_skips',
        "WITH decisions AS (SELECT t.*,ROW_NUMBER() OVER(PARTITION BY t.case_id,t.npu_arch "
        "ORDER BY t.round_no DESC,t.task_id DESC) AS position FROM retest_tasks t JOIN cases c USING(case_id) "
        "WHERE t.issue_id=? AND t.case_revision=c.case_revision AND t.status='done' AND t.result IN ('pass','fail','skip')) "
        "SELECT t.*,x.target_issue_id,cur.issue_id AS owner FROM decisions t "
        "LEFT JOIN round_transfers x USING(task_id) LEFT JOIN issue_current cur USING(case_id,npu_arch) "
        "WHERE position=1 AND result='skip' AND (detail IN ('pending_issue_assignment','verification_error_changed') OR detail LIKE '→ %') "
        "AND (cur.issue_id=? OR (cur.issue_id IS NULL AND detail='pending_issue_assignment' "
        "AND NOT EXISTS(SELECT 1 FROM issue_movements m WHERE m.case_id=t.case_id AND m.npu_arch=t.npu_arch AND m.at>t.finished_at)))",
        (source, source))
    cfg = issues.config(conn)
    for task in rows:
        key = task['case_id'], task['npu_arch']
        executions = db.fetch_all(conn, 'issue_assignment.close_executions',
            'SELECT e.* FROM retest_task_execs x JOIN executions e USING(exec_id) WHERE x.task_id=? ORDER BY e.exec_id',
            (task['task_id'],))
        results = {row['backend']: row for row in executions}
        evidence = results.get(task['required_backend'])
        head = db.fetch_one(conn, 'issue_assignment.close_head',
            'SELECT e.* FROM execution_heads h JOIN executions e USING(exec_id) WHERE h.case_id=? AND h.npu_arch=? '
            'AND h.backend=? AND e.case_revision=?', (*key, task['required_backend'], task['case_revision']))
        newer_head = head is not None and evidence is not None and (head['created_at'], head['exec_id']) > (evidence['created_at'], evidence['exec_id'])
        if newer_head or evidence is None:
            evidence = head
        if evidence is None:
            continue
        target = task['target_issue_id']
        stamp = now_ms()
        if issues.accuracy_pass(evidence) and newer_head:
            target = None
            if task['owner']:
                conn.execute('DELETE FROM issue_current WHERE case_id=? AND npu_arch=? AND issue_id=?', (*key, source))
                conn.execute('DELETE FROM issue_manual_assignments WHERE case_id=? AND npu_arch=? AND issue_id=?', (*key, source))
                conn.execute('INSERT INTO issue_movements(case_id,npu_arch,backend,from_issue_id,exec_id,actor,source,at) '
                             "VALUES(?,?,?,?,?,?,'issue_closed',?)", (*key, task['required_backend'], source, evidence['exec_id'], actor, stamp))
        else:
            if target is None:
                traits = issues.case_traits(conn, key[0])
                dimension, signature, summary, _ = issues._classify_execution(conn, evidence, results.get(cfg['anchor']), cfg, traits)
                if not signature:
                    continue
                target = issues._attach(conn, dimension, evidence['backend'], *signature, summary, evidence, traits)
            else:
                # The chosen destination may have been merged while the source was open.
                while True:
                    merged = db.fetch_one(conn, 'issue_assignment.close_target', 'SELECT duplicate_of FROM issues WHERE issue_id=?', (target,))[0]
                    if not merged:
                        break
                    target = merged
            if target == source:
                continue
            member = dict(backend=evidence['backend'], npu_arch=key[1], issue_id=task['owner'],
                          exec_id=head['exec_id'] if head else evidence['exec_id'], evidence_exec_id=evidence['exec_id'])
            move_members(conn, key[0], task['case_revision'], [member], target, None, actor, stamp, movement_source='issue_closed')
            if task['target_issue_id'] and target != task['target_issue_id']:
                conn.execute('UPDATE round_transfers SET target_issue_id=? WHERE task_id=?', (target, task['task_id']))
            elif not task['target_issue_id']:
                conn.execute('INSERT INTO round_transfers VALUES(?,?,?,?,?)', (task['task_id'], target, actor, 'skip', task['detail']))
        conn.execute("UPDATE retest_tasks SET detail=? WHERE task_id=?", ('close_assignment_finished' if target else 'close_assignment_pass', task['task_id']))
    if rows:
        conn.execute("UPDATE issues SET membership_status=CASE WHEN EXISTS(SELECT 1 FROM issue_current WHERE issue_id=?) "
                     "THEN 'active' ELSE 'empty' END WHERE issue_id=?", (source, source))


def history(store, *, case_id=None, issue_id=None, before=None, limit=20):
    if (case_id is None) == (issue_id is None) or not 1 <= limit <= 100:
        raise issues.IssueError('invalid', 'specify one case or issue and a valid limit')
    predicate, args = ('m.case_id=?', [case_id]) if case_id is not None else (
        '(m.from_issue_id=? OR m.to_issue_id=?)', [issue_id, issue_id])
    rows = db.fetch_all(store.reader(), 'issue_assignment.history',
        'SELECT m.*,o.reason FROM issue_movements m LEFT JOIN issue_operations o USING(operation_id) '
        f'WHERE {predicate} AND (? IS NULL OR m.movement_id<?) ORDER BY m.movement_id DESC LIMIT ?',
        [*args, before, before, limit + 1])
    return dict(movements=[dict(row) for row in rows[:limit]],
                next_cursor=rows[limit-1]['movement_id'] if len(rows) > limit else None)


def operations(store, issue_id, *, before=None, limit=20):
    if not 1 <= limit <= 100:
        raise issues.IssueError('invalid', 'invalid limit')
    rows = db.fetch_all(store.reader(), 'issue_assignment.operations',
        'SELECT rowid AS sequence,* FROM issue_operations WHERE (source_issue_id=? OR target_issue_id=?) '
        'AND (? IS NULL OR rowid<?) ORDER BY rowid DESC LIMIT ?',
        (issue_id, issue_id, before, before, limit + 1))
    return dict(operations=[dict(row) for row in rows[:limit]],
                next_cursor=rows[limit-1]['sequence'] if len(rows) > limit else None)
