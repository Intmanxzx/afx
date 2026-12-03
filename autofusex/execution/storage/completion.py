"""Upload barrier for one execution Case, including auxiliary references."""
import json


def upload_ready(conn, attempt, seen=None):
    if 'execution_id' not in attempt.keys():
        return True  # Legacy records without staged scheduling.
    row = conn.execute('SELECT payload FROM contexts WHERE id=?', (attempt['execution_id'],)).fetchone()
    execution = json.loads(row[0]) if row else {}
    if execution.get('scheduling') == 'staged' and execution.get('round_id'):
        # save_case publishes this mapping and all stage facts in one transaction,
        # after every backend and auxiliary record worker has finished.
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='stage_attempts_v1'").fetchone():
            return False
        # Older clients mapped only requested backends, omitting eager peers.
        # Any mapping for this exact round still proves save_case committed.
        mapped = conn.execute('SELECT 1 FROM stage_attempts_v1 WHERE attempt_id=? AND case_id=?',
                              (attempt['id'], execution['round_id'])).fetchone()
        if not mapped and not conn.execute('SELECT 1 FROM stage_facts_v1 WHERE case_id=? LIMIT 1',
                                           (execution['round_id'],)).fetchone():
            return False
        expected = json.loads(execution.get('expected_backends') or '[]')
        if expected:
            backends = {r[0] for r in conn.execute(
                'SELECT a.backend FROM stage_facts_v1 s JOIN attempts a ON a.id=s.attempt_id WHERE s.case_id=?',
                (execution['round_id'],))}
            if not set(expected) <= backends:
                return False
        records = [json.loads(r[0]) for r in conn.execute(
            "SELECT payload FROM stage_facts_v1 WHERE case_id=?", (execution['round_id'],))]
        if any(r['kind'] == 'record' and r['state'] != 'succeeded' for r in records):
            return False
    seen = set() if seen is None else seen
    if attempt['id'] in seen:
        return True
    seen.add(attempt['id'])
    diagnostics = json.loads(execution.get('diagnostics') or '{}')
    references = [diagnostics.get('baseline_exec_uuid')]
    references.extend(c.get('reference_exec_uuid') for c in
                      diagnostics.get('accuracy_evidence', {}).get('comparisons', []))
    for identity in set(references) - {None, ''}:
        reference = conn.execute('SELECT * FROM attempts WHERE id=?', (identity,)).fetchone()
        if reference is None or not upload_ready(conn, reference, seen):
            return False
    return True
