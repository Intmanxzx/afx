"""Dry-run-first historical detail compaction.

The command only rewrites immutable content blobs and execution references. It
does not delete blobs; garbage collection is a separate operation after a
backup and a full reference audit.
"""
from __future__ import annotations

import json

from .db import fetch_all, fetch_one
from .ingest import compact_detail_for_storage, compact_timing_detail, validate_item, UploadError
from .plog_summary import persist
from .store import get_content, put_content
from .store import canonical_json
from .error_logs import summary


def detach_redundant_uploads(store, *, apply=False, after=0, limit=200):
    """Detach only uploads whose classification inputs survive verbatim.

    A missing original field stays missing; never manufacture reported labels
    from a later classifier result. Content deletion is deliberately separate.
    """
    if not 1 <= limit <= 5000 or after < 0:
        raise ValueError('invalid page')
    planned = []
    with store.connect(readonly=True) as conn:
        rows = fetch_all(conn, 'data_optimization.upload_page',
            'SELECT * FROM executions WHERE exec_id>? AND raw_upload_content_id IS NOT NULL '
            'ORDER BY exec_id LIMIT ?', (after, limit), timeout=30)
        for row in rows:
            original = json.loads(get_content(conn, row['raw_upload_content_id']))
            try:
                normalized = validate_item(original)
            except (UploadError, TypeError, ValueError):
                continue
            if set(original) - (set(normalized) | {'capture_version'}):
                # Unknown extension data has no proven durable replacement.
                continue
            if not original.get('function_status'):
                continue
            # A replaced case may still have its historical spec only in raw.
            # Keep that upload until historical spec storage is migrated too.
            case = original.get('case') or {}
            if case.get('spec') is not None:
                saved = fetch_one(conn, 'data_optimization.case_spec',
                    'SELECT spec_content_id FROM cases WHERE case_id=?', (row['case_id'],))
                spec = get_content(conn, saved[0]) if saved and saved[0] else None
                if canonical_json(case['spec']) != spec:
                    continue
            if original.get('log_summary') != row['log_summary']:
                continue
            log = get_content(conn, row['log_content_id']) if row['log_content_id'] else None
            original_log = original.get('log')
            if (original_log.encode() if original_log else None) != log:
                continue
            detail = get_content(conn, row['detail_content_id']) if row['detail_content_id'] else None
            original_detail = original.get('detail')
            if (canonical_json(original_detail) if original_detail is not None else None) != detail:
                continue
            # Preserve explicit null stages, and reject contradictory saved declarations.
            status, stage = original['function_status'], original.get('fail_stage')
            if row['reported_status'] is not None and (row['reported_status'], row['reported_stage']) != (status, stage):
                continue
            planned.append((row, status, stage))
    if apply:
        for row, status, stage in planned:
            with store.write() as conn:
                current = fetch_one(conn, 'data_optimization.upload_current',
                    'SELECT * FROM executions WHERE exec_id=?', (row['exec_id'],))
                if dict(current) != dict(row):
                    raise ValueError('execution changed during upload migration')
                conn.execute('UPDATE executions SET reported_status=?,reported_stage=?,raw_upload_content_id=NULL WHERE exec_id=?',
                             (status, stage, row['exec_id']))
    return {'scanned': len(rows), 'next_after': rows[-1]['exec_id'] if rows else after,
            'eligible': len(planned), 'changed': len(planned) if apply else 0}


def compact_success_details(store, *, apply: bool = False, batch_size: int = 200, after: int = 0, limit: int = 200, timing_only: bool = False) -> dict:
    """Compact successful execution details and return an auditable report."""
    if batch_size < 1 or batch_size > 5000:
        raise ValueError('batch_size must be between 1 and 5000')
    planned = []
    if not 1 <= limit <= 5000 or after < 0:
        raise ValueError('limit must be 1..5000 and after nonnegative')
    predicate = "1=1" if timing_only else "function_status='pass'"
    with store.connect(readonly=True) as conn:
        rows = fetch_all(conn, 'data_optimization.compact_success_details',
            "SELECT exec_id,detail_content_id,log_content_id,log_summary,accuracy_status,function_status,backend,reported_status,reported_stage,fail_stage "
            f"FROM executions WHERE {predicate} AND detail_content_id IS NOT NULL "
            "AND exec_id>? ORDER BY exec_id LIMIT ?", (after, limit))
        for row in rows:
            raw = get_content(conn, row['detail_content_id'])
            if not raw:
                continue
            compact = compact_timing_detail(raw) if timing_only else compact_detail_for_storage(raw, function_status='pass',
                                                 accuracy_status=row['accuracy_status'])
            if compact == raw:
                continue
            log = get_content(conn, row['log_content_id']) if row['log_content_id'] else None
            from .failure_attribution import classify
            inputs = dict(backend=row['backend'],
                          declared_status=row['reported_status'] or row['function_status'],
                          declared_stage=row['reported_stage'] if row['reported_status'] else row['fail_stage'],
                          summary=row['log_summary'], log=log)
            if classify(**inputs, detail=raw) != classify(**inputs, detail=compact):
                continue
            log_text = log.decode(errors='replace') if log else None
            old_summary = summary(json.loads(raw), log_text, row['log_summary'])
            new_summary = summary(json.loads(compact), log_text, row['log_summary'])
            if new_summary != old_summary:
                # A success record can still carry a diagnostic used by custom
                # rules. Do not silently change its public error evidence.
                continue
            planned.append({'exec_id': row['exec_id'], 'old_id': row['detail_content_id'],
                            'old_size': len(raw), 'new_size': len(compact),
                            'log_id': row['log_content_id'], 'fallback': row['log_summary'],
                            'compact': compact, 'summary': new_summary,
                            'accuracy_status': row['accuracy_status'], 'function_status': row['function_status']})
    if not apply:
        return {'apply': False, 'scanned': len(rows), 'next_after': rows[-1]['exec_id'] if rows else after, 'candidates': len(planned),
                'raw_bytes': sum(x['old_size'] for x in planned),
                'compact_bytes': sum(x['new_size'] for x in planned),
                'reclaimable_content': 0}
    changed = 0
    for start in range(0, len(planned), batch_size):
        with store.write() as conn:
            for item in planned[start:start + batch_size]:
                current = fetch_one(conn, 'data_optimization.current', 'SELECT detail_content_id,log_content_id,log_summary,function_status,accuracy_status FROM executions WHERE exec_id=?',
                                    (item['exec_id'],))
                if current is None or tuple(current) != (item['old_id'], item['log_id'], item['fallback'], item['function_status'], item['accuracy_status']):
                    raise ValueError(f'execution changed during migration: {item["exec_id"]}')
                new_id = put_content(conn, item['compact'])
                conn.execute('UPDATE executions SET detail_content_id=? WHERE exec_id=?',
                             (new_id, item['exec_id']))
                persist(conn, item['exec_id'], new_id, item['log_id'], item['fallback'], item['summary'])
                changed += 1
    return {'apply': True, 'scanned': len(rows), 'next_after': rows[-1]['exec_id'] if rows else after, 'candidates': len(planned), 'changed': changed,
            'raw_bytes': sum(x['old_size'] for x in planned),
            'compact_bytes': sum(x['new_size'] for x in planned),
            'reclaimable_content': 0}
