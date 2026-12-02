"""Dry-run-first historical detail compaction.

The command only rewrites immutable content blobs and execution references. It
does not delete blobs; garbage collection is a separate operation after a
backup and a full reference audit.
"""
from __future__ import annotations

import json

from .db import fetch_all, fetch_one
from .ingest import compact_detail_for_storage
from .plog_summary import persist
from .store import get_content, put_content
from .error_logs import summary


def compact_success_details(store, *, apply: bool = False, batch_size: int = 200, after: int = 0, limit: int = 200) -> dict:
    """Compact successful execution details and return an auditable report."""
    if batch_size < 1 or batch_size > 5000:
        raise ValueError('batch_size must be between 1 and 5000')
    planned = []
    if not 1 <= limit <= 5000 or after < 0:
        raise ValueError('limit must be 1..5000 and after nonnegative')
    with store.connect(readonly=True) as conn:
        rows = fetch_all(conn, 'data_optimization.compact_success_details',
            "SELECT exec_id,detail_content_id,log_content_id,log_summary,accuracy_status "
            "FROM executions WHERE function_status='pass' AND detail_content_id IS NOT NULL "
            "AND exec_id>? ORDER BY exec_id LIMIT ?", (after, limit))
        for row in rows:
            raw = get_content(conn, row['detail_content_id'])
            if not raw:
                continue
            compact = compact_detail_for_storage(raw, function_status='pass',
                                                 accuracy_status=row['accuracy_status'])
            if compact == raw:
                continue
            planned.append({'exec_id': row['exec_id'], 'old_id': row['detail_content_id'],
                            'old_size': len(raw), 'new_size': len(compact),
                            'log_id': row['log_content_id'], 'fallback': row['log_summary'],
                            'compact': compact})
    if not apply:
        return {'apply': False, 'scanned': len(rows), 'next_after': rows[-1]['exec_id'] if rows else after, 'candidates': len(planned),
                'raw_bytes': sum(x['old_size'] for x in planned),
                'compact_bytes': sum(x['new_size'] for x in planned),
                'reclaimable_content': 0}
    changed = 0
    for start in range(0, len(planned), batch_size):
        with store.write() as conn:
            for item in planned[start:start + batch_size]:
                current = fetch_one(conn, 'data_optimization.current', 'SELECT detail_content_id,log_content_id,log_summary FROM executions WHERE exec_id=?',
                                    (item['exec_id'],))
                if current is None or tuple(current) != (item['old_id'], item['log_id'], item['fallback']):
                    raise ValueError(f'execution changed during migration: {item["exec_id"]}')
                new_id = put_content(conn, item['compact'])
                conn.execute('UPDATE executions SET detail_content_id=? WHERE exec_id=?',
                             (new_id, item['exec_id']))
                detail = json.loads(item['compact'])
                log = get_content(conn, item['log_id']) if item['log_id'] else None
                value = summary(detail, log.decode(errors='replace') if log else None,
                                item['fallback'])
                persist(conn, item['exec_id'], new_id, item['log_id'], item['fallback'], value)
                changed += 1
    return {'apply': True, 'scanned': len(rows), 'next_after': rows[-1]['exec_id'] if rows else after, 'candidates': len(planned), 'changed': changed,
            'raw_bytes': sum(x['old_size'] for x in planned),
            'compact_bytes': sum(x['new_size'] for x in planned),
            'reclaimable_content': 0}
