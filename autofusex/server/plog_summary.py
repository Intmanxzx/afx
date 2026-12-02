"""Compatibility entry point for the public error summary."""
from autofusex.server import db as read_db
import json
import re

EXTRACTOR_VERSION = 1

_ERROR = re.compile(r'(?<![A-Za-z])ERROR(?![A-Za-z])')


def first_error(lines):
    if not isinstance(lines, list):
        return None
    for line in lines:
        if isinstance(line, str) and _ERROR.search(line):
            return line.strip()[:500]
    return None


def extract(detail=None, log=None):
    from autofusex.server.error_logs import summary
    return summary(detail, log)


def attach(conn, row, cache=None, *, evidence=None):
    from autofusex.server.store import get_content
    ids = evidence if evidence is not None else read_db.fetch_one(conn, 'plog_summary.attach.2', 'SELECT detail_content_id,log_content_id,log_summary FROM executions WHERE exec_id=?', (row['exec_id'],))
    saved = read_db.fetch_one(conn, 'plog_summary.attach.1', 'SELECT summary FROM execution_error_summaries WHERE exec_id=? '
        'AND detail_content_id IS ? AND log_content_id IS ? AND fallback IS ? '
        'AND extractor_version=?', (row['exec_id'], *ids, EXTRACTOR_VERSION))
    if saved is not None:
        row['log_summary'] = saved[0]
        return
    def load():
        detail, log, complete = None, None, True
        if ids[0] is not None:
            raw = get_content(conn, ids[0])
            complete = raw is not None
            if raw:
                try: detail = json.loads(raw)
                except (ValueError, UnicodeError): pass
        if ids[1] is not None:
            raw = get_content(conn, ids[1])
            complete = complete and raw is not None
            if raw: log = raw.decode(errors='replace')
        from autofusex.server.error_logs import summary
        return summary(detail, log, ids[2]), complete
    # Content IDs and fallback text determine the result, independently of
    # classification changes. Missing restored blobs must be retried later.
    value, _ = cache.get(tuple(ids), load) if cache is not None else load()
    row['log_summary'] = value


def persist(conn, exec_id, detail_id, log_id, fallback, value):
    conn.execute('INSERT OR REPLACE INTO execution_error_summaries VALUES(?,?,?,?,?,?)',
                 (exec_id, detail_id, log_id, fallback, EXTRACTOR_VERSION, value))


def attach_many(conn, rows, cache=None):
    """Read persisted summaries for a bounded page in batches; repair legacy misses."""
    by_id = {row['exec_id']: row for row in rows}
    ids = list(by_id)
    for offset in range(0, len(ids), 400):
        batch = ids[offset:offset + 400]
        marks = ','.join('?' for _ in batch)
        evidence = read_db.fetch_all(conn, 'plog_summary.page',
            'SELECT e.exec_id,e.detail_content_id,e.log_content_id,e.log_summary,s.exec_id,s.summary '
            'FROM executions e LEFT JOIN execution_error_summaries s ON s.exec_id=e.exec_id '
            'AND s.detail_content_id IS e.detail_content_id AND s.log_content_id IS e.log_content_id '
            'AND s.fallback IS e.log_summary AND s.extractor_version=? '
            f'WHERE e.exec_id IN ({marks})', (EXTRACTOR_VERSION, *batch))
        for item in evidence:
            row = by_id[item[0]]
            if item[4] is not None:
                row['log_summary'] = item[5]
            else:
                attach(conn, row, cache, evidence=tuple(item[1:4]))
