"""Named, bounded reads. Connections and write transactions belong to Store.

All fetches consume and close their cursor within the timeout. Parameter values
are never logged. Callers choose a stable operation name, not user input.
"""
from contextlib import contextmanager
import logging
import sqlite3
import threading
import time

TIMEOUT_SECONDS = 2.0
SLOW_SECONDS = 0.25
_LOG = logging.getLogger(__name__)
_local = threading.local()


class QueryTimeout(ValueError):
    status = 408
    code = 'query_timeout'

    def __init__(self, message='query too broad, add more conditions'):
        super().__init__(message)


@contextmanager
def time_limit(conn, seconds=TIMEOUT_SECONDS):
    """Nested reads inherit the earliest deadline; always restore our handler."""
    scopes = getattr(_local, 'deadlines', None)
    if scopes is None:
        scopes = _local.deadlines = {}
    stack = scopes.setdefault(conn, [])
    deadline = time.monotonic() + seconds
    stack.append(min(deadline, stack[-1]) if stack else deadline)
    conn.set_progress_handler(lambda: int(time.monotonic() >= stack[-1]), 20_000)
    try:
        yield
    except sqlite3.OperationalError as exc:
        # sqlite_errorcode was added in Python 3.11; support older runtimes.
        code = getattr(exc, 'sqlite_errorcode', None)
        if code == getattr(sqlite3, 'SQLITE_INTERRUPT', 9) or code is None and str(exc) == 'interrupted':
            raise QueryTimeout() from None
        raise
    finally:
        stack.pop()
        if stack:
            conn.set_progress_handler(lambda: int(time.monotonic() >= stack[-1]), 20_000)
        else:
            conn.set_progress_handler(None, 0)
            del scopes[conn]


@contextmanager
def snapshot(conn):
    """Reuse the caller's transaction, or own a read snapshot until exit."""
    owner = not conn.in_transaction
    if owner:
        conn.execute('BEGIN')
    try:
        yield conn
    finally:
        if owner:
            conn.execute('ROLLBACK')


def _fetch(conn, name, sql, parameters, *, one, timeout):
    started = time.monotonic()
    rows, outcome, cursor = 0, 'error', None
    try:
        with time_limit(conn, timeout):
            cursor = conn.execute(sql, parameters)
            result = cursor.fetchone() if one else cursor.fetchall()
            rows = int(result is not None) if one else len(result)
            outcome = 'ok'
            return result
    except QueryTimeout:
        outcome = 'timeout'
        raise
    finally:
        if cursor is not None:
            cursor.close()
        elapsed = time.monotonic() - started
        level = logging.WARNING if outcome != 'ok' or elapsed >= SLOW_SECONDS else logging.DEBUG
        _LOG.log(level, 'db query=%s elapsed_ms=%.1f rows=%d outcome=%s sql=%s',
                 name, elapsed * 1000, rows, outcome, sql)


def fetch_all(conn, name, sql, parameters=(), *, timeout=TIMEOUT_SECONDS):
    return _fetch(conn, name, sql, parameters, one=False, timeout=timeout)


def fetch_one(conn, name, sql, parameters=(), *, timeout=TIMEOUT_SECONDS):
    return _fetch(conn, name, sql, parameters, one=True, timeout=timeout)


def scalar(conn, name, sql, parameters=(), *, timeout=TIMEOUT_SECONDS):
    row = fetch_one(conn, name, sql, parameters, timeout=timeout)
    return row[0] if row is not None else None
