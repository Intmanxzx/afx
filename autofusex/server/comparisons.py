"""Derived current AF comparison evidence; raw execution facts remain immutable.

All callers use the same predicates. Fail always means NOT pass, including
unsupported, missing measurements and unknown outcomes on existing executions.
Unknown is reserved for a missing backend execution on the current graph/chip.
"""
from autofusex.server import db as read_db
from autofusex.server.store import now_ms

SUFFIXES = ('LegacyPassMlirFail', 'LegacyFailMlirPass', 'BothFail', 'BothPass')
TAGS = frozenset(['Unknown', *(prefix + suffix for prefix in 'FAP' for suffix in SUFFIXES)])


def function_pass(row):
    return row is not None and row['function_status'] == 'pass'


def accuracy_pass(row):
    return function_pass(row) and row['accuracy_status'] == 'pass'


def performance_pass(row, anchor, slowdown):
    return bool(accuracy_pass(row) and accuracy_pass(anchor)
                and row['kernel_ns'] is not None and row['kernel_ns'] > 0
                and anchor['kernel_ns'] is not None and anchor['kernel_ns'] > 0
                and row['kernel_ns'] / anchor['kernel_ns'] < slowdown)


def tag(prefix, legacy_pass, mlir_pass):
    suffix = ('BothPass' if mlir_pass else 'LegacyPassMlirFail') if legacy_pass else (
        'LegacyFailMlirPass' if mlir_pass else 'BothFail')
    return prefix + suffix


def classify(legacy, mlir, anchor, slowdown):
    if legacy is None or mlir is None:
        return ('Unknown',) * 3
    return (tag('F', function_pass(legacy), function_pass(mlir)),
            tag('A', accuracy_pass(legacy), accuracy_pass(mlir)),
            tag('P', performance_pass(legacy, anchor, slowdown),
                performance_pass(mlir, anchor, slowdown)))


def current_heads(conn, case_id, arch):
    return {r['backend']: r for r in read_db.fetch_all(conn, 'comparisons.current_heads.1', 'SELECT e.* FROM execution_heads h JOIN executions e ON e.exec_id=h.exec_id '
        'JOIN cases c ON c.case_id=h.case_id WHERE h.case_id=? AND h.npu_arch=? '
        'AND e.case_revision=c.case_revision', (case_id, arch))}


def refresh(conn, case_id, arch, cfg, *, heads=None):
    """Refresh evidence and return whether classification changed, in caller transaction."""
    heads = current_heads(conn, case_id, arch) if heads is None else heads
    revision = read_db.fetch_one(conn, 'comparisons.refresh.2', 'SELECT case_revision FROM cases WHERE case_id=?', (case_id,))[0]
    legacy, mlir, anchor = (heads.get(name) for name in ('af-legacy', 'af-mlir', cfg['anchor']))
    tags = classify(legacy, mlir, anchor, cfg['slowdown'])
    evidence = tuple(row['exec_id'] if row is not None else None for row in (legacy, mlir, anchor))
    old = read_db.fetch_one(conn, 'comparisons.refresh.1', 'SELECT * FROM case_comparisons WHERE case_id=? AND npu_arch=?', (case_id, arch))
    old_tags = tuple(old[k] for k in ('function_tag', 'accuracy_tag', 'performance_tag')) if old else None
    old_evidence = tuple(old[k] for k in ('legacy_exec_id', 'mlir_exec_id', 'anchor_exec_id')) if old else None
    if old is None or old_tags != tags or old_evidence != evidence or old['case_revision'] != revision:
        conn.execute('INSERT INTO case_comparisons VALUES(?,?,?,?,?,?,?,?,?,?) '
                     'ON CONFLICT(case_id,npu_arch) DO UPDATE SET case_revision=excluded.case_revision,'
                     'legacy_exec_id=excluded.legacy_exec_id,mlir_exec_id=excluded.mlir_exec_id,'
                     'anchor_exec_id=excluded.anchor_exec_id,function_tag=excluded.function_tag,'
                     'accuracy_tag=excluded.accuracy_tag,performance_tag=excluded.performance_tag,'
                     'updated_at=excluded.updated_at', (case_id, revision, arch, *evidence, *tags, now_ms()))
    return old_tags != tags
