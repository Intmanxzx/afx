"""Issue scope and paired identity allocation, shared by ingest and refresh."""
from autofusex.server import db as read_db
from autofusex.server.comparisons import accuracy_pass


def scope_for(conn, execution):
    if execution['backend'] != 'af-mlir':
        return 'general'
    legacy = read_db.fetch_one(conn, 'issue_pairs.scope_for.1', "SELECT e.* FROM execution_heads h JOIN executions e ON e.exec_id=h.exec_id "
        "WHERE h.case_id=? AND h.npu_arch=? AND h.backend='af-legacy' AND e.case_revision=?", (execution['case_id'], execution['npu_arch'], execution['case_revision']))
    return 'mlir' if accuracy_pass(legacy) else 'general'


def scoped_signature(signature, scope):
    from autofusex.server.issues import _digest
    return _digest('mlir-scope', signature.hex()) if scope == 'mlir' else signature


def pair_number(conn, dimension, signature, scope, fallback):
    """Use the opposite side's original pair when creating the first scoped issue."""
    other = 'general' if scope == 'mlir' else 'mlir'
    row = read_db.fetch_one(conn, 'issue_pairs.pair_number.1', 'SELECT pair_no FROM issues WHERE dimension=? AND comparison_scope=? '
        'AND signature=? AND cluster_generation=2 ORDER BY issue_no LIMIT 1', (dimension, other, scoped_signature(signature, other)))
    return row[0] if row is not None else fallback
