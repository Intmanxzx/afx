"""Issue scope and paired identity allocation, shared by ingest and refresh."""
from autofusex.server.comparisons import accuracy_pass


def scope_for(conn, execution):
    if execution['backend'] != 'af-mlir':
        return 'general'
    legacy = conn.execute(
        "SELECT e.* FROM execution_heads h JOIN executions e ON e.exec_id=h.exec_id "
        "WHERE h.case_id=? AND h.npu_arch=? AND h.backend='af-legacy' AND e.case_revision=?",
        (execution['case_id'], execution['npu_arch'], execution['case_revision'])).fetchone()
    return 'mlir' if accuracy_pass(legacy) else 'general'


def scoped_signature(signature, scope):
    from autofusex.server.issues import _digest
    return _digest('mlir-scope', signature.hex()) if scope == 'mlir' else signature


def pair_number(conn, dimension, signature, scope, fallback):
    """Use the opposite side's original pair when creating the first scoped issue."""
    other = 'general' if scope == 'mlir' else 'mlir'
    row = conn.execute(
        'SELECT pair_no FROM issues WHERE dimension=? AND comparison_scope=? '
        'AND signature=? AND cluster_generation=2 ORDER BY issue_no LIMIT 1',
        (dimension, other, scoped_signature(signature, other))).fetchone()
    return row[0] if row is not None else fallback
