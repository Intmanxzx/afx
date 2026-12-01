"""Business reads must use db; maintenance exceptions are explicit and scoped."""
import ast
from pathlib import Path

# These functions own offline migrations, backup consistency, or stats rebuilds.
EXCEPTIONS = {
    'db.py': {'_fetch', 'scan'},
    'schema.py': {'apply'},
    'store.py': {'_seed_settings'},
    'backup.py': {'_snapshot', 'create'},
    'aggregates.py': {'rebuild'},
    'issue_rebuild.py': {'rebuild'},
    'issue_accuracy_signatures.py': {'migrate'},
    'issue_signatures.py': {'migrate'},
    'issue_memberships.py': {'backfill'},
    'issue_comparison_refresh.py': {'refresh'},
}
WRITE_PREFIXES = {'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER',
                  'BEGIN', 'COMMIT', 'ROLLBACK', 'SAVEPOINT', 'RELEASE', 'PRAGMA', 'ATTACH'}


def prefix(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.strip().split()[0].upper() if node.value.strip() else ''
    if isinstance(node, ast.JoinedStr) and node.values:
        return prefix(node.values[0])
    if isinstance(node, ast.BinOp):
        return prefix(node.left)
    return ''


def test_business_queries_use_shared_entry():
    root = Path(__file__).resolve().parents[2] / 'autofusex/server'
    failures = []
    for path in root.rglob('*.py'):
        tree = ast.parse(path.read_text())
        parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr not in {'execute', 'executemany', 'executescript'} or not node.args:
                continue
            if prefix(node.args[0]) in WRITE_PREFIXES:
                continue
            ancestor = node
            functions = set()
            while ancestor in parents:
                ancestor = parents[ancestor]
                if isinstance(ancestor, ast.FunctionDef):
                    functions.add(ancestor.name)
            if functions & EXCEPTIONS.get(path.name, set()):
                continue
            failures.append(f'{path.name}:{node.lineno}')
    assert not failures, 'Direct or unclassified SQL: ' + ', '.join(failures)
