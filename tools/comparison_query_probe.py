"""Measure public read queries on a migrated private snapshot."""
import argparse
import json
import time

from autofusex.server import issues, queries
from autofusex.server.store import Store


def probe(path):
    store = Store.open_readonly(path)
    results = []
    for tag in ('Unknown', 'ALegacyPassMlirFail', 'FBothFail', 'PBothPass'):
        start = time.monotonic()
        try:
            page = queries.case_page(store, q='tag:' + tag, page=1, limit=5)
            results.append(dict(query=tag, total=page['total'], seconds=time.monotonic()-start))
        except Exception as exc:
            results.append(dict(query=tag, error=str(exc), seconds=time.monotonic()-start))
    for scope in ('general', 'mlir'):
        start = time.monotonic()
        page = issues.list_issues(store, comparison_scope=scope, scope='current', page=1, limit=5)
        results.append(dict(query=scope, total=page['total'], seconds=time.monotonic()-start))
    for tag in ('Unknown', 'ALegacyPassMlirFail'):
        start = time.monotonic()
        try:
            page = queries.case_page(store, q='tag:' + tag, chips='a2a3',
                                     selected_backends='af-mlir', page=1, limit=5)
            results.append(dict(query=tag + '/a2a3/mlir', total=page['total'], seconds=time.monotonic()-start))
        except Exception as exc:
            results.append(dict(query=tag + '/a2a3/mlir', error=str(exc), seconds=time.monotonic()-start))
    print(json.dumps(results), flush=True)
    assert not any('error' in result for result in results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir')
    probe(parser.parse_args().data_dir)
