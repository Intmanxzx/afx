"""Refresh comparison tags and paired issues offline; preview by default."""
import argparse
import json

from autofusex.server.issue_comparison_refresh import refresh
from autofusex.server.store import Store


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir')
    parser.add_argument('--offline', action='store_true', required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    print(json.dumps(refresh(Store(args.data_dir), apply=args.apply,
        progress=lambda n, total: print(json.dumps(dict(scanned=n, total=total)), flush=True)),
        ensure_ascii=False))
