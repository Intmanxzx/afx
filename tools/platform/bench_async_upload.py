"""Bounded synthetic upload/read benchmark in a NEW disposable directory only.

Uses the real Ingestor and cached public read models; does not execute NPU work
or measure HTTP/browser time. Never points at production or an existing store.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import statistics
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.platform.bench_platform import make_items
from autofusex.server import auth, issues, queries
from autofusex.server.ingest import Ingestor
from autofusex.server.read_queries import response
from autofusex.server.store import Store


def summary(values):
    ordered = sorted(values)
    return {'n':len(values), 'p50_ms':round(statistics.median(ordered), 3),
            'p95_ms':round(ordered[min(len(ordered)-1, int(len(ordered)*.95))], 3)} if values else {'n':0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--batches', type=int, default=20)
    parser.add_argument('--batch-cases', type=int, default=20)
    parser.add_argument('--without-classification-index', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.batches <= 100 or not 1 <= args.batch_cases <= 100:
        parser.error('batches and batch-cases must be 1..100')
    # Atomic ownership prevents accidentally running against real data.
    args.data_dir.mkdir(parents=False, exist_ok=False)
    store = Store(args.data_dir)
    if args.without_classification_index:
        with store.write() as conn:
            conn.execute('DROP INDEX executions_issue_classification')
    auth.add_user(store, 'async-bench', 'developer')
    principal = auth.authenticate(store, 'Bearer ' + auth.issue_token(store, 'async-bench'))
    ingestor, rng = Ingestor(store), random.Random(7)
    uploaded = []
    def upload(batch):
        body = {'request_key':'batch-'+str(batch), 'client':{'machine_id':'async-bench'},
                'run':{'run_uuid':'batch-'+str(batch), 'kind':'fuzz'},
                'items':make_items(rng, batch*args.batch_cases, args.batch_cases)}
        started = time.perf_counter()
        result = ingestor.upload(principal, body, json.dumps(body).encode())
        uploaded.append((time.perf_counter()-started)*1000)
        if result['accepted'] != len(body['items']):
            raise RuntimeError('synthetic upload rejected')
    upload(0)
    scenarios = {
        'cases_rows': ('cases', {'view':'rows','page':1,'limit':20}, queries.case_page),
        'cases_count': ('cases', {'view':'count','page':1,'limit':20}, queries.case_page),
        'issues_rows': ('issues', {'view':'rows','page':1,'limit':20,'associations':False}, issues.list_issues),
        'issues_count': ('issues', {'view':'count','page':1,'limit':20}, issues.list_issues),
    }
    def read(scenario):
        kind, parameters, fn = scenario
        started = time.perf_counter()
        data = response(store, kind, parameters, lambda:fn(store, **parameters))
        return (time.perf_counter()-started)*1000, len(data)
    initial = {}
    for name, scenario in scenarios.items():
        first, size = read(scenario)
        warm = [read(scenario)[0] for _ in range(5)]
        initial[name] = {'first_ms':round(first,3), 'bytes':size, 'warm':summary(warm)}
    gate, done = threading.Event(), threading.Event()
    samples = {name:[] for name in scenarios}
    def writer():
        gate.wait()
        try:
            for batch in range(1,args.batches+1): upload(batch)
        finally: done.set()
    def reader():
        gate.wait()
        while not done.is_set():
            for name, scenario in scenarios.items(): samples[name].append(read(scenario)[0])
            # Bound pressure to interactive polling, not a saturation attack.
            done.wait(.05)
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        writing, reading = pool.submit(writer), pool.submit(reader)
        gate.set(); writing.result(); reading.result()
    report={'classification_index':not args.without_classification_index,
            'synthetic':True, 'cases':(args.batches+1)*args.batch_cases,
            'mixed_seconds':round(time.perf_counter()-started,3), 'uploads':summary(uploaded),
            'initial':initial,'during_upload':{name:summary(values) for name,values in samples.items()},
            'disk_bytes':{p.name:p.stat().st_size for p in store.dir.glob('*.db*')}}
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()
