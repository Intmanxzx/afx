import os
import tempfile
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
import pytest

from autofusex.execution.scheduling.budgets import Budget
from autofusex.workloads.fuzz.scheduling.stages import Requirements, Kind
from autofusex.workloads.fuzz.scheduling import shared_pool


def stage(identity, priority=0):
    return SimpleNamespace(identity=identity, priority=priority, kind=Kind.GENERATE,
                           requirements=Requirements(cpu_tokens=1, memory_bytes=1, cache_bytes=1))


def test_two_queues_share_budget_and_priority_and_close_independently():
    with tempfile.TemporaryDirectory(prefix='afx-shared-', dir='/tmp') as directory:
        root = Path(directory) / 'scheduler';root.mkdir()
        (root/'auth').write_bytes(os.urandom(32))
        process = multiprocessing.get_context('fork').Process(target=shared_pool.serve, args=(root,))
        process.start()
        first = second = None
        try:
            with (root/'queue1').open('w') as one, (root/'queue2').open('w') as two:
                first = shared_pool.connect(directory, Budget(cpu_workers=1), [], one.fileno())
                second = shared_pool.connect(directory, Budget(cpu_workers=8), [], two.fileno())
                assert second.budget.cpu_workers == 1
                assert first.reserve(stage('active'))
                assert first.reserve(stage('low', 0)) is None
                assert second.reserve(stage('high', 100)) is None
                first.release('active')
                assert first.reserve(stage('low', 0)) is None
                assert second.reserve(stage('high', 100))
                second.release('high')
                second.close();second = None
                assert first.reserve(stage('low', 0))
                first.release('low')
                assert first.reserve(stage('held'))
                assert second is None
                assert first.reserve(stage('abandoned')) is None
                first.release('held')
                first.poll(waiting=[])
                assert first.reserve(stage('replacement'))
                first.release('replacement')
        finally:
            if first: first.close()
            if second: second.close()
            process.terminate();process.join(10)


def test_shared_worker_response_and_disconnect_release_budget():
    import time
    with tempfile.TemporaryDirectory(prefix='afx-shared-', dir='/tmp') as directory:
        root = Path(directory) / 'scheduler';root.mkdir()
        (root/'auth').write_bytes(os.urandom(32))
        process = multiprocessing.get_context('fork').Process(target=shared_pool.serve, args=(root,))
        process.start()
        proxy = None
        try:
            with (root/'queue').open('w') as queue:
                proxy = shared_pool.connect(directory, Budget(), [], queue.fileno())
                task = stage('invalid-job')
                assert proxy.reserve(task)
                future = proxy.submit(task, dict(kind='unknown', directory=directory, config={}), 10)
                deadline = time.monotonic() + 15
                while not future.done() and time.monotonic() < deadline:
                    proxy.poll();time.sleep(.02)
                assert future.done()
                assert not future.result()['ok']
                proxy.release(task.identity)
                proxy.close();proxy = None
        finally:
            if proxy: proxy.close()
            process.terminate();process.join(10)
