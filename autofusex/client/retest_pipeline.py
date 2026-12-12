"""Bounded retest admission and receipts alongside a reusable execution pool.

Only the coordinator touches the API/journal/upload connection. The executor
owns one queue at a time, so separate retest batches cannot multiply workers.
"""
import json
import logging
from pathlib import Path
import shutil
import signal
import threading
import time
import uuid

from autofusex.client.store import Store
from autofusex.client.paths import retest_directory
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger

MAX_OUTSTANDING = 60
REFILL_BELOW = 40
MIN_FREE_BYTES = 2 * 1024**3
RETRY_MAX = 30.0
TERMINAL = {'completed', 'cancelled', 'interrupted'}


class Executor:
    def __init__(self, runtime=None, home=None):
        self.runtime = runtime
        self.home = home
        self.condition = threading.Condition()
        self.queues = {}
        self.stopping = False
        self.error = None
        self.thread = threading.Thread(target=self._run, name='retest-executor')
        self.thread.start()

    def submit_all(self, receipts):
        with self.condition:
            for saved in receipts:
                if saved.get('standalone') and not saved.get('delivered'):
                    self.queues[saved['queue']] = saved
            self.condition.notify_all()
        self.check()

    def check(self):
        if self.error is not None:
            raise RuntimeError('retest executor failed') from self.error

    def _keep_alive(self, queue):
        with self.condition:
            return not self.stopping and not any(q != queue for q in self.queues)

    def _run(self):
        from autofusex.workloads.fuzz.scheduling.staged import drain
        from autofusex.contracts.configuration import quantity
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.queues or self.stopping)
                    if not self.queues:
                        return
                    queue = next(iter(self.queues))
                    saved = self.queues[queue]
                ledger = TaskLedger(queue)
                with ledger._connection() as db:
                    pending = db.execute("SELECT 1 FROM tasks WHERE state IN ('pending','running','stop_requested') LIMIT 1").fetchone()
                if pending:
                    drain(ledger, saved['database'], timeout=quantity(saved.get('timeout', '120s')),
                          keep_alive=lambda: self._keep_alive(queue), admission_lock=self.condition,
                          runtime=self.runtime, home=self.home)
                with self.condition:
                    # Admission can race the empty-queue exit. Recheck under the
                    # same mutex as submit_all before discarding this queue.
                    with ledger._connection() as db:
                        pending = db.execute("SELECT 1 FROM tasks WHERE state IN ('pending','running','stop_requested') LIMIT 1").fetchone()
                    if not pending:
                        self.queues.pop(queue, None)
        except BaseException as exc:
            self.error = exc

    def cancel(self):
        with self.condition:
            self.stopping = True
            for saved in self.queues.values():
                ledger = TaskLedger(saved['queue'])
                with ledger._connection() as db:
                    ids = [r[0] for r in db.execute("SELECT id FROM tasks WHERE state IN ('pending','running')")]
                for identity in ids:
                    ledger.stop(identity)
            self.condition.notify_all()

    def close(self):
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        self.thread.join()
        self.check()


def enabled(home):
    from autofusex.client.workload_control import retest_enabled
    from autofusex.client.upgrade_drain import BUSY
    store = Store(home)
    return retest_enabled(store) and store.get('client_switch', {}).get('state') not in BUSY | {'stage_failed'}


def unfinished(home, tasks):
    from autofusex.client.retest_queue import expired as expired_task
    count = 0
    for task in tasks:
        if expired_task(task):
            continue
        path = retest_directory(home) / ('task-' + str(task['task_id']) + '.json')
        if not path.exists():
            count += 1
            continue
        saved = json.loads(path.read_text())
        if saved.get('delivered'):
            continue
        ledger = TaskLedger(saved['queue'])
        if any(ledger.get(identity)['state'] not in TERMINAL for identity in saved['task_ids']):
            count += 1
    return count


def transient(exc):
    import urllib.error
    import http.client
    from autofusex.client.platform_transport import APIError
    if isinstance(exc, APIError):
        return exc.status in {408, 425, 429} or 500 <= exc.status < 600
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in {408, 425, 429} or 500 <= exc.code < 600
    return isinstance(exc, (urllib.error.URLError, ConnectionError, TimeoutError,
                            http.client.RemoteDisconnected, http.client.IncompleteRead))


class SingleAttempt:
    """Bound transport retries while retaining the enclosing durable journal."""
    def __init__(self, api):
        self.api = api

    def call(self, method, route, body=None, **kwargs):
        return self.api.call(method, route, body, **dict(kwargs, attempts=1))


def run(client, home):
    from autofusex.client.cleanup import retest_access
    from autofusex.client.platform_transport import fresh_installed
    from autofusex.client.retest_queue import synchronize, admit_pending, expire_pending, expired
    home = Path(home)
    # Admission/upload holds the retention reader lock in synchronize().
    # The executor owns its queue inode; retaining a global reader for this
    # whole loop would prevent any cleanup during continuous retesting.
    runtime = None
    if getattr(client, 'startup_spec', None) is not None:
        import copy
        from autofusex.execution.task_policy import resolve_resources, budget_for
        spec = copy.deepcopy(client.startup_spec)
        spec['execution']['devices'] = list(client.devices)
        resolve_resources(home, spec)
        runtime = dict(budget=budget_for(spec), devices=list(client.devices), timeout=spec['execution']['timeout'])
    executor = Executor(runtime, home=home)
    from autofusex.client.retest_delivery import journal_api
    transport = client.api.api if journal_api(client.api) else None
    if transport is not None:
        client.api.api = SingleAttempt(transport)
    next_claim = next_delivery = 0.0
    claim_delay = delivery_delay = 1.0
    from autofusex.execution.signal_handling import (
        install_sigterm_keyboard_interrupt, restore_sigterm_handler)
    previous = install_sigterm_keyboard_interrupt()
    try:
        while True:
            with retest_access(home):
                executor.check()
                from autofusex.client.replay import admit_local
                try:
                    local_pending = admit_local(home, executor)
                except Exception as exc:
                    if not transient(exc):
                        raise
                    local_pending = True
                    logging.warning('local replay delivery deferred: %s', type(exc).__name__)
                tasks = expire_pending(client, home, client.api.pending())
                accepting = enabled(home)
                if accepting:
                    admit_pending(client, home, executor, tasks)
                try:
                    if accepting and shutil.disk_usage(home).free >= MIN_FREE_BYTES and time.monotonic() >= next_claim and len(tasks) < MAX_OUTSTANDING and unfinished(home, tasks) < REFILL_BELOW:
                        env = client.identity()
                        installed = fresh_installed()
                        Store(home).put('retest_activity', dict(
                            phase='claiming' if installed else 'unavailable', at=time.time(),
                            supported=list(installed),
                            unavailable=[b for b in ('eager-npu', 'triton-npu', 'af-mlir', 'af-legacy') if b not in installed]))
                        if not installed:
                            from autofusex.client.retest_queue import reject_changed_task
                            for task in tasks:
                                reject_changed_task(client, task, installed)
                            return
                        result = client.api.claim_more(dict(request_key='claim-' + str(uuid.uuid4()),
                            machine_id=env.get('installation_id') or __import__('socket').gethostname(),
                            npu_arch=env.get('device_model') or 'unknown', installed=installed,
                            case_sources=['nnsmith', 'baize_torch'], coverage_environment=env,
                            limit=min(20, MAX_OUTSTANDING - len(tasks)), group_case=True))
                        claim_delay = 1.0
                        next_claim = time.monotonic() + (5 if not result['tasks'] else 0)
                        tasks = client.api.pending()
                        admit_pending(client, home, executor, tasks)
                        activity = Store(home).get('retest_activity')
                        activity.update(phase='executing' if tasks else 'no_matching_tasks', at=time.time())
                        Store(home).put('retest_activity', activity)
                except Exception as exc:
                    if not transient(exc):
                        raise
                    next_claim = time.monotonic() + claim_delay
                    claim_delay = min(RETRY_MAX, claim_delay * 2)
                    logging.warning('retest claim deferred: %s', exc)
                if not tasks or not any(t.get('case_source', 'nnsmith') in {'nnsmith', 'baize_torch'} for t in tasks):
                    if not local_pending and time.monotonic() >= next_claim:
                        return
                if not accepting:
                    executor.cancel()
                    executor.close()
                if time.monotonic() >= next_delivery:
                    try:
                        finished = synchronize(client, home, executor=executor, tasks=tasks)
                    except Exception as exc:
                        if not transient(exc):
                            raise
                        next_delivery = time.monotonic() + delivery_delay
                        delivery_delay = min(RETRY_MAX, delivery_delay * 2)
                        logging.warning('retest delivery deferred: %s', exc)
                    else:
                        delivery_delay = 1.0
                        if finished:
                            logging.info('retest receipts completed: %s; outstanding: %s', finished, len(client.api.pending()))
                if not accepting:
                    return
            # Short wake-up while execution proceeds; no per-batch restart.
            time.sleep(.2)
    except (KeyboardInterrupt, SystemExit):
        executor.cancel()
        raise
    finally:
        try:
            executor.close()
        finally:
            if transport is not None:
                client.api.api = transport
            restore_sigterm_handler(previous)
