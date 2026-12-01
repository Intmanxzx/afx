"""Bounded retest admission and receipts alongside a reusable execution pool.

Only the coordinator touches the API/journal/upload connection. The executor
owns one queue at a time, so separate retest batches cannot multiply workers.
"""
import json
import logging
from pathlib import Path
import signal
import threading
import time
import uuid

from autofusex.client.store import Store
from autofusex.client.paths import retest_directory
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger

MAX_OUTSTANDING = 60
REFILL_BELOW = 40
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
    count = 0
    for task in tasks:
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


def run(client, home):
    from autofusex.client.cleanup import retest_access
    from autofusex.client.platform_transport import fresh_installed
    from autofusex.client.retest_queue import synchronize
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
    next_claim = 0.0
    previous = signal.getsignal(signal.SIGTERM)
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        while True:
            with retest_access(home):
                executor.check()
                tasks = client.api.pending()
                accepting = enabled(home)
                if accepting and time.monotonic() >= next_claim and len(tasks) <= MAX_OUTSTANDING - 20 and unfinished(home, tasks) < REFILL_BELOW:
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
                        case_sources=['nnsmith', 'baize_torch'], coverage_environment=env, limit=20, group_case=True))
                    next_claim = time.monotonic() + (5 if not result['tasks'] else 0)
                    tasks = client.api.pending()
                    activity = Store(home).get('retest_activity')
                    activity.update(phase='executing' if tasks else 'no_matching_tasks', at=time.time())
                    Store(home).put('retest_activity', activity)
                if not tasks or not any(t.get('case_source', 'nnsmith') in {'nnsmith', 'baize_torch'} for t in tasks):
                    return
                if not accepting:
                    executor.cancel()
                    executor.close()
                finished = synchronize(client, home, executor=executor, tasks=tasks)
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
        executor.close()
        signal.signal(signal.SIGTERM, previous)
