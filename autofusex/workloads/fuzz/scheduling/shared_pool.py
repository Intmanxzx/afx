"""One authenticated local stage dispatcher and resource pool per installation.

Queue coordinators retain their durable ledgers and result destinations. Only
this process owns worker allocation. A disconnected coordinator's stages are
reaped before its queue ownership descriptor is released.
"""
from concurrent.futures import Future
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client, Listener
from multiprocessing.reduction import send_handle, recv_handle
from types import SimpleNamespace

from autofusex.execution.scheduling.budgets import Budget
from autofusex.workloads.fuzz.scheduling.pool import Pool, discover
from autofusex.workloads.fuzz.scheduling.stages import Requirements, Kind


def connect(home, budget, devices, queue_fd):
    root = Path(home) / 'scheduler'
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / 'start.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        key = root / 'auth'
        if not key.exists():
            fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'wb') as out:
                out.write(secrets.token_bytes(32))
        for attempt in range(100):
            try:
                conn = Client(str(root / 'socket'), family='AF_UNIX', authkey=key.read_bytes())
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if attempt == 0:
                    with (root / 'service.log').open('ab') as log:
                        subprocess.Popen([sys.executable, '-m', __name__, str(root)],
                                         stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                         start_new_session=True)
                time.sleep(.1)
        else:
            raise RuntimeError('shared scheduler did not start')
        conn.send(dict(budget=asdict(budget), devices=list(devices)))
        if not conn.poll(60):
            conn.close()
            raise TimeoutError('shared scheduler initialization timed out')
        hello = conn.recv()
        if 'error' in hello:
            conn.close()
            raise RuntimeError(hello['error'])
        send_handle(conn, queue_fd, hello['pid'])
        return Proxy(conn, hello)


class Proxy:
    shared = True

    def __init__(self, conn, hello):
        self.conn = conn
        self.budget = Budget(**hello['budget'])
        self.devices = [SimpleNamespace(**d) for d in hello['devices']]
        for key in ('cpu_capacity', 'memory_capacity', 'cache_capacity'):
            setattr(self, key, hello[key])
        self.leases = {}
        self.futures = {}
        self.workers = []  # Resource sampling belongs to the shared service.
        self.stats = hello['stats']

    def call(self, action, **body):
        self.conn.send(dict(action=action, **body))
        if not self.conn.poll(60):
            raise TimeoutError('shared scheduler response timed out')
        result = self.conn.recv()
        if 'error' in result:
            self.conn.close()
            raise RuntimeError(result['error'])
        self.stats = result.get('stats', self.stats)
        return result

    def poll(self, waiting=None):
        result = self.call('poll', waiting=waiting)
        # Refresh only our own live reservations, not another queue's state.
        if 'leases' in result:
            self.leases = result['leases']
        for identity, response in result.get('completed', {}).items():
            future = self.futures.get(identity)
            if future is not None and not future.done():
                future.set_result(response)

    def reserve(self, stage):
        result = self.call('reserve', identity=stage.identity,
                           requirements=asdict(stage.requirements), kind=stage.kind.value,
                           priority=getattr(stage, 'priority', 0), task_class=getattr(stage, 'task_class', None))
        lease = result.get('lease')
        if lease:
            self.leases[stage.identity] = lease
        return lease

    def submit(self, stage, job, timeout):
        self.call('submit', identity=stage.identity, job=job, timeout=timeout)
        future = Future()
        self.futures[stage.identity] = future
        return future

    def release(self, identity):
        result = self.call('release', identity=identity)
        self.leases.pop(identity, None)
        self.futures.pop(identity, None)
        return result['lease']

    def cancel(self, identity):
        self.call('cancel', identity=identity)

    def close(self):
        if self.conn.closed:
            return
        try:
            self.call('close')
        finally:
            self.conn.close()


def serve(root):
    import faulthandler
    faulthandler.enable()
    root = Path(root)
    lock = (root / 'owner.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    socket = root / 'socket'
    socket.unlink(missing_ok=True)
    listener = Listener(str(socket), family='AF_UNIX', authkey=(root / 'auth').read_bytes())
    os.chmod(socket, 0o600)
    mutex = threading.RLock()
    state = dict(pool=None, clients=0, idle_since=time.monotonic())
    pending = {}

    def handler(conn):
        owned, futures, fd = set(), {}, None
        registered = False
        try:
            hello = conn.recv()
            with mutex:
                pool = state['pool']
                if pool is None:
                    pool = Pool(Budget(**hello['budget']), root, lock.fileno(),
                                discover(hello['devices']), debug_home=root.parent)
                    state['pool'] = pool
                if not set(hello['devices']) <= {d.logical for d in pool.devices}:
                    conn.send(dict(error='requested devices differ from shared scheduler inventory'))
                    return
                state['clients'] += 1
                registered = True
                conn.send(dict(pid=os.getpid(), budget=asdict(pool.budget), devices=[asdict(d) for d in pool.devices],
                               cpu_capacity=pool.cpu_capacity, memory_capacity=pool.memory_capacity,
                               cache_capacity=pool.cache_capacity, stats=pool.stats_snapshot()))
            fd = recv_handle(conn)
            while True:
                request = conn.recv()
                action, identity = request['action'], request.get('identity')
                with mutex:
                    result = {}
                    if action == 'reserve':
                        stage = SimpleNamespace(identity=identity, kind=Kind(request['kind']),
                            requirements=Requirements(**request['requirements']), priority=request['priority'], task_class=request.get('task_class'))
                        pending[identity] = stage
                        pool.pending_stages = pending
                        owned.add(identity)
                        # A ready higher-priority stage blocks only when it can
                        # use resources now. The dispatcher checks all waiters.
                        from autofusex.contracts.priorities import configured
                        priorities = configured(root.parent)
                        for waiting in pending.values():
                            if waiting.task_class in priorities:
                                waiting.priority = priorities[waiting.task_class]
                        for lease in pool.leases.values():
                            if lease.get('task_class') in priorities:
                                lease['priority'] = priorities[lease['task_class']]
                        for waiting in sorted(pending.values(), key=lambda s: -s.priority):
                            if waiting.identity in pool.leases:
                                continue
                            low_limit = max(1, pool.budget.cpu_workers - 1)
                            low_active = sum(1 for lease in pool.leases.values()
                                             if lease.get('task_class') == 'fuzz' and not lease.get('cpu_released'))
                            if waiting.task_class == 'fuzz' and low_active >= low_limit:
                                continue
                            lease = pool.reserve(waiting)
                            if lease:
                                lease['priority'] = waiting.priority
                                lease['task_class'] = waiting.task_class
                        result['lease'] = pool.leases.get(identity)
                    elif action == 'submit':
                        if identity not in owned or identity not in pool.leases:
                            raise ValueError('stage has no owned reservation')
                        stage = pending.pop(identity)
                        request['job']['queue_fd'] = fd
                        futures[identity] = pool.submit(stage, request['job'], request['timeout'])
                    elif action == 'poll':
                        if request.get('waiting') is not None:
                            waiting = set(request['waiting'])
                            for stale in list(owned):
                                if stale not in futures and stale not in waiting:
                                    pending.pop(stale, None)
                                    if stale in pool.leases:
                                        pool.release(stale)
                                    owned.discard(stale)
                        with pool.resources:
                            # Serialize under the transition lock: shallow live
                            # references could change while conn.send encodes.
                            import copy
                            result['leases'] = {i: copy.deepcopy(pool.leases[i])
                                                for i in owned if i in pool.leases}
                        result['completed'] = {}
                        for identity, future in futures.items():
                            if future.done():
                                try: response = future.result()
                                except BaseException as exc: response = dict(ok=False, error=str(exc))
                                result['completed'][identity] = response
                    elif action == 'release':
                        if identity not in owned:
                            raise ValueError('stage belongs to another queue')
                        result['lease'] = pool.release(identity)
                        futures.pop(identity, None)
                        owned.discard(identity)
                        pending.pop(identity, None)
                    elif action == 'cancel':
                        if identity in owned:
                            pending.pop(identity, None)
                            pool.cancel(identity)
                            if identity not in futures and identity in pool.leases:
                                pool.release(identity)
                                owned.discard(identity)
                    elif action == 'close':
                        break
                    else:
                        raise ValueError('unknown shared scheduler operation')
                    from autofusex.execution.scheduling.budgets import group_rss, scratch_size
                    if time.monotonic() - state.get('sampled_at', 0) >= 2:
                        state['sampled_at'] = time.monotonic()
                        rss = sum(group_rss(w['child'].pid) for w in list(pool.workers)) if sys.platform == 'linux' else 0
                        if rss > pool.memory_capacity or scratch_size(root) > pool.cache_capacity:
                            for active in list(pool.leases):
                                pool.cancel(active)
                    result['stats'] = pool.stats_snapshot()
                    conn.send(result)
        except (EOFError, ConnectionError):
            pass
        except BaseException as exc:
            try: conn.send(dict(error=str(exc)))
            except (EOFError, OSError): pass
        finally:
            if registered:
                with mutex:
                    for identity in owned:
                        pending.pop(identity, None)
                        pool.cancel(identity)
                for future in futures.values():
                    try: future.result()
                    except BaseException: pass
                with mutex:
                    for identity in owned:
                        if identity in pool.leases:
                            pool.release(identity)
                    with pool.lock:
                        for worker in list(pool.workers):
                            if len(worker['key']) > 4 and worker['key'][4] == fd:
                                pool._retire(worker)
                                pool.workers.remove(worker)
                    state['clients'] -= 1
                    if state['clients'] == 0:
                        pool.close()
                        state['pool'] = None
                        state['idle_since'] = time.monotonic()
                if fd is not None:
                    os.close(fd)
            try: conn.send({})
            except (EOFError, OSError): pass
            conn.close()

    import socket as socket_module
    listener._listener._socket.settimeout(1)
    while True:
        try:
            conn = listener.accept()
        except socket_module.timeout:
            with mutex:
                if not state['clients'] and time.monotonic() - state['idle_since'] > 60:
                    listener.close()
                    return
            continue
        threading.Thread(target=handler, args=(conn,), daemon=True).start()


if __name__ == '__main__':
    serve(sys.argv[1])
