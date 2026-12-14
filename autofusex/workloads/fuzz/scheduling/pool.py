"""Atomic multi-resource admission and bounded, isolated persistent processes.

Reservations are conservative admission budgets; /proc and runtime samples are
additional guards, not cgroup hard isolation. Idle processes count toward RSS.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import uuid

from autofusex.workloads.fuzz.scheduling.stage_worker import send, receive


@dataclass
class Device:
    logical: str
    uuid: str
    capacity: int
    model: str = "unrecorded"


def discover(devices):
    if not devices:
        return []
    code = '''import json,torch,torch_npu,sys
out=[]
for name in json.loads(sys.argv[1]):
 p=torch.npu.get_device_properties(name)
 free,total=torch.npu.mem_get_info(name)
 out.append({'logical':name,'uuid':str(p.uuid),'capacity':int(free),'model':str(p.name)})
print(json.dumps(out))'''
    proc = subprocess.run([sys.executable, '-c', code, json.dumps(devices)], capture_output=True, text=True, timeout=45)
    if proc.returncode:
        raise ValueError('physical NPU resource discovery failed')
    for line in reversed(proc.stdout.splitlines()):
        try:
            rows = json.loads(line)
            result = [Device(**r) for r in rows]
            if len({d.uuid for d in result}) != len(result):
                raise ValueError('logical devices alias one physical NPU')
            return result
        except (json.JSONDecodeError, TypeError, KeyError):
            continue
    raise ValueError('NPU discovery returned no inventory')


class Pool:
    def __init__(self, budget, directory, inherited_fd, devices, *, debug_home=None):
        from autofusex.execution.resources import resource_inventory
        inventory = resource_inventory(directory)
        self.budget = budget
        self.directory = Path(directory)
        from autofusex.workloads.fuzz.scheduling.compiled_queue import CompiledArtifactQueue
        # The queue is created per drain window. It is intentionally local to
        # the client and stores metadata only; future compile/execute stages can
        # use it without changing the platform protocol.
        self.compiled_queue = CompiledArtifactQueue(self.directory / 'compiled-artifacts.sqlite',
                                                    max_items=max(4, budget.cpu_workers * 4))
        self.debug_home = Path(debug_home or os.environ.get('AFX_TASK_HOME', self.directory))
        self.fd = inherited_fd
        self.devices = devices
        self.cpu_capacity = budget.cpu_workers * budget.compile_threads
        self.memory_capacity = budget.memory_budget_bytes or max(512*1024**2, (inventory['effective_memory_bytes'] or 8*1024**3)//2)
        self.cache_capacity = budget.cache_budget_bytes or min(2*1024**3, inventory['disk_free_bytes']//4)
        # Worker lifecycle counters: why runtimes were thrown away (published with the run snapshot).
        self.stats = {'spawned': 0, 'reused': 0, 'recycled': {}}
        # Keep eviction details separate from the stable worker counters.  The
        # bounded snapshot is cheap to publish and does not grow with a run.
        self.eviction = {'total': 0, 'reasons': {}, 'last': None}
        self.workers = []
        self.leases = {}
        # A backend stage can spend a long interval compiling on the host after
        # it has yielded its NPU lease.  Keep a second set of I/O slots so a
        # suspended producer does not prevent another compiled case from being
        # dispatched to an NPU consumer.  Admission still limits active CPU
        # tokens, so this does not increase the configured compile parallelism.
        self.worker_capacity = max(1, budget.cpu_workers * 2)
        self.executor = ThreadPoolExecutor(max_workers=self.worker_capacity, thread_name_prefix='stage-io')
        import threading
        self.lock = threading.Lock()
        self.resources = threading.Condition(threading.RLock())
        self.device_waiters = []
        self.pending_stages = {}
        self.cancelled = set()
        self.closing = False

    def reserve(self, stage):
        with self.resources:
            return self._reserve(stage)

    def _reserve(self, stage):
        r = stage.requirements
        if r.cpu_tokens>self.cpu_capacity or r.memory_bytes>self.memory_capacity or r.cache_bytes>self.cache_capacity:
            raise ValueError('stage resource request exceeds total capacity')
        if r.devices and not any(d.logical in r.devices and d.capacity>=r.device_bytes for d in self.devices):
            raise ValueError('no compatible NPU has required memory capacity')
        active_leases = [x for x in self.leases.values() if not x.get('cpu_released', False)]
        if len(active_leases) >= self.budget.cpu_workers:
            return None
        if sum(x['cpu_tokens'] for x in active_leases)+r.cpu_tokens > self.cpu_capacity:
            return None
        # Suspended producers still retain tensors and scratch allocations;
        # only their CPU admission token is released.
        if sum(x['memory_bytes'] for x in self.leases.values())+r.memory_bytes > self.memory_capacity:
            return None
        if sum(x['cache_bytes'] for x in self.leases.values())+r.cache_bytes > self.cache_capacity:
            return None
        busy = {x['device_uuid'] for x in self.leases.values() if x.get('device_held', True)}
        # Ready-to-execute sessions take priority over new compilation. Suspended
        # sessions keep their tensors, so their device memory stays reserved.
        waiting = {self.leases[i]['device_uuid'] for i in self.device_waiters if i in self.leases
                   and self.leases[i].get('priority', 0) >= getattr(stage, 'priority', 0)}
        device = next((d for d in self.devices if d.logical in r.devices and d.uuid not in busy | waiting
                       and d.capacity >= r.device_bytes + sum(x['device_bytes'] for x in self.leases.values() if x['device_uuid'] == d.uuid)), None)
        if r.devices and device is None:
            return None
        lease = {'cpu_tokens': r.cpu_tokens, 'memory_bytes': r.memory_bytes, 'cache_bytes': r.cache_bytes,
                 'device_uuid': device.uuid if device else None, 'device': device.logical if device else 'cpu',
                 'device_bytes': r.device_bytes, 'acquired': time.monotonic_ns(),
                 'device_held': device is not None, 'device_intervals': []}
        if device:
            lease['device_since'] = lease['acquired']
        self.leases[stage.identity] = lease
        return lease

    def _retire(self, worker):
        from autofusex.workloads.fuzz.scheduling.supervisor import _terminate_group
        try:
            worker['socket'].close()
            _terminate_group(worker['child'])
            return worker['tail'].finish()
        finally:
            worker['scratch'].cleanup()
            if worker.get('debug_lease'): worker['debug_lease'].close()

    def _worker(self, key, debug_directory=None, queue_fd=None):
        if queue_fd is None and len(key) > 4 and key[4] is not None:
            queue_fd = key[4]
        for worker in self.workers:
            if not worker['busy'] and worker['key']==key and worker['child'].poll() is None:
                self.stats['reused'] += 1
                return worker
        # Keep the same capacity, but do not discard the oldest-created hot
        # runtime just because it appears first in the list. Prefer a dead
        # process, then a duplicate key, then the least recently used runtime.
        # Keys include every environment boundary that is fixed when the
        # worker starts. The queue descriptor is request-scoped and remains
        # excluded so coordinators can share compatible runtimes.
        if len(self.workers) >= self.worker_capacity:
            worker = self._eviction_candidate()
            if worker is not None:
                self._count_recycle('evicted')
                self._retire(worker)
                self.workers.remove(worker)
        scratch = tempfile.TemporaryDirectory(prefix='runtime-', dir=self.directory)
        a, b = socket.socketpair()
        from autofusex.client.cleanup import debug_worker
        dump = bool(len(key)>3 and key[3])
        # Older callers may still put a debug directory in key[5]. Dump output
        # directories are fixed in the worker environment, so they remain a
        # compatibility boundary while non-dump workers can be shared.
        debug_directory = debug_directory or (key[5] if len(key) > 5 else None)
        if dump and debug_directory:
            import fcntl
            debug_dir = Path(debug_directory)
            debug_dir.mkdir(parents=True, exist_ok=True)
            debug_lease = (debug_dir / '.active.lock').open('a')
            fcntl.flock(debug_lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        else:
            debug_dir, debug_lease = debug_worker(self.debug_home) if dump else (None,None)
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   PYTHONFAULTHANDLER='1',
                   TORCHINDUCTOR_COMPILE_THREADS=str(self.budget.compile_threads),
                   TMPDIR=scratch.name, TRITON_CACHE_DIR=scratch.name+'/triton')
        from autofusex.workloads.fuzz.scheduling.supervisor import _debug_env
        env = _debug_env(env, scratch.name, debug_dir, key[0] if isinstance(key, tuple) else None, dump)
        try:
            child = subprocess.Popen([sys.executable,'-m','autofusex.workloads.fuzz.scheduling.stage_worker',str(b.fileno())],
                pass_fds=tuple(dict.fromkeys((self.fd,b.fileno()) + ((queue_fd,) if queue_fd is not None else ())))+((debug_lease.fileno(),) if debug_lease else ()),start_new_session=True,stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
        except BaseException:
            a.close(); b.close(); scratch.cleanup()
            if debug_lease: debug_lease.close()
            raise
        b.close()
        from autofusex.execution.core_logs import ProcessTail
        worker = {'key':key,'child':child,'socket':a,'scratch':scratch,'tail':ProcessTail(child.stdout),
                  'debug_lease':debug_lease,'busy':False,'count':0,'identity':str(uuid.uuid4()),'rss_floor':None,
                  'last_used':time.monotonic_ns()}
        self.workers.append(worker)
        self.stats['spawned'] += 1
        return worker

    def _eviction_candidate(self):
        from collections import Counter
        idle = [w for w in self.workers if not w['busy']]
        if not idle:
            return None
        live_keys = Counter(w['key'] for w in self.workers if w['child'].poll() is None)
        return min(idle, key=lambda w: (w['child'].poll() is None,
                   live_keys[w['key']] <= 1, w.get('last_used', 0)))

    def _count_recycle(self, reason):
        self.stats['recycled'][reason] = self.stats['recycled'].get(reason, 0) + 1
        if reason == 'evicted':
            self.eviction['total'] += 1
            self.eviction['reasons'][reason] = self.eviction['reasons'].get(reason, 0) + 1
            self.eviction['last'] = {'reason': reason, 'at': time.time()}

    def stats_snapshot(self):
        with self.lock:
            return dict(self.stats, recycled=dict(self.stats['recycled']),
                        eviction=dict(self.eviction,
                            reasons=dict(self.eviction['reasons']),
                            last=dict(self.eviction['last']) if self.eviction['last'] else None))

    def submit(self, stage, job, timeout):
        # Runs in an I/O thread: startup, socket IO, termination, log cleanup
        # cannot block the supervisor's timeout/cancellation loop.
        lease = self.leases[stage.identity]
        job = dict(job)
        if job['kind'] != 'ab_replay':
            job['compile_overlap'] = (job['kind']=='first_call_combined' and
                   job.get('config',{}).get('backend') in {'af-mlir','af-legacy'})
        key = (job.get('config',{}).get('backend','cpu') if job['kind']=='first_call_combined' else 'cpu',
               lease['device'], job.get('config',{}).get('compile_threads', self.budget.compile_threads),
               bool(job.get('config',{}).get('dump',False)) if job['kind']=='first_call_combined' else False)
        # Keep the historical tuple shape for snapshots and callers. Queue
        # ownership changes between coordinators and is request-scoped, while
        # compiler dump paths are inherited by the worker and therefore must
        # remain in the compatibility key.
        debug_directory = job.get('debug_directory') if key[3] else None
        key = tuple(key) + (None, debug_directory)
        return self.executor.submit(self._run, stage.identity, key, job, timeout)

    def _run(self, identity, key, job, timeout):
        # Only the coordinator mutates admission. Worker allocation is serialized
        # separately from IO so CPU and NPU branches may execute concurrently.
        import threading
        if not hasattr(self,'lock'):
            raise RuntimeError('pool lock not initialized')
        worker = None
        try:
            with self.lock:
                if self.closing or identity in self.cancelled:
                    raise RuntimeError('stage cancelled before worker dispatch')
                # Keep the narrow call shape used by embedders and tests that
                # replace _worker. Context is attached to the job and handled
                # by the concrete worker allocator when supported.
                import inspect
                try:
                    inspect.signature(self._worker).bind(
                        key, job.get('debug_directory'), job.get('queue_fd'))
                except TypeError:
                    worker = self._worker(key)
                else:
                    worker = self._worker(key, job.get('debug_directory'), job.get('queue_fd'))
                worker['busy'] = True
                worker['stage'] = identity
            if self.closing or identity in self.cancelled:
                raise RuntimeError('stage cancelled during worker startup')
            worker['socket'].settimeout(timeout)
            send(worker['socket'],job)
            deadline = time.monotonic() + timeout
            response = receive(worker['socket'])
            while 'event' in response:
                self._device_transition(identity, response['event'], deadline)
                worker['socket'].settimeout(max(.001, deadline-time.monotonic()))
                send(worker['socket'], {'granted': response['event']})
                response = receive(worker['socket'])
            response['worker_id'] = worker['identity']
            observations = response.get('value', {}).pop('compile_observations', [])
            if observations:
                response['compile_observations'] = observations
            worker['count'] += 1
            response['worker_use_count'] = worker['count']
            from autofusex.execution.scheduling.budgets import group_rss, scratch_size
            rss = group_rss(worker['child'].pid)
            response['rss_bytes'] = rss
            # Use the same per-process estimate as automatic resource planning.
            # The total pool budget remains an independent running-time guard.
            rss_limit = min((1 + key[2]) * 2 * 1024**3,
                            self.memory_capacity // self.budget.cpu_workers)
            response['rss_limit_bytes'] = rss_limit
            device_resident = response.get('value',{}).get('device_memory_bytes') or 0
            # Only a successfully cleaned adapter may opt into runtime reuse.
            # Missing capability reports retain the conservative isolation policy.
            isolated_session = (job['kind']=='first_call_combined' and
                                not response.get('value',{}).get('persistent_runtime', False))
            case_skipped = response.get('value', {}).get('case_skipped', False)
            # First matching reason wins, so the distribution adds up to the number of recycled workers.
            reason = ('isolated' if isolated_session else
                      'stage_failed' if not response['ok'] and job['kind'] != 'generate' else
                      # compare preserves errors from its input result; that
                      # is not a failure of this CPU worker. Its own exceptions
                      # still take the stage_failed/crashed isolation paths.
                      'case_error' if job['kind'] != 'compare' and not case_skipped and response.get('value',{}).get('result',{}).get('status') in {'error','unsupported'} else
                      'memory_budget' if rss > rss_limit else
                      'device_resident' if device_resident > 16*1024**2 else
                      'scratch' if scratch_size(worker['scratch'].name) > self.cache_capacity//max(1,self.budget.cpu_workers) else None)
            recycle = reason is not None
            response['worker_recycle_reason'] = reason
            with self.lock:
                if recycle:
                    self._count_recycle(reason)
                    self._retire(worker); self.workers.remove(worker)
                else:
                    worker['last_used'] = time.monotonic_ns()
                    worker['busy'] = False
            return response
        except BaseException as exc:
            log = ''
            process_status = ''
            if worker is not None:
                with self.lock:
                    if worker in self.workers:
                        self._count_recycle('crashed')
                        child = worker['child']
                        # EOF may arrive just before waitpid observes process exit.
                        # Give it a bounded grace period before cleanup sends signals.
                        before = child.poll()
                        if before is None and isinstance(exc, (EOFError, ConnectionError)):
                            try:
                                before = child.wait(timeout=.2)
                            except subprocess.TimeoutExpired:
                                pass
                        log = self._retire(worker); self.workers.remove(worker)
                        def status(code):
                            if code is None:
                                return 'running'
                            if code < 0:
                                import signal
                                try:
                                    name = signal.Signals(-code).name
                                except ValueError:
                                    name = 'unknown'
                                return f'{code} ({name})'
                            return str(code)
                        process_status = (f'Worker process: pid={child.pid}, stage={job["kind"]}, '
                            f'pre_cleanup={status(before)}, post_cleanup={status(child.returncode)}, '
                            f'cleanup_requested={before is None}, '
                            f'cancel_requested={identity in self.cancelled}, pool_closing={self.closing}')
                        if job.get('log_path'):
                            from autofusex.client.cleanup import case_log_lease
                            path = Path(job['log_path'])
                            with case_log_lease(path.parent):
                                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                                with os.fdopen(fd, 'a') as output:
                                    output.write('\n' + process_status + '\n')
            if job['kind']=='record' and job.get('save'):
                from autofusex.workloads.fuzz.scheduling.supervisor import _has_result
                if _has_result(Path(job['database']),job['task']):
                    return {'ok':True,'value':{'saved':True,'status':job['result']['status']},'finished':time.monotonic_ns()}
            if (log or process_status) and isinstance(exc, Exception):
                from autofusex.execution.failure_details import redact
                message = redact(f'{type(exc).__name__}: {exc}')[:300]
                detail = message + ('\nWorker log:\n' + log if log else '')
                # Keep process evidence even after downstream 1600-char excerpts.
                raise RuntimeError(detail + '\n' + process_status) from None
            raise

    def _device_transition(self, identity, event, deadline):
        with self.resources:
            lease = self.leases[identity]
            if not lease['device_uuid']:
                raise RuntimeError('device transition on CPU stage')
            if event == 'compile_wait':
                if not lease['device_held']:
                    raise RuntimeError('device already suspended')
                now = time.monotonic_ns()
                lease['device_intervals'].append([lease.pop('device_since'), now])
                lease['compile_since'] = now
                lease['device_held'] = False
                # The worker is now a producer waiting on host compilation.
                # Return its CPU admission token while retaining the lease and
                # device memory reservation until the compiled kernel resumes.
                lease['cpu_released'] = True
                self.resources.notify_all()
                return
            if event != 'device_resume' or lease['device_held']:
                raise RuntimeError('invalid device transition')
            now = time.monotonic_ns()
            lease.setdefault('compile_wait_intervals', []).append([lease.pop('compile_since'), now])
            lease['device_wait_since'] = now
            self.device_waiters.append(identity)
            try:
                while True:
                    if self.closing or identity in self.cancelled:
                        raise RuntimeError('stage cancelled waiting for device')
                    remaining = deadline-time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError('device resume deadline exceeded')
                    occupied = any(x.get('device_held', True) and x['device_uuid']==lease['device_uuid']
                                   for i,x in self.leases.items() if i!=identity)
                    first = min((i for i in self.device_waiters if self.leases[i]['device_uuid']==lease['device_uuid']),
                                key=lambda i: -self.leases[i].get('priority', 0))
                    higher = any(s.priority > lease.get('priority', 0)
                                 and lease['device'] in s.requirements.devices
                                 and s.identity not in self.leases for s in list(self.pending_stages.values()))
                    cpu_available = (sum(x['cpu_tokens'] for x in self.leases.values() if not x.get('cpu_released', False))
                                     + lease['cpu_tokens'] <= self.cpu_capacity)
                    if not occupied and first == identity and not higher and cpu_available:
                        lease['device_held'] = True
                        lease['cpu_released'] = False
                        lease['device_since'] = time.monotonic_ns()
                        lease.setdefault('device_wait_intervals', []).append(
                            [lease.pop('device_wait_since'), lease['device_since']])
                        return
                    self.resources.wait(min(.1, remaining))
            finally:
                self.device_waiters.remove(identity)

    def cancel(self, identity):
        # SIGKILL the entire group; I/O thread reaps it and publishes completion.
        import signal
        with self.resources:
            self.cancelled.add(identity)
            self.resources.notify_all()
        for worker in list(self.workers):
            if worker.get('stage')==identity and worker['busy']:
                try: os.killpg(worker['child'].pid,signal.SIGKILL)
                except ProcessLookupError: pass

    def release(self, identity):
        with self.resources:
            lease = self.leases.pop(identity)
            now = time.monotonic_ns()
            for clock, intervals in [('compile_since', 'compile_wait_intervals'),
                                     ('device_wait_since', 'device_wait_intervals')]:
                if clock in lease:
                    lease.setdefault(intervals, []).append([lease.pop(clock), now])
            if lease.get('device_since') is not None:
                lease['device_intervals'].append([lease.pop('device_since'), now])
            self.cancelled.discard(identity)
            self.resources.notify_all()
            return dict(lease,released=now)

    def close(self):
        self.closing = True
        for identity in list(self.leases): self.cancel(identity)
        self.executor.shutdown(wait=True)
        for worker in list(self.workers): self._retire(worker)
        self.workers.clear()
        self.compiled_queue.close()
