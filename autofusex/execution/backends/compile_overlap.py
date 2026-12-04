"""Yield a staged device reservation while AscendC build futures finish.

No compiler output crosses processes. Top-N generates candidates on the host;
device autotuning runs in NpuInductorAutoTuneKernel.load(), after wait returns
and ownership has been restored. PGO/unknown futures retain device ownership.
Runtime patches live only in one worker invocation.
"""
from contextlib import contextmanager
from concurrent.futures import Future
from unittest.mock import patch
import os
import threading
import time


class DeviceOwnershipLost(BaseException):
    """Abort the worker; ordinary per-shape recovery cannot run without a lease."""


def _proc_snapshot(root_pid, *, details=False):
    """Return a small /proc-only snapshot of this worker's compiler tree.

    This is deliberately best-effort and Linux-specific.  It does not import
    psutil or modify compiler/runtime state; unavailable or disappearing proc
    entries are simply ignored.
    """
    if not os.path.isdir('/proc'):
        return (0, 0, 0, {'host': set(), 'device': set()}) if details else (0, 0, 0)
    parents = {root_pid: None}
    rows = {}
    commands = {}
    try:
        for name in os.listdir('/proc'):
            if not name.isdigit():
                continue
            pid = int(name)
            try:
                fields = open(f'/proc/{pid}/stat', encoding='ascii').read().rsplit(')', 1)[1].split()
                # After the executable name: state is index 0, ppid index 1,
                # utime/stime are indexes 11/12 in this reduced slice.
                ppid = int(fields[1]); utime = int(fields[11]); stime = int(fields[12])
                threads = int(fields[17])
                if details:
                    try:
                        commands[pid] = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\0', b' ').decode('utf-8', 'ignore')
                    except OSError:
                        commands[pid] = ''
            except (OSError, ValueError, IndexError):
                continue
            rows[pid] = (ppid, utime + stime, threads)
        changed = True
        while changed:
            changed = False
            for pid, (ppid, *_rest) in rows.items():
                if pid not in parents and ppid in parents:
                    parents[pid] = ppid
                    changed = True
        descendants = [pid for pid in rows if pid in parents and pid != root_pid]
        ticks = sum(rows[pid][1] for pid in descendants)
        threads = sum(rows[pid][2] for pid in descendants)
        if not details:
            return len(descendants), threads, ticks
        current = {'host': set(), 'device': set()}
        for pid in descendants:
            command = commands.get(pid, '')
            if 'bisheng' not in command:
                continue
            if ' -x c++ ' in command or 'tiling_func.cpp' in command:
                current['host'].add(pid)
            elif ' -x asc ' in command or ' -cc1 ' in command or 'op_kernel.cpp' in command:
                current['device'].add(pid)
        return len(descendants), threads, ticks, current
    except OSError:
        return (0, 0, 0, {'host': set(), 'device': set()}) if details else (0, 0, 0)


def _sample_process_tree(root_pid, stop, interval=0.1):
    """Sample compiler descendants while AFX waits on async compilation."""
    samples = []
    kinds = {'host': [], 'device': []}
    while not stop.is_set():
        now = time.monotonic_ns()
        count, threads, ticks, current = _proc_snapshot(root_pid, details=True)
        for kind, pids in current.items():
            if pids:
                kinds[kind].append((now, pids))
        samples.append((count, threads, ticks))
        stop.wait(interval)
    now = time.monotonic_ns()
    count, threads, ticks, current = _proc_snapshot(root_pid, details=True)
    for kind, pids in current.items():
        if pids:
            kinds[kind].append((now, pids))
    samples.append((count, threads, ticks))
    if not samples:
        return {}
    result = {
        'sample_count': len(samples),
        'max_descendant_processes': max(x[0] for x in samples),
        'max_descendant_threads': max(x[1] for x in samples),
    }
    for kind in ('host', 'device'):
        rows = kinds[kind]
        result[kind + '_process_count'] = len({pid for _, pids in rows for pid in pids})
        result[kind + '_first_seen_ns'] = min((t for t, _ in rows), default=None)
        result[kind + '_last_seen_ns'] = max((t for t, _ in rows), default=None)
    return result


@contextmanager
def overlap_compile(adapter):
    transition = getattr(adapter, 'device_transition', None)
    if transition is None or adapter.name not in {'af-mlir', 'af-legacy'}:
        yield
        return
    import os
    flags = os.environ.get('AUTOFUSE_DFX_FLAGS', '').lower()
    if 'pgo' in flags:
        yield
        return
    try:
        from torch._inductor.async_compile import AsyncCompile
        from torch._inductor.codecache import CodeCacheFuture
        from torch_npu._inductor.ascendc import compiler
        coordinator = compiler._start_parallel_jit_coordinator
        # Both the JIT coordinator and Top-N build return this CPU-build future.
        feature_type = getattr(compiler, '_AscendcFeature', ())
    except (ImportError, AttributeError):
        yield
        return
    safe = set()
    submissions = {}
    observations = getattr(adapter, 'compile_observations', None)
    if observations is None:
        observations = adapter.compile_observations = []
    original_wait = AsyncCompile.wait

    def submit(*args, **kwargs):
        submitted = time.monotonic_ns()
        future = coordinator(*args, **kwargs)
        safe.add(future)
        # Keep this AFX-side timestamp only; the future remains untouched.
        submissions[future] = submitted
        return future

    def wait(instance, scope):
        futures = [v for v in scope.values() if isinstance(v, (Future, CodeCacheFuture))]
        if not futures or any(f not in safe and not isinstance(f, feature_type) for f in futures):
            return original_wait(instance, scope)
        # Inputs may have asynchronous copies queued before tracing.
        wait_entered = time.monotonic_ns()
        adapter.synchronize()
        adapter.lease.close()
        transition('compile_wait')
        started = time.monotonic_ns()
        submitted = [submissions.get(f) for f in futures]
        sample_stop = threading.Event()
        sample_result = {}
        sampler = None
        if os.environ.get('AFX_COMPILE_PROCESS_SAMPLING', '0').lower() in {'1', 'true', 'on'}:
            sampler = threading.Thread(target=lambda: sample_result.update(
                _sample_process_tree(os.getpid(), sample_stop)),
                name='afx-compile-sampler', daemon=True)
            try:
                sampler.start()
            except RuntimeError:
                sampler = None  # Diagnostics must not prevent lease restoration.
        try:
            return original_wait(instance, scope)
        finally:
            compiled = time.monotonic_ns()
            if sampler is not None:
                sample_stop.set()
                sampler.join(timeout=1)
            # The scheduler grants the slot before the OS lease is reacquired.
            # Even compilation failure must regain ownership before cleanup.
            try:
                transition('device_resume')
                granted = time.monotonic_ns()
                adapter.lease.acquire(timeout=60)
                acquired = time.monotonic_ns()
            except Exception as exc:
                raise DeviceOwnershipLost('device ownership could not be restored') from exc
            observations.append(dict(future_count=len(futures),
                                     wait_enter_ns=wait_entered,
                                     compile_submitted_ns=min((x for x in submitted if x is not None), default=None),
                                     compile_wait_ns=compiled-started,
                                     device_queue_wait_ns=granted-compiled,
                                     device_reacquire_ns=acquired-granted,
                                     compile_boundary_ns=compiled-wait_entered,
                                     **{k: v for k, v in sample_result.items()
                                        if v is not None}))
            safe.difference_update(futures)
            for future in futures:
                submissions.pop(future, None)

    with patch.object(compiler, '_start_parallel_jit_coordinator', submit), patch.object(AsyncCompile, 'wait', wait):
        yield
