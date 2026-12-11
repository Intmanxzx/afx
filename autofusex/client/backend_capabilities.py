"""Probe optional NPU backends without initializing NPU state in the coordinator."""
import hashlib
import json
import os
import subprocess
import sys
import time

_cache = {}


def _identity(version, build=None):
    """Use an explicit build fingerprint when available, else the package version."""
    if isinstance(build, str) and len(build) == 64 and all(c in "0123456789abcdef" for c in build):
        return build
    return hashlib.sha256(str(version).encode()).hexdigest()


def probe(backend, build):
    """Probe one backend; retained for callers that need an individual answer."""
    key = (backend, build)
    cached = _cache.get(key)
    if cached and time.monotonic() - cached[0] < 60:
        return cached[1]
    code = 'import torch, torch_npu; assert torch.npu.device_count() > 0'
    if backend == 'triton-npu':
        code += '; import triton; import torch_npu._inductor; from triton.runtime import driver; driver.active.get_current_target()'
    env = dict(os.environ, TORCHINDUCTOR_NPU_BACKEND='triton')
    try:
        result = subprocess.run([sys.executable, '-c', code], env=env,
                                capture_output=True, timeout=30)
        ready = result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ready = False
    _cache[key] = (time.monotonic(), ready)
    return ready


def probe_environment(torch_npu_version, triton_version=None):
    """Probe eager and Triton availability in one short-lived subprocess.

    The two probes used to run serially with independent 30-second timeouts, so
    an unavailable Triton driver could double command latency.  Import once,
    check the NPU, then conditionally check Triton in the same process.
    """
    key = ('environment', torch_npu_version, triton_version)
    cached = _cache.get(key)
    if cached and time.monotonic() - cached[0] < 60:
        return set(cached[1])
    if not torch_npu_version:
        _cache[key] = (time.monotonic(), ())
        return set()
    code = (
        'import json\n'
        'result = {"eager-npu": False, "triton-npu": False}\n'
        'try:\n'
        ' import torch, torch_npu\n'
        ' result["eager-npu"] = torch.npu.device_count() > 0\n'
        'except Exception:\n'
        ' pass\n'
        'if result["eager-npu"] and __import__("sys").argv[1] == "1":\n'
        ' try:\n'
        '  import triton, torch_npu._inductor\n'
        '  from triton.runtime import driver\n'
        '  driver.active.get_current_target()\n'
        '  result["triton-npu"] = True\n'
        ' except Exception:\n'
        '  pass\n'
        'print(json.dumps(result))\n'
    )
    env = dict(os.environ, TORCHINDUCTOR_NPU_BACKEND='triton')
    try:
        completed = subprocess.run(
            [sys.executable, '-c', code, '1' if triton_version else '0'],
            env=env, capture_output=True, timeout=30, text=True,
        )
        status = {}
        if completed.returncode == 0:
            for line in reversed(completed.stdout.splitlines()):
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    status = value
                    break
    except (OSError, subprocess.TimeoutExpired, ValueError):
        status = {}
    ready = {name for name, value in status.items() if value is True}
    _cache[key] = (time.monotonic(), tuple(sorted(ready)))
    return ready


def optional_packages(env, *, probe_results=None):
    packages = {}
    version = env.get('torch_npu')
    if not version:
        return packages
    build = env.get('torch_npu_build')
    ready = probe_results
    if ready is None:
        # Full execution provenance still carries exact build fingerprints;
        # use the legacy per-backend probes there. The lightweight version
        # inventory has only package versions and uses one combined probe.
        if build:
            ready = set()
            eager_key = _identity(version, build)
            if probe('eager-npu', eager_key):
                ready.add('eager-npu')
                if env.get('triton') and env.get('triton_build'):
                    triton_key = _identity(env['triton'], env['triton_build'])
                    identity = hashlib.sha256(json.dumps(
                        [eager_key, triton_key], separators=(',', ':')
                    ).encode()).hexdigest()
                    if probe('triton-npu', identity):
                        ready.add('triton-npu')
        else:
            ready = probe_environment(version, env.get('triton'))
    eager_identity = _identity(version, build)
    if 'eager-npu' in ready:
        packages['eager-npu'] = dict(version=version, sha256=eager_identity)
        triton = env.get('triton')
        if triton and 'triton-npu' in ready:
            triton_identity = _identity(triton, env.get('triton_build'))
            identity = hashlib.sha256(json.dumps(
                [eager_identity, triton_identity], separators=(',', ':')
            ).encode()).hexdigest()
            packages['triton-npu'] = dict(version=triton, sha256=identity)
    return packages
