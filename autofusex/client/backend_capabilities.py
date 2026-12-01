"""Probe optional NPU backends without initializing NPU state in the coordinator."""
import json
import os
import subprocess
import sys
import time

_cache = {}


def probe(backend, build):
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


def optional_packages(env):
    import hashlib
    packages = {}
    version, build = env.get('torch_npu'), env.get('torch_npu_build')
    if version and build and probe('eager-npu', build):
        packages['eager-npu'] = dict(version=version, sha256=build)
        if env.get('triton') and env.get('triton_build'):
            identity = hashlib.sha256(json.dumps([build, env['triton_build']], separators=(',', ':')).encode()).hexdigest()
            if probe('triton-npu', identity):
                packages['triton-npu'] = dict(version=env['triton'], sha256=identity)
    return packages
