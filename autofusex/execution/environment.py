"""Shared runtime environment policy and read-only execution provenance."""
import hashlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import sys
import time
from functools import lru_cache


def runtime_environment(base, *, dump=False):
    """Default to errors, preserve explicit levels, and enable debug logs for dumps."""
    env = dict(base)
    if dump:
        env['ASCEND_GLOBAL_LOG_LEVEL'] = '0'
    else:
        env.setdefault('ASCEND_GLOBAL_LOG_LEVEL', '3')
    return env


@lru_cache(maxsize=512)
def _file_digest(path, size, mtime_ns, ctime_ns):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.digest()


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def autofuse_mlir_sha256(environment):
    """Fingerprint the two shared libraries used for the Autofuse package identity."""
    pyautofuse = environment.get('autofuse_binary')
    codegen = environment.get('codegen_binary')
    if not pyautofuse or not codegen:
        return None
    return hashlib.sha256((pyautofuse + codegen).encode('ascii')).hexdigest()


def _loaded_codegen_library():
    """Return the codegen library loaded by this process, when available.

    The loaded path is authoritative because a process can inherit a library
    from a different installation than the one currently visible on disk.
    """
    # Loading the Autofuse extension first makes the process mapping reflect
    # the runtime that an af-mlir task will use. This keeps the identity read
    # live when collect() is called before the first replay.
    try:
        importlib.import_module('autofuse.pyautofuse')
    except (ImportError, OSError):
        pass
    try:
        paths = set()
        for line in Path('/proc/self/maps').read_text().splitlines():
            if 'libaihac_codegen.so' not in line:
                continue
            fields = line.split()
            if len(fields) < 6:
                continue
            path = fields[-1]
            if path == '(deleted)':
                path = fields[-2]
            paths.add(path)
        if len(paths) == 1:
            path = Path(paths.pop())
            if path.is_file():
                return path
    except (OSError, ValueError):
        pass
    try:
        roots = []
        for name in ('torch_npu', 'autofuse'):
            spec = importlib.util.find_spec(name)
            if spec and spec.origin:
                roots.append(Path(spec.origin).parent)
        if os.environ.get('ASCEND_HOME_PATH'):
            roots.append(Path(os.environ['ASCEND_HOME_PATH']))
        candidates = []
        for root in roots:
            candidates.extend(root.rglob('libaihac_codegen.so'))
        return sorted(set(candidates))[0] if candidates else None
    except (ImportError, ValueError, OSError):
        return None


def collect(home=None):
    from autofusex.client.paths import load_config
    # Managed queues live under home/runs/<id>, not directly under home.
    # Their descendants inherit the installation home from the task launcher.
    task_home = os.environ.get('AFX_TASK_HOME')
    config = load_config(task_home or home)
    if task_home and config is None:
        raise ValueError('managed task installation configuration is missing: ' + task_home)
    config = config or {}
    identity = config.get('identity', {})
    result = {'python': platform.python_version(), 'platform': sys.platform,
              'machine': platform.machine(), 'device_name': identity.get('display_name'),
              'user_id': identity.get('user_id'), 'installation_id': config.get('source_id')}
    for package, key in [('torch','torch'),('torch-npu','torch_npu'),('triton-ascend','triton'),('autofusex','package_version')]:
        try: result[key] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: result[key] = None
    # Prefer the graph-autofusion run package's version.info, derived from the
    # actually imported autofuse package. Fall back to the selected toolkit
    # version only when the run-package manifest is unavailable.
    result['cann'] = None
    result['graph_autofusion'] = None
    version_files = []
    try:
        spec = importlib.util.find_spec('autofuse')
        if spec and spec.origin:
            package_root = Path(spec.origin).resolve().parent
            version_files.extend(parent/'share/info/graph_autofusion/version.info'
                                 for parent in package_root.parents)
    except (ImportError, ValueError, OSError):
        pass
    root = os.environ.get('ASCEND_HOME_PATH')
    if root:
        root = Path(root)
        version_files.extend((root/'share/info/graph_autofusion/version.info',
                              root/'compiler/version.info'))
    for version_file in version_files:
        try:
            lines = version_file.read_text().splitlines()
            for line in lines:
                key, separator, value = line.partition('=')
                if separator and key.strip() == 'Version' and value.strip():
                    result['cann'] = value.strip()
                    if version_file.parent.name == 'graph_autofusion':
                        result['graph_autofusion'] = value.strip()
                    break
            if result['cann']:
                break
        except (OSError, UnicodeError):
            pass
    # Fingerprint the actually selected binary, NOT an unrelated source checkout.
    try:
        spec = importlib.util.find_spec('autofuse')
        binary = Path(spec.origin).parent/'pyautofuse.so' if spec and spec.origin else None
        if binary and binary.is_file():
            result['autofuse_binary'] = _sha256_file(binary)
            # Local modification time of the selected binary: when this client
            # was last updated, shown next to the digest by the fleet page.
            result['autofuse_binary_mtime'] = binary.stat().st_mtime_ns // 1_000_000_000
            manifest = binary.with_name('build-info.json')
            if manifest.is_file():
                import json
                metadata = json.loads(manifest.read_text())
                if metadata.get('binary_sha256') == result['autofuse_binary']:
                    result['autofuse_commit'] = metadata.get('commit')
    except (ImportError, ValueError, OSError):
        pass
    codegen = _loaded_codegen_library()
    if codegen:
        try:
            result['codegen_binary'] = _sha256_file(codegen)
            result['codegen_binary_path'] = str(codegen)
            result['codegen_binary_mtime'] = codegen.stat().st_mtime_ns // 1_000_000_000
        except OSError:
            pass
    # Include local lowering patches: a wheel version alone is not a build ID.
    digest = hashlib.sha256()
    try:
        spec = importlib.util.find_spec('torch_npu')
        package = Path(spec.origin).parent if spec and spec.origin else None
        files = sorted((package / '_inductor').rglob('*.py')) if package else []
        files += sorted((package / 'lib').glob('*.so')) if package else []
        for path in files:
            digest.update(str(path.relative_to(package)).encode())
            stat = path.stat()
            digest.update(_file_digest(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        if files:
            result['torch_npu_build'] = digest.hexdigest()
    except (ImportError, ValueError, OSError):
        pass
    try:
        distribution = importlib.metadata.distribution('triton-ascend')
        digest = hashlib.sha256()
        files = sorted(str(p) for p in distribution.files or []
                       if str(p).startswith('triton/') and str(p).endswith(('.py', '.so')))
        for name in files:
            path = distribution.locate_file(name)
            stat = path.stat()
            digest.update(name.encode())
            digest.update(_file_digest(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        if files:
            result['triton_build'] = digest.hexdigest()
    except (importlib.metadata.PackageNotFoundError, OSError):
        pass
    result['compiler_flags'] = {k: os.environ.get(k, '') for k in
        ('AUTOFUSE_FLAGS', 'AUTOFUSE_DFX_FLAGS', 'TORCHINDUCTOR_ASCENDC_DEBUG', 'TORCHINDUCTOR_NPU_BACKEND')}
    return result


def backend_versions(environment):
    """Package versions displayed by the fleet, distinct from backend names.

    The Autofuse entry is `<version>+<first 3 sha256 chars of the composite
    pyautofuse/codegen identity>+
    <latest pyautofuse/codegen mtime, YYYYMMDDHHMM in Beijing time (UTC+8)`.
    The timestamp covers both runtime components while the full composite
    identity remains in the retest package fingerprint.
    """
    version = environment.get('graph_autofusion') or environment.get('cann')
    mlir_sha = autofuse_mlir_sha256(environment)
    if version and mlir_sha:
        version += '+' + mlir_sha[:3]
        mtimes = [environment.get('autofuse_binary_mtime'), environment.get('codegen_binary_mtime')]
        mtime = max(value for value in mtimes if value) if any(mtimes) else None
        if mtime:
            # Always Beijing time: the fleet page must not depend on the
            # client host's timezone setting.
            version += '+' + time.strftime('%Y%m%d%H%M', time.gmtime(mtime + 8 * 3600))
    return {'autofuse': version,
            'torch-npu': environment.get('torch_npu'),
            'triton-ascend': environment.get('triton')}
