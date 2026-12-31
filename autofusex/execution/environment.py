"""Shared runtime environment policy and read-only execution provenance."""
import hashlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import re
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
    """Return the active codegen library without walking whole CANN trees.

    The loaded path is authoritative because a process can inherit a library
    from a different installation than the one currently visible on disk.
    Standard CANN/PYTHONPATH locations are checked first. A recursive search
    remains only as a compatibility fallback for unusual installations.
    """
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

    candidates = []
    root = os.environ.get('ASCEND_HOME_PATH')
    if root:
        root = Path(root)
        candidates.extend((root / 'lib64' / 'libaihac_codegen.so',
                           root / 'lib' / 'libaihac_codegen.so'))
    for directory in os.environ.get('LD_LIBRARY_PATH', '').split(os.pathsep):
        if directory:
            candidates.append(Path(directory) / 'libaihac_codegen.so')
    try:
        spec = importlib.util.find_spec('autofuse')
        if spec and spec.origin:
            package_root = Path(spec.origin).resolve().parent
            candidates.extend((
                package_root / 'libaihac_codegen.so',
                package_root.parent / 'lib64' / 'libaihac_codegen.so',
                package_root.parent.parent / 'lib64' / 'libaihac_codegen.so',
            ))
    except (ImportError, ValueError, OSError):
        pass
    for path in candidates:
        if path.is_file():
            return path

    # Loading the extension is only needed for the fallback search: it makes
    # the process map reveal a non-standard runtime location if one is used.
    try:
        importlib.import_module('autofuse.pyautofuse')
        for line in Path('/proc/self/maps').read_text().splitlines():
            if 'libaihac_codegen.so' not in line:
                continue
            path = Path(line.split()[-1])
            if path.is_file():
                return path
    except (ImportError, OSError, ValueError):
        pass

    try:
        roots = []
        for name in ('torch_npu', 'autofuse'):
            spec = importlib.util.find_spec(name)
            if spec and spec.origin:
                roots.append(Path(spec.origin).parent)
        if root:
            roots.append(root)
        matches = []
        for candidate_root in roots:
            matches.extend(candidate_root.rglob('libaihac_codegen.so'))
        return sorted(set(matches))[0] if matches else None
    except (ImportError, ValueError, OSError):
        return None


def _info_fields(path):
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return {}
    fields = {}
    for line in lines:
        key, separator, value = line.partition("=")
        if separator and value.strip():
            fields[key.strip().lower()] = value.strip()
    return fields


def _format_info_date(value):
    match = re.match(r"^(\d{4})(\d{2})(\d{2})", value or "")
    if not match:
        return None
    return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"


def _cann_roots(explicit_only=False):
    roots = []

    def add(value):
        if not value:
            return
        base = Path(value).expanduser()
        candidates = [base]
        cann = base / "cann"
        if cann.exists():
            candidates.insert(0, cann)
        for candidate in candidates:
            if candidate not in roots:
                roots.append(candidate)

    for key in (("ASCEND_HOME_PATH", "CANN_HOME") if explicit_only else
                ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "CANN_HOME")):
        add(os.environ.get(key))
    if not explicit_only:
        add(str(Path.home() / "Ascend"))
        add("/usr/local/Ascend/ascend-toolkit/latest")
        add("/usr/local/Ascend/cann")
        add("/usr/local/Ascend")
    return roots


def _discover_autofuse_runtime(roots):
    package = binary = codegen = None
    for root in roots:
        if package is None:
            candidate = root / "python" / "site-packages" / "autofuse"
            if candidate.is_dir():
                package = candidate
        if binary is None:
            candidate = root / "python" / "site-packages" / "autofuse" / "pyautofuse.so"
            if candidate.is_file():
                binary = candidate
        if codegen is None:
            for candidate in (
                root / f"{platform.machine()}-linux" / "lib64" / "libaihac_codegen.so",
                root / "lib64" / "libaihac_codegen.so",
                root / "lib" / "libaihac_codegen.so",
            ):
                if candidate.is_file():
                    codegen = candidate
                    break
        if binary is not None and codegen is not None:
            break
    return package, binary, codegen


def _discover_cann_versions():
    roots = _cann_roots()
    machine = platform.machine()
    toolkit = ops = toolkit_date = ops_date = None
    for root in roots:
        if toolkit is None:
            for candidate in (
                root / "compiler" / "version.info",
                root / "share" / "info" / "asc-devkit" / "version.info",
                root / "opp" / "version.info",
                root / "version.info",
            ):
                fields = _info_fields(candidate)
                toolkit = fields.get("version")
                if toolkit:
                    toolkit_date = _format_info_date(fields.get("timestamp"))
                    break
        if ops is None:
            candidates = [
                root / "ascend_ops_install.info",
                root / f"{machine}-linux" / "ascend_ops_install.info",
                root / "opp" / "ascend_ops_install.info",
            ]
            candidates.extend(sorted(root.glob("*-linux/ascend_ops_install.info")))
            for candidate in candidates:
                fields = _info_fields(candidate)
                ops = fields.get("version")
                if ops:
                    ops_date = _format_info_date(fields.get("timestamp"))
                    if not ops_date:
                        ops_date = _format_info_date(_info_fields(root / "opp" / "version.info").get("timestamp"))
                    break
        if toolkit is not None and ops is not None:
            break
    return toolkit, ops, toolkit_date, ops_date


def collect_versions(home=None):
    """Collect versions and Autofuse identities without scanning Torch/Triton.

    Package versions come directly from installed distribution metadata.  The
    expensive recursive build fingerprints are only collected by ``collect``
    for execution provenance; ``afx env versions`` and startup inventory do
    not need to read every torch-npu/Triton source and shared library.
    """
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
              'user_id': identity.get('user_id'), 'installation_id': config.get('source_id'),
              'python_executable': sys.executable}
    for package, key in [('torch','torch'),('torch-npu','torch_npu'),
                         ('triton-ascend','triton'),('tensorflow','tensorflow'),
                         ('autofusex','package_version')]:
        try: result[key] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: result[key] = None
    try:
        spec = importlib.util.find_spec('torch_npu')
        if spec and spec.origin:
            result['torch_npu_path'] = str(Path(spec.origin).parent)
    except (ImportError, ValueError, OSError):
        pass
    try:
        distribution = importlib.metadata.distribution('triton-ascend')
        result['triton_path'] = str(distribution.locate_file('triton'))
    except (importlib.metadata.PackageNotFoundError, OSError):
        pass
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
    roots = _cann_roots(explicit_only=True)
    for root in roots:
        version_files.append(root / 'share/info/graph_autofusion/version.info')
        version_files.append(root / 'compiler/version.info')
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
    # Fingerprint the actually selected Autofuse binary, NOT an unrelated
    # source checkout.  Graph-autofusion has no dependable package version, so
    # its two runtime libraries remain the authoritative identity.
    try:
        spec = importlib.util.find_spec('autofuse')
        binary = Path(spec.origin).parent/'pyautofuse.so' if spec and spec.origin else None
        if binary and binary.is_file():
            result['autofuse_path'] = str(binary)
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
    package, fallback_binary, fallback_codegen = _discover_autofuse_runtime(roots)
    if 'autofuse_binary' not in result and fallback_binary is not None:
        try:
            result['autofuse_binary'] = _sha256_file(fallback_binary)
        except OSError:
            pass
        try:
            result['autofuse_binary_mtime'] = fallback_binary.stat().st_mtime_ns // 1_000_000_000
        except OSError:
            pass
    codegen = _loaded_codegen_library()
    if codegen is None:
        codegen = fallback_codegen
    if codegen:
        try:
            result['codegen_binary'] = _sha256_file(codegen)
            result['codegen_binary_path'] = str(codegen)
            result['codegen_binary_mtime'] = codegen.stat().st_mtime_ns // 1_000_000_000
        except OSError:
            pass
    result['compiler_flags'] = {k: os.environ.get(k, '') for k in
        ('AUTOFUSE_FLAGS', 'AUTOFUSE_DFX_FLAGS', 'TORCHINDUCTOR_ASCENDC_DEBUG', 'TORCHINDUCTOR_NPU_BACKEND')}
    result['cann_toolkit'], result['cann_ops'], result['cann_toolkit_date'], result['cann_ops_date'] = _discover_cann_versions()
    for root in _cann_roots():
        if any((root / rel).is_file() for rel in ('compiler/version.info', 'share/info/asc-devkit/version.info', 'opp/version.info')):
            result['cann_root'] = str(root)
            break
    return result


def collect(home=None):
    """Collect complete execution provenance, including local lowering patches."""
    result = collect_versions(home)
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
    return result


BACKEND_PATH_KEYS = ('autofuse_path', 'tensorflow_path', 'tensorflow_plugin_path',
                       'cann_root', 'torch_npu_path', 'triton_path')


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
    versions = {'autofuse': version,
                'tensorflow': environment.get('tensorflow'),
                'torch-npu': environment.get('torch_npu'),
                'triton-ascend': environment.get('triton')}
    def with_date(version, date):
        return f"{version} ({date})" if version and date else version
    if environment.get('cann_toolkit') is not None:
        versions['cann-toolkit'] = with_date(environment.get('cann_toolkit'), environment.get('cann_toolkit_date'))
    if environment.get('cann_ops') is not None:
        versions['cann-ops'] = with_date(environment.get('cann_ops'), environment.get('cann_ops_date'))
    for key in BACKEND_PATH_KEYS:
        if environment.get(key):
            versions[key] = environment[key]
    return versions
