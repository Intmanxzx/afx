"""Durable component and backend version inventory for the local client.

The runtime probe is intentionally expensive because it verifies importability,
NPU visibility, Triton driver readiness, and the actual Autofuse libraries. Run
it once at client start (or explicitly with ``--refresh``) and serve later CLI
queries from the local manager database.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

CACHE_KEY = "environment_versions"
CACHE_SCHEMA = 1
_METADATA_PACKAGES = (
    ("torch", "torch"),
    ("torch-npu", "torch-npu"),
    ("triton-ascend", "triton-ascend"),
    ("graph-autofusion", "graph-autofusion"),
    ("autofuse", "autofuse"),
    ("autofusex", "autofusex"),
)


def invalidate(home):
    """Drop a cached inventory without requiring an initialized client."""
    home = Path(home).expanduser().resolve()
    path = home / "manager.sqlite"
    if not path.is_file():
        return
    from autofusex.client.store import Store
    with Store(home).connect() as db:
        db.execute("DELETE FROM metadata WHERE key=?", (CACHE_KEY,))


def _manifest_revision(home):
    path = home / "manager.sqlite"
    if not path.is_file():
        return None
    from autofusex.client.store import Store
    with Store(home).connect() as db:
        row = db.execute("SELECT manifest FROM environments WHERE id='local' AND state='ready'").fetchone()
    if row is None:
        return None
    try:
        return json.loads(row["manifest"]).get("revision")
    except (TypeError, ValueError):
        return None


def _file_stamp(path):
    if path is None:
        return None
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return [str(Path(path)), stat.st_size, stat.st_mtime_ns]


def _autofuse_stamps():
    """Cheap filesystem identity for the graph-autofusion runtime."""
    stamps = []
    try:
        spec = importlib.util.find_spec("autofuse")
        package = Path(spec.origin).parent if spec and spec.origin else None
    except (ImportError, ValueError, OSError):
        package = None
    if package:
        stamps.append(_file_stamp(package / "pyautofuse.so"))
        stamps.append(_file_stamp(package / "build-info.json"))
        stamps.append(_file_stamp(package / "libaihac_codegen.so"))
        stamps.append(_file_stamp(package.parent / "lib64/libaihac_codegen.so"))
        stamps.append(_file_stamp(package.parent.parent / "lib64/libaihac_codegen.so"))
        stamps.extend(_file_stamp(parent / "share/info/graph_autofusion/version.info")
                      for parent in package.parents)
    root = os.environ.get("ASCEND_HOME_PATH")
    if root:
        root = Path(root)
        stamps.extend((
            _file_stamp(root / "share/info/graph_autofusion/version.info"),
            _file_stamp(root / "compiler/version.info"),
            _file_stamp(root / "lib64/libaihac_codegen.so"),
            _file_stamp(root / "lib/libaihac_codegen.so"),
        ))
    for directory in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if directory:
            stamps.append(_file_stamp(Path(directory) / "libaihac_codegen.so"))
    return [value for value in stamps if value is not None]


def _cache_key(home):
    """Cheap change detector used before serving a persisted snapshot."""
    versions = {}
    for key, distribution in _METADATA_PACKAGES:
        try:
            versions[key] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = None
    value = {
        "schema": CACHE_SCHEMA,
        "home": str(home),
        "python": sys.executable,
        "environment_revision": _manifest_revision(home),
        "metadata": versions,
        "autofuse": _autofuse_stamps(),
        "cann": os.environ.get("ASCEND_HOME_PATH"),
        "library_path": os.environ.get("LD_LIBRARY_PATH"),
        "python_path": os.environ.get("PYTHONPATH"),
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _runtime(home):
    """Read runtime facts and accepted backend identities.

    Kept as a small seam so tests can exercise caching without importing NPU
    packages or starting probe subprocesses.
    """
    from autofusex.client.platform_transport import installed_packages
    from autofusex.execution.environment import collect_versions
    environment = collect_versions(home)
    return environment, installed_packages(environment)


def _component(version, usable, *, sha256=None, reason=None):
    return {"version": version, "usable": bool(usable),
            "sha256": sha256, "reason": reason}


def _components(environment, backends):
    from autofusex.execution.environment import autofuse_mlir_sha256
    eager = backends.get("eager-npu") or {}
    triton = backends.get("triton-npu") or {}
    autofuse = backends.get("af-mlir") or {}
    torch_npu = environment.get("torch_npu")
    triton_version = environment.get("triton")
    cann = environment.get("cann")
    graph_version = environment.get("graph_autofusion")
    graph_sha = autofuse_mlir_sha256(environment)
    return {
        "python": _component(environment.get("python"), bool(environment.get("python"))),
        "autofusex": _component(environment.get("package_version"), bool(environment.get("package_version"))),
        "torch": _component(environment.get("torch"), bool(environment.get("torch"))),
        "torch-npu": _component(
            torch_npu, bool(eager),
            reason=None if eager else ("not installed" if not torch_npu else "runtime probe failed")),
        "triton-ascend": _component(
            triton_version, bool(triton),
            reason=None if triton else ("not installed" if not triton_version else "runtime probe failed")),
        "cann": _component(cann, bool(cann),
                           reason=None if cann else "version.info or ASCEND_HOME_PATH unavailable"),
        "graph-autofusion": _component(
            graph_version, bool(autofuse),
            sha256=autofuse.get("sha256") or graph_sha,
            reason=None if autofuse else (
                "version.info unavailable" if not graph_version else "runtime libraries or probe unavailable")),
    }


def _build(home):
    started = time.monotonic()
    environment, backends = _runtime(home)
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return {
        "schema_version": CACHE_SCHEMA,
        "environment": environment,
        "components": _components(environment, backends),
        "backends": backends,
        "probed_at": now,
        "probe_duration_ms": round((time.monotonic() - started) * 1000),
    }


def refresh(home):
    """Run the full probe, persist it when the client home exists, and return it."""
    # ``--data-dir`` is optional on the public CLI. Resolve an omitted value
    # through the same remembered/default-home policy used by other commands.
    if home is None:
        from autofusex.client.paths import data_home
        home = data_home()
    home = Path(home).expanduser().resolve()
    value = _build(home)
    value["cache_key"] = _cache_key(home)
    if home.is_dir():
        from autofusex.client.store import Store
        Store(home).put(CACHE_KEY, value)
    return dict(value, cached=False)


def inventory(home, *, refresh_cache=False):
    """Return the current component inventory, normally from the startup cache."""
    if home is None:
        from autofusex.client.paths import data_home
        home = data_home()
    home = Path(home).expanduser().resolve()
    if not refresh_cache and home.is_dir():
        from autofusex.client.store import Store
        cached = Store(home).get(CACHE_KEY)
        if (isinstance(cached, dict) and cached.get("schema_version") == CACHE_SCHEMA
                and cached.get("cache_key") == _cache_key(home)):
            return dict(cached, cached=True)
    return refresh(home)
