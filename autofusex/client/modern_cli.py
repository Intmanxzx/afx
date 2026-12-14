"""Small user-facing command facade over the managed daemon.

The legacy management tree remains available for compatibility; this module
owns the intentionally small ``afx init/start/status/stop/replay`` surface.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from autofusex.contracts.configuration import canonical
from autofusex.client.configuration import validate
from autofusex.client.paths import data_home


def _home(args):
    return data_home(getattr(args, "data_dir", None))


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    from autofusex.client.artifacts import atomic
    atomic(path, value)


def _default_task():
    return validate({
        "schema_version": 1, "kind": "fuzz_task",
        "name": "local-default", "environment": "local",
        "workload": {"mode": "generate"},
    })


def _autofuse_path():
    try:
        import importlib.util
        spec = importlib.util.find_spec("autofuse")
        return str(Path(spec.origin).resolve()) if spec and spec.origin else None
    except (ImportError, ValueError, OSError):
        return None


def _legacy(argv):
    from autofusex.client.cli import parser, _run
    return _run(parser().parse_args(argv))


def parser():
    from importlib.metadata import PackageNotFoundError, version
    try:
        release = version("autofusex")
    except PackageNotFoundError:
        release = "unknown"
    root = argparse.ArgumentParser(prog="afx", description="AutofuseX client")
    root.add_argument("-v", "--version", action="version", version=f"%(prog)s {release}")
    root.add_argument("--data-dir", dest="data_dir")
    root.add_argument("--format", action="store_true", help="pretty-print JSON output")

    def format_option(parent):
        parent.add_argument("--format", action="store_true", default=argparse.SUPPRESS,
                            help="pretty-print JSON output")

    sub = root.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="initialize local or managed client")
    format_option(init)
    init.add_argument("--endpoint", default="https://autofuse.online")
    init.add_argument("--token", default=None)
    init.add_argument("--local", action="store_true")
    init.add_argument("--device", action="append", default=None, help="NPU device (repeatable, e.g. npu:0)")
    for name in ("start", "status", "stop", "restart"):
        child = sub.add_parser(name, help={"start": "start the configured client", "status": "show client status",
                                   "stop": "stop the client", "restart": "restart after environment/package changes"}[name])
        format_option(child)

        if name in {'start','restart'}:
            child.add_argument('--dump', action='store_true', default=None, help='enable compiler debug dumps for this session (default: off)')

    cfg = sub.add_parser("config")
    format_option(cfg)
    cfg.add_argument("action", choices=("show", "edit", "reset", "validate", "export"), nargs="?", default="show")
    cfg.add_argument("file", nargs="?")
    replay = sub.add_parser("replay")
    format_option(replay)
    replay.add_argument("seeds", nargs="*")
    replay.add_argument('--dump', action='store_true', help='enable compiler debug dumps for this replay (default: off)')
    from autofusex.execution.backends import BACKEND_NAMES
    replay.add_argument('--backend', dest='backends', action='append', choices=BACKEND_NAMES)
    replay.add_argument('--database')
    replay.add_argument('--no-upload', action='store_true')
    replay.add_argument('--device')
    replay.add_argument('--static-only', action='store_true')
    replay.add_argument('--perf', dest='performance', action='store_true', default=None)
    replay.add_argument('--wait', action='store_true')
    replay.add_argument('--timeout', type=float, default=120)
    replay.add_argument('--request-id', help='query an existing request instead of submitting seeds')
    env = sub.add_parser("env")
    format_option(env)
    env.add_argument("action", choices=("list", "status", "inspect", "versions", "prepare", "apply", "replace-local"))
    env.add_argument("value", nargs="?", help="For replace-local: FILE, - for stdin, or omit to capture the current environment.")
    env.add_argument("--refresh", action="store_true", help="rerun environment probes instead of reading the cached inventory")
    return root


def run(argv=None):
    return _run(parser().parse_args(argv))


def _run(args):
    if args.command == "env" and args.action == "versions":
        if args.value is not None:
            raise ValueError("env versions takes no positional arguments")
        from autofusex.client.environment_versions import inventory
        return inventory(args.data_dir, refresh_cache=args.refresh)

    home = _home(args)
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.command == "init":
        if (home / "client.json").exists():
            raise ValueError("client already initialized; use its existing configuration")
        managed = bool(args.token) and not args.local
        # Preserve existing identities; each newly initialized directory is distinct.
        if not (home / "config.json").exists():
            import uuid
            _write(home / "config.json", dict(version=1, source_id=str(uuid.uuid4()),
                                               cpu_workers=1, resource_policy="auto"))
        if args.token and not args.endpoint:
            raise ValueError("--token requires --endpoint")
        # These are implementation details. Keep stable defaults in the
        # persisted configuration so the normal CLI never asks users for
        # database paths or polling knobs.
        results = (home / "results" / "results.sqlite").expanduser()
        from autofusex.client.paths import sync_directory
        state = sync_directory(home) / "platform-sync.sqlite"
        client = {"version": 1, "mode": "managed" if managed else "local"}
        if args.device:
            if any(d != "all" and not __import__('re').fullmatch(r"npu:[0-9]+", d) for d in args.device):
                raise ValueError("--device must be npu:<number>")
            client["devices"] = list(dict.fromkeys(args.device))
        if managed:
            client.update(endpoint=args.endpoint, token=args.token)
        elif args.endpoint:
            client["endpoint"] = args.endpoint
        client["platform"] = {"results": str(results), "state": str(state),
                                  "retest": True, "interval": 30.0}
        _write(home / "client.json", client)
        if not (home / "task.json").exists():
            task = _default_task()
            if not managed:
                task['results']['upload'] = False
            _write(home / "task.json", task)
        if client.get("devices"):
            task = json.loads((home / "task.json").read_text())
            task.setdefault("execution", {})["devices"] = client["devices"]
            _write(home / "task.json", task)
        return {"mode": client["mode"], "home": str(home), "task": str(home / "task.json"),
                **({"devices": client["devices"]} if "devices" in client else {})}
    if args.command == "config":
        client_path=home/'client.json'
        client=json.loads(client_path.read_text()) if client_path.exists() else {}
        from autofusex.contracts.configuration import parse, MAX_BYTES
        from autofusex.client.configuration import load
        spec = None
        if args.action in {'edit', 'validate'}:
            if not args.file:
                raise ValueError('config edit/validate requires a JSON/YAML file or -')
            if args.file == '-':
                import sys
                spec = validate(parse(sys.stdin.read(MAX_BYTES + 1)))
            else:
                spec = load(args.file)
            if spec['kind'] != 'fuzz_task':
                raise ValueError('config requires a task configuration')
            if client.get('mode') == 'managed':
                if spec['workload']['mode'] != 'generate':
                    raise ValueError('managed task profile must describe generation')
            elif spec['results']['upload']:
                raise ValueError('local mode cannot upload results')
            if args.action == 'validate':
                return spec
        elif args.file:
            raise ValueError('show/reset/export do not accept a file')
        if client.get('mode')=='managed':
            from autofusex.client.platform_transport import API
            api=API(client['endpoint'],client['token'])
            if args.action in {'show', 'export'}:
                result = api.call('GET', '/api/config/me')
            else:
                result = api.call('POST', '/api/config/me', {'config': spec})
            return result['config'] if args.action == 'export' else result
        task = home / "task.json"
        if args.action == "reset":
            spec = _default_task()
            spec['results']['upload'] = False
            _write(task, spec)
        elif args.action == "edit":
            if not args.file:
                raise ValueError("config edit requires a JSON/YAML file path")
            from autofusex.client.configuration import load
            _write(task, spec)
        elif not task.exists():
            spec = _default_task()
            spec['results']['upload'] = False
            return spec if args.action == 'export' else {'config': spec, 'source': 'local'}
        spec = load(task)
        return spec if args.action == 'export' else {'config': spec, 'source': 'local'}
    if args.command == "start":
        if not (home / "client.json").exists():
            raise ValueError("run afx init first")
        client_path = home / "client.json"
        client = json.loads(client_path.read_text())
        if client['mode'] == 'managed':
            from autofusex.client.platform_transport import API
            from autofusex.client.artifacts import atomic
            effective = API(client['endpoint'], client['token']).call('GET','/api/config/me')
            config = effective['config']
            atomic(home/'task.json', config)
        # Probe once per start generation, before the daemon can claim retests.
        from autofusex.client.environment_versions import refresh
        refresh(home)
        _legacy(["daemon", "start", "--data-dir", str(home)])
        from autofusex.client.daemon import request
        return request(home, {"action": "start_session", "dump": args.dump})
    if args.command == "status":
        result = _legacy(["daemon", "status", "--data-dir", str(home)])
        client = json.loads((home / "client.json").read_text()) if (home / "client.json").exists() else {}
        from autofusex.client.environment_versions import inventory
        snapshot = inventory(home)
        env = snapshot.get("environment") or {}
        result["environment"] = {"cann_version": env.get("cann"),
                                     "pyautofuse_sha256": env.get("autofuse_binary"),
                                     "autofuse_path": _autofuse_path(),
                                     "components": snapshot.get("components", {}),
                                     "probed_at": snapshot.get("probed_at"),
                                     "cached": snapshot.get("cached", False)}
        result["platform_client"] = client.get("platform", {})
        marker = home / "platform-client.json"
        if marker.exists():
            try: result["platform_client"].update(json.loads(marker.read_text()))
            except (OSError, ValueError): pass
        return result
    if args.command == "stop":
        from autofusex.client.daemon import request
        return request(home, {"action": "stop_session"})
    if args.command == "restart":
        if not (home / "client.json").exists():
            raise ValueError("run afx init first")
        from autofusex.client.daemon import request
        request(home, {"action": "stop_session"})
        # Stop the supervisor as well so a restarted execution process cannot
        # retain modules loaded from the previous CANN installation.
        _legacy(["daemon", "stop", "--data-dir", str(home)])
        return run(["--data-dir", str(home), "start", *(["--dump"] if args.dump else [])])
    if args.command == "replay":
        import math
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        if not args.request_id and not args.seeds:
            raise ValueError("replay requires explicit seeds")
        _legacy(["daemon", "start", "--data-dir", str(home)])
        from autofusex.client.daemon import request
        if args.request_id:
            if args.seeds:
                raise ValueError('--request-id cannot be combined with seeds')
            result = request(home, {'action': 'replay_status', 'request_id': args.request_id})
        else:
            result = request(home, {"action": "replay", "seeds": args.seeds,
                **{k: getattr(args, k) for k in ('dump', 'backends', 'database', 'no_upload', 'device', 'static_only', 'performance')}})
        if args.wait:
            import time
            deadline = time.monotonic() + args.timeout
            while any(s not in {'completed', 'cancelled', 'interrupted'} for s in result['states']):
                if time.monotonic() >= deadline:
                    result['wait_timed_out'] = True
                    break
                time.sleep(.25)
                result = request(home, {'action': 'replay_status', 'request_id': result['request_id']})
        return result
    if args.command == "env":
        if args.action == 'replace-local':
            command = ['environment', 'replace-local']
            if args.value is not None:
                command.append(args.value)
            return _legacy([*command, '--data-dir', str(home)])
        mapping = {"inspect": ["environment", "inspect"], "list": ["environment", "list"], "status": ["environment", "status", args.value or "local"],
                   "prepare": ["environment", "plan", args.value or "-"], "apply": ["environment", "apply", args.value or ""]}
        return _legacy([*mapping[args.action], "--data-dir", str(home)])
    raise ValueError("unsupported command")


def main(argv=None):
    try:
        args = parser().parse_args(argv)
        result = _run(args)
        if args.command == 'config' and args.action == 'export':
            value = result
        elif args.command == 'env' and args.action == 'versions':
            value = {"schema_version": 1, "ok": True, "data": result["backends"],
                     "components": result["components"], "probed_at": result["probed_at"],
                     "cached": result.get("cached", False),
                     "probe_duration_ms": result.get("probe_duration_ms")}
        else:
            value = {"schema_version": 1, "ok": True, "data": result}
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        if args.format:
            text = json.dumps(value, indent=2, ensure_ascii=False)
        print(text)
        return 0
    except Exception as exc:
        value = {"schema_version": 1, "ok": False,
                 "error": {"code": type(exc).__name__, "message": str(exc)[:400]}}
        print(json.dumps(value, indent=2, ensure_ascii=False) if 'args' in locals() and args.format
              else canonical(value))
        return 2
