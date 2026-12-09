"""Independent stdlib-only front door for fuzz use cases."""
import argparse
import importlib.metadata
import json
import platform
import sqlite3
import sys
from pathlib import Path

from autofusex.client.paths import data_home, setup, load_config, identity_status
from autofusex.execution.resources import resource_inventory, budget_warnings
from autofusex.execution.backends import BACKEND_NAMES


def doctor(home):
    versions = {}
    for name in ("torch", "torch-npu", "nnsmith", "triton-ascend"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    inventory = resource_inventory(data_home(home))
    config = load_config(home)
    return {"resources": inventory,
            "configuration": "configured" if config else "not_configured",
            "identity": identity_status(config or {}),
            "budget_warnings": budget_warnings(config or {}, inventory),
            "python": platform.python_version(), "platform": platform.platform(),
            "sqlite": sqlite3.sqlite_version, "home": str(data_home(home)),
            "packages": versions, "device_probe": "not_run", "split_execution": "unverified",
            "generation": "Single NNSmith ATen E/F protocol; pinned source/Z3/catalog; generation and CPU skips are excluded"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # A/B is an implementation/protocol detail, not a user-facing mode.
    # Keep the v3 command set at the normal fuzz command level.
    if argv and argv[0] == 'ab':
        # Temporary compatibility for scripts written during the experimental
        # rollout; new help and documentation use the flat form below.
        argv = argv[1:]
    if argv and argv[0] == 'replay' and len(argv) > 1:
        from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
        try:
            ABSeed.parse(argv[1])
        except (TypeError, ValueError):
            # Keep the historical E/F path on the regular parser. The top-level
            # targeted replay entry is `afx replay`; `afx fuzz replay` is A/B-only.
            pass
        else:
            from autofusex.workloads.fuzz.nnsmith.v3.cli import main as ab_main
            return ab_main(['replay', *argv[1:]])
    if argv and (argv[0] in {'inspect', 'case', 'batch'} or
                 (argv[0] == 'seed' and '--random-seed' in argv)):
        from autofusex.workloads.fuzz.nnsmith.v3.cli import main as ab_main
        command = 'seed' if argv[0] == 'seed' else argv[0]
        return ab_main([command, *argv[1:]])
    from autofusex.workloads.fuzz.help import ScenarioParser
    parser = ScenarioParser(prog="afx fuzz")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=argparse.ArgumentParser)
    maintenance = sub
    seed = maintenance.add_parser("seed", help="preview a frozen E/F seed without execution")
    seed.add_argument("token")
    seed.add_argument("--show-spec", action="store_true")
    compare = maintenance.add_parser("diagnose", help="compare two opt-in generation traces")
    compare.add_argument("expected")
    compare.add_argument("actual")
    for child, command in [(seed, 'seed'), (compare, 'diagnose')]:
        child.set_defaults(command=command)
    from autofusex.workloads.fuzz.scheduling.cli import register
    register(sub, maintenance)
    args = parser.parse_args(argv)
    try:
        if args.command in {"run", "status", "stop", "resume"}:
            from autofusex.workloads.fuzz.scheduling.cli import dispatch
            result = dispatch(args)
        elif args.command == "seed":
            from autofusex.workloads.fuzz.generation import materialize, content_manifest, workload_id
            import time
            generation_start=time.perf_counter_ns()
            bundle = materialize(args.token)
            generation_ns=time.perf_counter_ns()-generation_start
            result = {"seed": bundle.spec.seed.short, "seed_numeric": str(bundle.spec.seed), "workload_id": workload_id(bundle),
                      "preview": True, "shape_count": len(bundle.spec.shape_samples)}
            if args.show_spec:
                result["manifest"] = content_manifest(bundle)
        elif args.command == "diagnose":
            from pathlib import Path
            from autofusex.workloads.fuzz.diagnostics import first_divergence
            result = first_divergence(json.loads(Path(args.expected).read_text()),
                                      json.loads(Path(args.actual).read_text()))
            print(json.dumps(result, indent=2))
            return 1 if result else 0
        else:
            parser.error(f"{args.command} is not implemented yet; no service was started")
        print(json.dumps(result, indent=2))
        return 0
    except KeyboardInterrupt:
        print("Interrupted; active managed worker cleanup attempted. Resume interrupted tasks explicitly.", file=sys.stderr)
        return 130
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
