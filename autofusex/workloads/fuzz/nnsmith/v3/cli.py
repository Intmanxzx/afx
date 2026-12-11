"""Explicit experimental local-only A/B front door. No uploads or services."""
import argparse
import json
import sys
from .seed import ABSeed
from .distributions import Distribution
from autofusex.contracts.profile import DEFAULT_PROFILE_CODE


def main(argv=None):
    parser = argparse.ArgumentParser(prog='afx fuzz', description='Local seed tools; CPU only')
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('seed', help='encode a self-contained seed without executing')
    create.add_argument('--random-seed', type=int, required=True)
    create.add_argument('--dynamic', action='store_true')
    create.add_argument('--sampling', default='{}', help='JSON SamplingConfig overrides')
    create.add_argument('--distributions', default='{}', help='JSON per-generator policies')
    create.add_argument('--targets', nargs='*', default=[])
    create.add_argument('--max-attempts', type=int, default=100)
    inspect = commands.add_parser('inspect', help='decode seed; no Torch import or execution')
    inspect.add_argument('seed')
    case = commands.add_parser('case', help='encode a bounded seed-only case without execution')
    case.add_argument('seed')
    replay = commands.add_parser('replay', help='rebuild and execute locally; never upload')
    replay.add_argument('seed')
    replay.add_argument('--compile', choices=['none', 'eager', 'inductor'], default='none')
    replay.add_argument('--capture-dynamic-outputs', action='store_true')
    batch = commands.add_parser('batch', help='replay a local seed file sequentially and archive results')
    batch.add_argument('--seeds', required=True, help='one complete A/B seed per line')
    batch.add_argument('--output', required=True, help='new local JSONL archive; never overwritten')
    batch.add_argument('--compile', choices=['none', 'eager', 'inductor'], default='none')
    batch.add_argument('--capture-dynamic-outputs', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.command == 'batch':
            from .batch import read_seeds, records
            from .campaign_archive import save_campaign
            summary = save_campaign(records(read_seeds(args.seeds), compiler=args.compile,
                capture_dynamic_outputs=args.capture_dynamic_outputs), args.output)
            print(json.dumps(summary))
            return int(summary['counts']['passed'] != summary['cases'])
        if args.command == 'seed':
            from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
            sampling = SamplingConfig(**json.loads(args.sampling))
            policies = {k: Distribution.from_dict(v) for k, v in json.loads(args.distributions).items()}
            print(ABSeed.create(args.random_seed, dynamic=args.dynamic, sampling=sampling,
                                profile_code=DEFAULT_PROFILE_CODE, distributions=policies,
                                targets=args.targets, max_attempts=args.max_attempts))
            return 0
        seed = ABSeed.parse(args.seed)
        if args.command == 'case':
            from .case_spec import ABCaseSpec, encode
            print(encode(ABCaseSpec(seed)))
            return 0
        if args.command == 'inspect':
            print(json.dumps(dict(json.loads(seed.payload), dynamic=seed.dynamic), indent=2))
            return 0
        from .runner import replay as run_replay
        result = run_replay(seed, compiler=args.compile,
                            capture_dynamic_outputs=args.capture_dynamic_outputs)
        print(json.dumps(result))
        return 0 if result['status'] == 'passed' else 1
    except (ValueError, TypeError, KeyError, RuntimeError, AssertionError, ImportError, OSError) as exc:
        print(json.dumps({'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc), 'uploaded': False}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
