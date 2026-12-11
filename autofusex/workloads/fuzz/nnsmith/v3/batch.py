"""Sequential local seed-file replay; no platform or pool lifecycle required."""
from pathlib import Path
from .seed import ABSeed, MAX_PAYLOAD_BYTES
from .case_spec import ABCaseSpec


def read_seeds(path):
    # Bound each read before decoding; do not materialize a whole campaign.
    limit = 3 + (MAX_PAYLOAD_BYTES + 2) // 3 * 4
    with Path(path).open('r', encoding='ascii') as source:
        for number in range(2**63):
            line = source.readline(limit + 3)
            if not line:
                break
            if len(line) > limit + 1:
                raise ValueError(f'seed line {number + 1} exceeds limit')
            token = line.strip()
            if not token:
                raise ValueError(f'empty seed line {number + 1}')
            yield ABSeed.parse(token)


def records(seeds, *, compiler='none', capture_dynamic_outputs=False):
    from .runner import replay
    try:
        for index, seed in enumerate(seeds):
            spec = ABCaseSpec(ABSeed.parse(seed))
            row = dict(index=index, case_id=spec.case_id, seed=str(spec.seed), uploaded=False)
            try:
                result = replay(spec.seed, compiler=compiler,
                                capture_dynamic_outputs=capture_dynamic_outputs)
                row.update(status=result['status'], result=result)
            except Exception as exc:
                row.update(status='failed', error_type=type(exc).__name__, error=str(exc))
            yield row
    finally:
        close = getattr(seeds, 'close', None)
        if close is not None:
            close()
