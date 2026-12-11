"""Exclusive, local JSONL campaign archive. Never imports a network client."""
import json
import os
from pathlib import Path


def save_campaign(records, path):
    """Consume completion-order records, retaining seed-only reproduction keys.

    Flush and fsync each row. A final summary is the completion marker; an
    interrupted stream keeps durable rows but must not look complete. Existing
    artifacts are never overwritten. The caller still owns the pool itself.
    """
    path = Path(path)
    counts = {'passed': 0, 'nonfinite': 0, 'failed': 0, 'unavailable': 0}
    seen = set()
    closed = False
    try:
        with path.open('x', encoding='utf-8') as output:
            def write(value):
                output.write(json.dumps(value, allow_nan=False) + chr(10))
                output.flush()
                os.fsync(output.fileno())
            write({'kind': 'header', 'format': 'afx-ab-campaign', 'version': 1,
                   'uploaded': False, 'complete': False})
            for row in records:
                if not isinstance(row, dict) or row.get('status') not in counts:
                    raise ValueError('invalid campaign result status')
                index = row.get('index')
                if type(index) is not int or index < 0 or index in seen:
                    raise ValueError('invalid or duplicate campaign result index')
                from .case_spec import ABCaseSpec
                from .seed import ABSeed
                spec = ABCaseSpec(ABSeed.parse(row['seed']))
                if row.get('case_id') != spec.case_id or row.get('uploaded') is not False:
                    raise ValueError('campaign result identity or locality mismatch')
                write({'kind': 'case', 'result': row})
                seen.add(index)
                counts[row['status']] += 1
            # Indices are submission identities, so a gap is incomplete work.
            if seen != set(range(len(seen))):
                raise ValueError('campaign has missing submission indices')
            close = getattr(records, 'close', None)
            closed = True
            if close is not None:
                close()
            summary = dict(kind='summary', complete=True, uploaded=False,
                           cases=len(seen), counts=counts)
            write(summary)
            return summary
    finally:
        close = getattr(records, 'close', None)
        if close is not None and not closed:
            close()
