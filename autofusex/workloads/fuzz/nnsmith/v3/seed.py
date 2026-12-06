"""Self-contained A/B seed codec, independent of legacy integer Seed.

No database or mutable profile lookup is involved. The payload contains all
sampling options and distribution policies. Unknown fields fail closed.
"""
import base64
from dataclasses import asdict, dataclass
import hashlib
import json
import random
import re
from functools import cached_property

from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from .distributions import Distribution

# Explicit selections can contain all 975 overload names (~24 KiB), plus
# per-operator weights. Old seeds retain their exact encodings and hashes.
MAX_PAYLOAD_BYTES = 64 * 1024


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


@dataclass(frozen=True)
class ABSeed:
    dynamic: bool
    payload: str

    def __post_init__(self):
        if type(self.dynamic) is not bool or not isinstance(self.payload, str):
            raise ValueError('invalid seed types')
        if len(self.payload.encode()) > MAX_PAYLOAD_BYTES:
            raise ValueError('seed payload too large')
        data = json.loads(self.payload)
        if canonical(data) != self.payload:
            raise ValueError('noncanonical seed payload')
        if set(data) != {'protocol', 'catalog', 'random_seed', 'sampling', 'distributions', 'max_attempts', 'targets'}:
            raise ValueError('invalid seed fields')
        if type(data['protocol']) is not int or data['protocol'] != 1 or type(data['catalog']) is not int or data['catalog'] != 2:
            raise ValueError('unsupported A/B protocol or catalog')
        if type(data['random_seed']) is not int or not 0 <= data['random_seed'] < 2**64:
            raise ValueError('random_seed must be uint64')
        if type(data['max_attempts']) is not int or not 1 <= data['max_attempts'] <= 10000:
            raise ValueError('invalid deterministic attempt budget')
        config = SamplingConfig(**data['sampling'])
        if asdict(config) != data['sampling']:
            raise ValueError('sampling configuration must be complete')
        from autofusex.workloads.fuzz.nnsmith.operator_metadata import CURRENT_BY_TARGET
        targets = data['targets']
        if not isinstance(targets, list) or any(not isinstance(t, str) for t in targets) or targets != sorted(set(targets)) or any(t not in CURRENT_BY_TARGET for t in targets):
            raise ValueError('invalid target selection')
        if not isinstance(data['distributions'], dict):
            raise ValueError('invalid distributions')
        for name, policy in data['distributions'].items():
            if not re.fullmatch(r'[a-z][a-z0-9_]*', name):
                raise ValueError('invalid generator name')
            if Distribution.from_dict(policy).to_dict() != policy:
                raise ValueError('noncanonical distribution')

    @classmethod
    def create(cls, random_seed, *, dynamic=False, sampling=None,
               distributions=None, max_attempts=100, targets=()):
        data = dict(protocol=1, catalog=2, random_seed=random_seed,
                    sampling=asdict(sampling if sampling is not None else SamplingConfig()),
                    distributions={name: policy.to_dict() for name, policy in (distributions or {}).items()},
                    max_attempts=max_attempts, targets=sorted(set(targets)))
        return cls(dynamic, canonical(data))

    @cached_property
    def short(self):
        payload = base64.urlsafe_b64encode(self.payload.encode()).decode().rstrip('=')
        # 0 is the public A/B spelling.  The protocol version remains in the
        # payload; the digit is deliberately a type marker, not a version.
        return ('B' if self.dynamic else 'A') + '0' + payload

    @cached_property
    def identity_token(self):
        """Stable protocol-1 hash input used by archived IDs and RNGs.

        Keep the A1/B1 identity so seeds emitted before the A0/B0 spelling
        change retain their random streams and case IDs.
        """
        return self.short[0] + '1-' + self.short[2:]

    @cached_property
    def old_short(self):
        """The first public A/B spelling, accepted but never emitted."""
        return self.short[0] + '-' + self.short[2:]

    def __str__(self):
        return self.short

    @classmethod
    def parse(cls, token):
        if isinstance(token, cls):
            return token
        if not isinstance(token, str) or len(token) > 3 + (MAX_PAYLOAD_BYTES + 2) // 3 * 4 or not re.fullmatch(r'(?:[AB]0[A-Za-z0-9_-]+|[AB]1?-[A-Za-z0-9_-]+)', token):
            raise ValueError('invalid A/B seed')
        encoded = token[2:] if token[1] == '0' else token.split('-', 1)[1]
        try:
            raw = base64.b64decode(encoded + '=' * (-len(encoded) % 4), altchars=b'-_', validate=True)
            result = cls(token[0] == 'B', raw.decode('utf-8'))
        except (ValueError, TypeError, KeyError, UnicodeError) as exc:
            raise ValueError('invalid A/B seed payload') from exc
        if token not in (result.short, result.identity_token, result.old_short):
            raise ValueError('noncanonical A/B encoding')
        return result

    def rng(self, stream):
        """Stable per-node/per-parameter stream, never Python hash/global RNG."""
        if not isinstance(stream, str) or not stream:
            raise ValueError('explicit stream name required')
        digest = hashlib.sha256((self.identity_token + ':' + stream).encode()).digest()
        return random.Random(int.from_bytes(digest, 'big'))

    @cached_property
    def _policies(self):
        return tuple((name, Distribution.from_dict(value))
                     for name, value in json.loads(self.payload)['distributions'].items())

    def policy(self, name):
        fallback = Distribution()
        for key, policy in self._policies:
            if key == name:
                return policy
            if key == 'default':
                fallback = policy
        return fallback
