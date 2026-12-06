"""Self-contained A/B seed codec, independent of legacy integer Seed.

No database or mutable profile lookup is involved. The payload contains all
sampling options and distribution policies. Unknown fields fail closed.
"""
import base64
from dataclasses import asdict, dataclass, field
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
COMPACT_DIGITS = 26
COMPACT_ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
COMPACT_LIMIT = 36 ** COMPACT_DIGITS
PROTOCOLS = {'A': ('ab-v2', False), 'B': ('ab-v2', True)}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


@dataclass(frozen=True)
class ABSeed:
    dynamic: bool
    payload: str
    _legacy_identity: str | None = field(default=None, compare=False, repr=False)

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
        if type(data['random_seed']) is not int or not 0 <= data['random_seed'] < COMPACT_LIMIT:
            raise ValueError('random_seed must fit the compact Base36 seed')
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
        data = json.loads(self.payload)
        if self._is_default(data):
            number = data['random_seed']
            digits = ''
            while number:
                number, digit = divmod(number, 36)
                digits = COMPACT_ALPHABET[digit] + digits
            return ('B' if self.dynamic else 'A') + (digits or '0').zfill(COMPACT_DIGITS)
        # Non-default policies remain self-contained in the development
        # extension format. They cannot fit in the fixed 160-bit compact form.
        payload = base64.urlsafe_b64encode(self.payload.encode()).decode().rstrip('=')
        return ('B' if self.dynamic else 'A') + '0' + payload

    @cached_property
    def identity_token(self):
        """Stable protocol-1 hash input used by archived IDs and RNGs.

        Extension tokens retain their historical identity. Canonical compact
        tokens change only the transport spelling; the historical A1/B1
        payload identity is retained so changing the token length does not
        silently change graph topology, parameter streams, or replay digests.
        """
        if self._legacy_identity is not None:
            return self._legacy_identity
        payload = base64.urlsafe_b64encode(self.payload.encode()).decode().rstrip('=')
        return ('B1-' if self.dynamic else 'A1-') + payload

    @cached_property
    def old_short(self):
        """The first public dashed A/B spelling, accepted but never emitted."""
        if self._is_compact(json.loads(self.payload)):
            return self.short
        return self.short[0] + '-' + self.short[2:]

    def __str__(self):
        return self.short

    @classmethod
    def parse(cls, token):
        if isinstance(token, cls):
            return token
        if not isinstance(token, str) or len(token) > 3 + (MAX_PAYLOAD_BYTES + 2) // 3 * 4 or not re.fullmatch(r'(?:[AB][0-9A-Z]{26}|[AB]0[A-Za-z0-9_-]+|[AB]1?-[A-Za-z0-9_-]+)', token):
            raise ValueError('invalid A/B seed')
        if len(token) == COMPACT_DIGITS + 1 and token[0] in PROTOCOLS:
            number = int(token[1:], 36)
            if number >= COMPACT_LIMIT:
                raise ValueError('A/B compact seed overflow')
            result = cls.create(number, dynamic=token[0] == 'B')
            if str(result) != token:
                raise ValueError('noncanonical A/B compact encoding')
            return result
        encoded = token[2:] if token[1] == '0' else token.split('-', 1)[1]
        try:
            raw = base64.b64decode(encoded + '=' * (-len(encoded) % 4), altchars=b'-_', validate=True)
            # A0/B0 extension tokens are already canonical and must retain
            # their own stream identity. Only the historical dashed forms
            # need an override to preserve their pre-A0 streams.
            legacy = token[0] + '1-' + encoded if token[1] != '0' else None
            result = cls(token[0] == 'B', raw.decode('utf-8'),
                         _legacy_identity=legacy)
        except (ValueError, TypeError, KeyError, UnicodeError) as exc:
            raise ValueError('invalid A/B seed payload') from exc
        if token not in (result.short, result.identity_token, result.old_short):
            raise ValueError('noncanonical A/B encoding')
        return result

    @staticmethod
    def _is_default(data):
        from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
        return (data['protocol'] == 1 and data['catalog'] == 2 and
                data['sampling'] == asdict(SamplingConfig()) and
                data['distributions'] == {} and data['max_attempts'] == 100 and
                data['targets'] == [])

    @classmethod
    def _is_compact(cls, data):
        return cls._is_default(data)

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
