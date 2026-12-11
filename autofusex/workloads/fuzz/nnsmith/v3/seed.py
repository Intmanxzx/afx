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
from functools import cached_property, lru_cache

from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from .distributions import Distribution
from autofusex.contracts.profile import PROFILE_CODE_PATTERN, LEGACY_PROFILE_CODE

# Explicit selections can contain all 975 overload names (~24 KiB), plus
# per-operator weights. Old seeds retain their exact encodings and hashes.
MAX_PAYLOAD_BYTES = 64 * 1024
COMPACT_DIGITS = 13
LEGACY_COMPACT_DIGITS = 26
COMPACT_ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
COMPACT_LIMIT = 36 ** COMPACT_DIGITS
COMPACT_RE = re.compile(rf'[AB](?P<profile>{PROFILE_CODE_PATTERN})(?P<entropy>[0-9A-Z]{{{COMPACT_DIGITS}}})')
LEGACY_COMPACT_RE = re.compile(rf'[AB][0-9A-Z]{{{LEGACY_COMPACT_DIGITS}}}')
EXTENSION_RE = re.compile(r'[AB](?:0|1?-)[A-Za-z0-9_-]+')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


@lru_cache(maxsize=None)
def _catalog_targets(version):
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import operators
    return frozenset(op.target for op in operators(version))


@dataclass(frozen=True)
class ABSeed:
    dynamic: bool
    payload: str
    _legacy_identity: str | None = field(default=None, compare=False, repr=False)
    profile_code: str = field(default=LEGACY_PROFILE_CODE)

    def __post_init__(self):
        if type(self.dynamic) is not bool or not isinstance(self.payload, str):
            raise ValueError('invalid seed types')
        if len(self.payload.encode()) > MAX_PAYLOAD_BYTES:
            raise ValueError('seed payload too large')
        data = json.loads(self.payload)
        if canonical(data) != self.payload:
            raise ValueError('noncanonical seed payload')
        required = {'protocol', 'catalog', 'random_seed', 'sampling', 'distributions', 'max_attempts', 'targets'}
        if not isinstance(data, dict) or not required <= set(data) or set(data) - required - {'profile_code'}:
            raise ValueError('invalid seed fields')
        if type(data['protocol']) is not int or data['protocol'] != 1 or type(data['catalog']) is not int:
            raise ValueError('unsupported A/B protocol or catalog')
        from .profiles import get_profile
        profile = get_profile(self.profile_code)
        if data.get('profile_code', self.profile_code) != self.profile_code:
            raise ValueError('seed profile code mismatch')
        if profile.catalog_version != data['catalog']:
            raise ValueError('seed profile catalog mismatch')
        limit = 36 ** (LEGACY_COMPACT_DIGITS if self.profile_code == LEGACY_PROFILE_CODE else COMPACT_DIGITS)
        if type(data['random_seed']) is not int or not 0 <= data['random_seed'] < limit:
            raise ValueError('random_seed does not fit the profile seed encoding')
        if type(data['max_attempts']) is not int or not 1 <= data['max_attempts'] <= 10000:
            raise ValueError('invalid deterministic attempt budget')
        config = SamplingConfig(**data['sampling'])
        if asdict(config) != data['sampling']:
            raise ValueError('sampling configuration must be complete')
        targets = data['targets']
        if (not isinstance(targets, list) or any(not isinstance(t, str) for t in targets)
                or targets != sorted(set(targets))
                or (targets and not _catalog_targets(profile.catalog_version).issuperset(targets))):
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
               distributions=None, max_attempts=100, targets=(), profile_code=LEGACY_PROFILE_CODE):
        from .profiles import get_profile
        profile = get_profile(str(profile_code))
        data = dict(protocol=1, catalog=profile.catalog_version, random_seed=random_seed,
                    sampling=asdict(sampling if sampling is not None else SamplingConfig()),
                    distributions={name: policy.to_dict() for name, policy in (distributions or {}).items()},
                    max_attempts=max_attempts, targets=sorted(set(targets)))
        if str(profile_code) != LEGACY_PROFILE_CODE:
            data['profile_code'] = str(profile_code)
        return cls(dynamic, canonical(data), profile_code=str(profile_code))

    @cached_property
    def short(self):
        data = json.loads(self.payload)
        if self.profile_code == LEGACY_PROFILE_CODE and self._is_default(data):
            number = data['random_seed']
            digits = ''
            while number:
                number, digit = divmod(number, 36)
                digits = COMPACT_ALPHABET[digit] + digits
            return ('B' if self.dynamic else 'A') + (digits or '0').zfill(LEGACY_COMPACT_DIGITS)
        if self._is_default(data) and self.profile_code != LEGACY_PROFILE_CODE:
            if data['random_seed'] >= COMPACT_LIMIT:
                raise ValueError('random_seed does not fit compact A/B encoding')
            number = data['random_seed']
            digits = ''
            while number:
                number, digit = divmod(number, 36)
                digits = COMPACT_ALPHABET[digit] + digits
            return ('B' if self.dynamic else 'A') + self.profile_code + (digits or '0').zfill(COMPACT_DIGITS)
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
        if not isinstance(token, str) or len(token) > 3 + (MAX_PAYLOAD_BYTES + 2) // 3 * 4:
            raise ValueError('invalid A/B seed')
        if match := COMPACT_RE.fullmatch(token):
            profile_code = match['profile']
            number = int(match['entropy'], 36)
            if number >= COMPACT_LIMIT:
                raise ValueError('A/B compact seed overflow')
            result = cls.create(number, dynamic=token[0] == 'B', profile_code=profile_code)
            if str(result) != token:
                raise ValueError('noncanonical A/B compact encoding')
            return result
        if LEGACY_COMPACT_RE.fullmatch(token):
            number = int(token[1:], 36)
            result = cls.create(number, dynamic=token[0] == 'B', profile_code=LEGACY_PROFILE_CODE)
            return result
        if not EXTENSION_RE.fullmatch(token):
            raise ValueError('invalid A/B seed')
        encoded = token[2:] if token[1] == '0' else token.split('-', 1)[1]
        try:
            raw = base64.b64decode(encoded + '=' * (-len(encoded) % 4), altchars=b'-_', validate=True)
            # A0/B0 extension tokens are already canonical and must retain
            # their own stream identity. Only the historical dashed forms
            # need an override to preserve their pre-A0 streams.
            legacy = token[0] + '1-' + encoded if token[1] != '0' else None
            payload = raw.decode('utf-8')
            data = json.loads(payload)
            if not isinstance(data, dict):
                raise ValueError('invalid A/B seed fields')
            profile_code = data.get('profile_code', LEGACY_PROFILE_CODE)
            if not isinstance(profile_code, str):
                raise ValueError('invalid A/B profile code')
            result = cls(token[0] == 'B', payload, _legacy_identity=legacy,
                         profile_code=profile_code)
        except (ValueError, TypeError, KeyError, UnicodeError) as exc:
            raise ValueError('invalid A/B seed payload') from exc
        if token not in (result.short, result.identity_token, result.old_short):
            raise ValueError('noncanonical A/B encoding')
        return result

    @staticmethod
    def _is_default(data):
        from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
        return (data['protocol'] == 1 and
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
        material = (self.identity_token + ':' + stream if self.profile_code == LEGACY_PROFILE_CODE
                    else self.identity_token + ':' + self.profile_code + ':' + stream)
        digest = hashlib.sha256(material.encode()).digest()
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
