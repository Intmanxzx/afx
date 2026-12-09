"""Immutable profile snapshots for the A/B generator."""
from dataclasses import dataclass, field
import hashlib
import json
from types import MappingProxyType

from autofusex.workloads.fuzz.nnsmith.operator_metadata import operators
from .distributions import Distribution
from autofusex.contracts.profile import (DEFAULT_PROFILE_CODE, LEGACY_PROFILE_CODE,
                                         validate_profile_code)

COMMON_DTYPE_WEIGHTS = MappingProxyType({
    'float16': 30, 'bfloat16': 25, 'float32': 30, 'float64': 5,
    'complex64': 3, 'complex128': 1, 'uint8': 2, 'int8': 2,
    'int16': 1, 'int32': 3, 'int64': 3, 'bool': 1,
})

@dataclass(frozen=True)
class Profile:
    code: str
    profile_id: str
    version: int
    min_client_version: str
    catalog_version: int
    category_weights: dict
    excluded_targets: tuple = ()
    dtype_weights: dict = field(default_factory=lambda: dict(COMMON_DTYPE_WEIGHTS))
    production_enabled: bool = False

    def __post_init__(self):
        validate_profile_code(self.code)
        if self.version < 0 or self.catalog_version < 1:
            raise ValueError('invalid profile version')
        object.__setattr__(self, 'category_weights', MappingProxyType(dict(self.category_weights)))
        object.__setattr__(self, 'dtype_weights', MappingProxyType(dict(self.dtype_weights)))
        object.__setattr__(self, 'excluded_targets', tuple(self.excluded_targets))
        if not self.category_weights or any(type(w) is not int or w <= 0 for w in self.category_weights.values()):
            raise ValueError('profile category weights must be positive integers')
        if any(type(w) is not int or w <= 0 for w in self.dtype_weights.values()):
            raise ValueError('profile dtype weights must be positive integers')

    @property
    def digest(self):
        data = {'profile_code': self.code, 'profile_id': self.profile_id,
                'profile_version': self.version,
                'min_client_version': self.min_client_version,
                'catalog_version': self.catalog_version,
                'category_weights': dict(self.category_weights),
                'excluded_targets': list(self.excluded_targets),
                'dtype_weights': dict(self.dtype_weights)}
        return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    def candidates(self):
        excluded = set(self.excluded_targets)
        return tuple(op for op in operators(self.catalog_version)
                     if op.target not in excluded and self.category_weights.get(op.category, 0) > 0)

    def choose_dtype(self, seed, stream, candidates):
        """Choose from a family-provided legal dtype domain."""
        legal = tuple(dict.fromkeys(candidates))
        if not legal:
            raise ValueError('empty legal dtype domain')
        weights = tuple(self.dtype_weights.get(str(dtype), 0) for dtype in legal)
        if not any(weights):
            raise ValueError('profile has no weight for legal dtype domain')
        return Distribution('categorical', weights=weights).choose(seed.rng(stream), legal)

    def choose_target(self, seed, stream, targets=None, *, explicit=False):
        """Choose category by weight, then logical name and target uniformly."""
        candidates = tuple(targets or self.candidates())
        if not candidates:
            raise ValueError('profile has no eligible operator targets')
        if self.code == LEGACY_PROFILE_CODE or explicit:
            return seed.policy('operator').choose(seed.rng(stream), candidates,
                                                  boundaries=(candidates[0], candidates[-1])).target
        by_category = {}
        for op in candidates:
            by_category.setdefault(op.category, []).append(op)
        categories = tuple(sorted(by_category))
        cat_weights = tuple(self.category_weights[c] for c in categories)
        category = Distribution('categorical', weights=cat_weights).choose(
            seed.rng(stream + '/category'), categories)
        by_name = {}
        for op in by_category[category]:
            by_name.setdefault(op.display_name, []).append(op)
        names = tuple(sorted(by_name))
        name = seed.rng(stream + '/display_name').choice(names)
        return seed.rng(stream + '/overload').choice(tuple(sorted(by_name[name], key=lambda op: op.target))).target

    def to_dict(self):
        return {'profile_code': self.code, 'profile_id': self.profile_id,
                'profile_version': self.version, 'min_client_version': self.min_client_version,
                'catalog_version': self.catalog_version,
                'production_enabled': self.production_enabled,
                'category_weights': dict(self.category_weights),
                'excluded_targets': list(self.excluded_targets),
                'dtype_weights': dict(self.dtype_weights), 'profile_digest': self.digest}

_ALL = {category: 1 for category in sorted({op.category for op in operators(2)})}
_COMMON = {
    'Elementwise': 18, 'MatMul': 18, 'Reduce': 12, 'Norm': 12,
    'View': 9, 'Reshape': 8, 'Transpose': 7, 'Gather': 6,
    'Scatter': 4, 'Concat': 3, 'Split': 3, 'Broadcast': 3, 'Cast': 3,
}
PROFILES = MappingProxyType({
    LEGACY_PROFILE_CODE: Profile(LEGACY_PROFILE_CODE, 'legacy-uniform', 0, '0.0.0', 2, _ALL, production_enabled=True),
    DEFAULT_PROFILE_CODE: Profile(DEFAULT_PROFILE_CODE, 'ab-common', 1, '0.10.0', 2, _COMMON),
})

def get_profile(code):
    try:
        return PROFILES[code]
    except KeyError as exc:
        raise ValueError('unsupported A/B profile code: ' + str(code)) from exc


def client_capabilities():
    """The replay capabilities advertised by this catalog/profile build."""
    return {
        'client_version': '0.10.0',
        'protocols': {'EF': 1, 'AB': 1},
        'profiles': {
            code: {'version': get_profile(code).version, 'digest': get_profile(code).digest}
            for code in PROFILES
        },
    }
