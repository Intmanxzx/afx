"""Immutable profile snapshots for the A/B generator."""
from dataclasses import dataclass
import hashlib
from importlib.resources import files
import json
import re
from types import MappingProxyType

from autofusex.workloads.fuzz.nnsmith.operator_metadata import operators
from .distributions import Distribution
from autofusex.contracts.profile import (DEFAULT_PROFILE_CODE, LEGACY_PROFILE_CODE,
                                         installed_client_version, validate_profile_code)

@dataclass(frozen=True)
class Profile:
    code: str
    profile_id: str
    version: int
    min_client_version: str
    catalog_version: int
    category_weights: dict
    dtype_weights: dict
    excluded_targets: tuple = ()
    production_enabled: bool = False

    def __post_init__(self):
        validate_profile_code(self.code)
        if (type(self.version) is not int or self.version < 0
                or type(self.catalog_version) is not int or self.catalog_version < 1):
            raise ValueError('invalid profile version')
        if type(self.production_enabled) is not bool:
            raise ValueError('production_enabled must be boolean')
        object.__setattr__(self, 'category_weights', MappingProxyType(dict(self.category_weights)))
        object.__setattr__(self, 'dtype_weights', MappingProxyType(dict(self.dtype_weights)))
        object.__setattr__(self, 'excluded_targets', tuple(self.excluded_targets))
        if (any(type(w) is not int or w < 0 for w in self.category_weights.values())
                or not any(self.category_weights.values())):
            raise ValueError('profile category weights must be nonnegative integers with at least one positive weight')
        if not self.dtype_weights or any(type(w) is not int or w <= 0 for w in self.dtype_weights.values()):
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


def _category_weights(config):
    """Strip optional logical-name counts from keys before digesting or sampling."""
    categories = {}
    counts = None
    for label, weight in config['category_weights'].items():
        match = re.fullmatch(r'(.+)\(([0-9]+)\)', label)
        category = match[1] if match else label
        if category in categories:
            raise ValueError('duplicate profile category: ' + category)
        if match:
            if counts is None:
                counts = {}
                excluded = set(config.get('excluded_targets', ()))
                for op in operators(config['catalog_version']):
                    if op.target not in excluded:
                        counts.setdefault(op.category, set()).add(op.display_name)
            count = len(counts.get(category, ()))
            if count != int(match[2]):
                raise ValueError(f'{label}: expected {category}({count}) after target exclusions')
        categories[category] = weight
    return categories


def _load_profiles(directory):
    profiles = {}
    for resource in sorted(directory.iterdir(), key=lambda entry: entry.name):
        if not resource.is_file() or not resource.name.endswith('.json'):
            continue
        try:
            config = json.loads(resource.read_text(encoding='utf-8'))
            config['category_weights'] = _category_weights(config)
            profile = Profile(code=config.pop('profile_code'), version=config.pop('profile_version'), **config)
            if resource.name != profile.code + '.json':
                raise ValueError('filename must match profile_code')
            if not profile.candidates():
                raise ValueError('profile has no eligible targets')
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'invalid bundled profile {resource.name}: {exc}') from exc
        profiles[profile.code] = profile
    missing = {LEGACY_PROFILE_CODE, DEFAULT_PROFILE_CODE} - profiles.keys()
    if missing:
        raise ValueError('missing bundled profiles: ' + ', '.join(sorted(missing)))
    return MappingProxyType(profiles)


PROFILES = _load_profiles(files(__package__).joinpath('profiles'))

def get_profile(code):
    try:
        return PROFILES[code]
    except KeyError as exc:
        raise ValueError('unsupported A/B profile code: ' + str(code)) from exc


def client_capabilities():
    """The replay capabilities advertised by this catalog/profile build."""
    return {
        'client_version': installed_client_version(),
        'protocols': {'EF': 1, 'AB': 1},
        'profiles': {
            code: {'version': get_profile(code).version, 'digest': get_profile(code).digest}
            for code in PROFILES
        },
    }
