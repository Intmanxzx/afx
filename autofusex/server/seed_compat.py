"""Server-side seed/profile compatibility checks.

This module is deliberately independent of execution.  Claim and execution
handlers can use the same decision and return a structured, non-backend error.
"""
from dataclasses import dataclass
import re

from autofusex.contracts.profile import PROFILE_CODE_RE
from autofusex.workloads.fuzz.contracts import EF_SEED_RE


@dataclass(frozen=True)
class SeedRequirement:
    protocol: str
    shape_mode: str | None = None
    profile_code: str | None = None
    profile_version: int | None = None
    profile_digest: str | None = None
    min_client_version: str | None = None


def client_capabilities() -> dict:
    """Capabilities emitted by the current AFX client.

    Keep this small and protocol-focused.  It is intentionally not a backend
    capability/allowlist: the server only uses it to decide whether a seed can
    be replayed by this client.
    """
    from autofusex.workloads.fuzz.nnsmith.v3.profiles import client_capabilities as snapshot
    return snapshot()


def normalize_capabilities(value) -> dict:
    """Validate the small JSON capability contract; absent means legacy client."""
    if value is None:
        # Pre-profile clients never sent this field.  They remain able to
        # replay the established E/F protocol, but must not receive A/B work.
        return {'client_version': '0.0.0', 'protocols': {'EF': 1}, 'profiles': {}}
    if not isinstance(value, dict):
        raise ValueError('seed_capabilities must be an object')
    protocols = value.get('protocols', {})
    profiles = value.get('profiles', {})
    version = value.get('client_version', '0.0.0')
    if not isinstance(protocols, dict) or not isinstance(profiles, dict) or not isinstance(version, str):
        raise ValueError('invalid seed capabilities')
    if len(protocols) > 8 or len(profiles) > 64 or len(version) > 64:
        raise ValueError('seed capabilities are too large')
    if any(not isinstance(k, str) or not isinstance(v, int) or v < 0 for k, v in protocols.items()):
        raise ValueError('invalid seed protocol capabilities')
    clean_profiles = {}
    for code, info in profiles.items():
        if not isinstance(code, str) or not PROFILE_CODE_RE.fullmatch(code) or not isinstance(info, dict):
            raise ValueError('invalid seed profile capabilities')
        pv, digest = info.get('version'), info.get('digest')
        if not isinstance(pv, int) or pv < 0 or not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError('invalid seed profile capabilities')
        clean_profiles[code] = {'version': pv, 'digest': digest}
    return {'client_version': version, 'protocols': dict(protocols), 'profiles': clean_profiles}

def classify_seed(token: str) -> SeedRequirement:
    if not isinstance(token, str):
        raise ValueError('invalid seed format')
    if EF_SEED_RE.fullmatch(token):
        return SeedRequirement('EF', 'dynamic' if token[0] == 'F' else 'static')

    from autofusex.workloads.fuzz.nnsmith.v3.profiles import get_profile
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed, COMPACT_RE, LEGACY_COMPACT_RE
    shape_mode = 'dynamic' if token.startswith('B') else 'static'
    if match := COMPACT_RE.fullmatch(token):
        # Keep the actionable unknown-profile error for compact seeds.
        code = match['profile']
        try:
            get_profile(code)
        except ValueError:
            return SeedRequirement('AB', shape_mode, code, -1)

    seed = ABSeed.parse(token)
    profile = get_profile(seed.profile_code)
    if LEGACY_COMPACT_RE.fullmatch(token):
        # Legacy compact seeds predate the profile digest handshake.
        return SeedRequirement('AB', shape_mode, profile.code, profile.version)
    return SeedRequirement('AB', shape_mode, profile.code,
                           profile.version, profile.digest, profile.min_client_version)


def meets_minimum_client_version(actual, minimum):
    def release(value):
        # Published releases and local test wheels (e.g. 0.14.0+git.abc).
        if not isinstance(value, str) or not re.fullmatch(r'[0-9]+(?:\.[0-9]+){2}(?:\+[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*)?', value):
            return None
        return tuple(int(part) for part in value.split('+', 1)[0].split('.'))

    installed, required = release(actual), release(minimum)
    return installed is not None and required is not None and installed >= required


def check_compatibility(requirement: SeedRequirement, capabilities: dict):
    """Return None when compatible, otherwise a stable error dictionary."""
    protocols = capabilities.get('protocols', {})
    supported = protocols.get(requirement.protocol)
    if supported is None:
        return {'code': 'unsupported_seed_protocol', 'message':
                f'client does not support {requirement.protocol} seeds', 'executed': False,
                'uploaded': False}
    if isinstance(supported, int) and requirement.protocol == 'AB' and supported < 1:
            return {'code': 'unsupported_seed_protocol_version', 'message':
                'client supports an older A/B protocol', 'executed': False, 'uploaded': False}
    if requirement.profile_code is not None:
        if requirement.profile_version == -1:
            return {'code': 'unsupported_seed_profile', 'profile_code': requirement.profile_code,
                    'message': f'unknown A/B profile {requirement.profile_code}',
                    'executed': False, 'uploaded': False}
        profiles = capabilities.get('profiles', {})
        profile = profiles.get(requirement.profile_code)
        if profile is None:
            return {'code': 'unsupported_seed_profile', 'profile_code': requirement.profile_code,
                    'message': f'client does not support A/B profile {requirement.profile_code}',
                    'executed': False, 'uploaded': False}
        if requirement.profile_version is not None and profile.get('version', 0) < requirement.profile_version:
            return {'code': 'unsupported_seed_profile_version', 'profile_code': requirement.profile_code,
                    'message': 'client profile version is too old', 'executed': False, 'uploaded': False}
        if requirement.profile_digest and profile.get('digest') != requirement.profile_digest:
            return {'code': 'seed_profile_mismatch', 'profile_code': requirement.profile_code,
                    'message': 'client profile digest does not match the seed',
                    'executed': False, 'uploaded': False}
    minimum = capabilities.get('client_version')
    if requirement.min_client_version and not meets_minimum_client_version(minimum, requirement.min_client_version):
        return {'code': 'client_version_too_old', 'required': requirement.min_client_version,
                'profile_code': requirement.profile_code, 'executed': False, 'uploaded': False,
                'message': 'client version is too old for this seed profile'}
    return None
