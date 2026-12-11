"""Shared wire-level constants for immutable fuzz profiles."""
import re
from importlib import metadata

DEFAULT_PROFILE_CODE = '001'
AB_STAGED_CAPABILITY = 'ab-staged-v1'
LEGACY_PROFILE_CODE = '000'
DEFAULT_PRODUCTION_PROFILE_CODE = LEGACY_PROFILE_CODE
PROFILE_CODE_LENGTH = 3
PROFILE_CODE_PATTERN = rf'[0-9A-Z]{{{PROFILE_CODE_LENGTH}}}'
PROFILE_CODE_RE = re.compile(rf'^{PROFILE_CODE_PATTERN}$')


def validate_profile_code(value):
    if not isinstance(value, str) or not PROFILE_CODE_RE.fullmatch(value):
        raise ValueError('invalid profile code')
    return value


def installed_client_version():
    """Report the installed package, never the version required by a profile."""
    try:
        return metadata.version('autofusex')
    except metadata.PackageNotFoundError:
        # A bare source checkout cannot attest to an installed release.
        return '0.0.0'
