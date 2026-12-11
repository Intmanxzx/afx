"""Seed dispatch at managed execution boundaries; leave the E/F codec frozen."""
from autofusex.workloads.fuzz.contracts import Seed


def parse_seed(value):
    if getattr(value, 'profile_code', None) is not None or isinstance(value, str) and value.startswith(('A', 'B')):
        from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
        return ABSeed.parse(value)
    return Seed.parse(value)


def managed_seed(value):
    seed = parse_seed(value)
    if not isinstance(seed, Seed):
        from autofusex.workloads.fuzz.nnsmith.v3.seed import COMPACT_RE, LEGACY_COMPACT_RE
        if not (COMPACT_RE.fullmatch(seed.short) or LEGACY_COMPACT_RE.fullmatch(seed.short)):
            raise ValueError('managed execution requires a compact A/B seed; use afx fuzz replay for extended seeds')
    return seed
