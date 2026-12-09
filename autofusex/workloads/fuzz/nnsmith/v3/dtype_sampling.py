"""Seed-driven dtype selection from explicit semantic family domains.

Domains are not inferred from schema Tensor types or local backend availability.
Backend kernel absence remains an execution failure, never a silent resample.
"""
import json
from .parameters import generate, ParameterContext

REAL = ('float16', 'bfloat16', 'float32', 'float64')
COMPLEX = ('complex64', 'complex128')
INTEGER = ('uint8', 'int8', 'int16', 'int32', 'int64')


def choose(seed, target, supported, *, parameter='dtype'):
    import torch
    mode = json.loads(seed.payload)['sampling']['dtype_mode']
    domain = tuple(dict.fromkeys(supported))
    if not domain:
        raise ValueError(f'{target}: empty legal {parameter} domain')
    # A/B profiles use one weighted legal-domain policy. E/F keeps its
    # historical mode filtering for byte-compatible replay.
    from autofusex.contracts.profile import LEGACY_PROFILE_CODE
    if mode == 'all' and getattr(seed, 'profile_code', LEGACY_PROFILE_CODE) != LEGACY_PROFILE_CODE and 'dtype' not in json.loads(seed.payload).get('distributions', {}):
        from .profiles import get_profile
        name = get_profile(seed.profile_code).choose_dtype(
            seed, target + '/' + parameter, domain)
    else:
        requested = {'float16': ('float16',), 'float32': ('float32',),
                     'mixed': ('float16', 'float32')}.get(mode)
        domain = tuple(name for name in domain if requested is None or name in requested)
        if not domain:
            raise ValueError(f'{target}: dtype_mode={mode} has no compatible {parameter}')
        name = generate(parameter, seed, target + '/' + parameter,
                        ParameterContext(0), candidates=domain)
    return getattr(torch, name)


def random_tensor(shape, *, dtype, generator):
    """Dtype-aware baseline values; value-distribution policies are separate."""
    import torch
    from .validation import check_generation_shape
    shape = check_generation_shape(shape)
    if dtype == torch.bool:
        return torch.randint(0, 2, shape, generator=generator).bool()
    if not dtype.is_floating_point and not dtype.is_complex:
        low = 0 if dtype == torch.uint8 else -4
        return torch.randint(low, 5, shape, generator=generator, dtype=dtype)
    return torch.randn(shape, generator=generator, dtype=dtype)
