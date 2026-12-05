"""A/B value profiles with explicit dtype conversion and private torch RNG.

Profile formulas follow the documented E/F profiles, but use A/B local streams;
no historical sampling code or E/F replay semantics are modified.
"""
import math


def tensor(shape, *, dtype, generator, mode, weight=False):
    import torch
    from .validation import check_generation_shape
    shape = check_generation_shape(shape)
    size = math.prod(shape)
    def component():
        if mode == 'uniform':
            return 3 + 4 * torch.rand(shape, generator=generator, dtype=torch.float64)
        if mode == 'log_scale':
            sign = torch.where(torch.rand(shape, generator=generator) < .5, -1., 1.)
            return sign * 10 ** (8 * torch.rand(shape, generator=generator, dtype=torch.float64) - 4)
        if mode == 'llm':
            base = torch.randn(shape, generator=generator, dtype=torch.float64) * (.02 if weight else .2)
            if weight:
                return base
            outlier = torch.rand(shape, generator=generator) < .05
            amplification = 100 + 9900 * torch.rand(shape, generator=generator, dtype=torch.float64)
            return torch.where(outlier, base * amplification, base)
        if mode == 'recommendation':
            return (torch.randn(shape, generator=generator, dtype=torch.float64) / math.sqrt(max(1, size))
                    if weight else torch.rand(shape, generator=generator, dtype=torch.float64))
        raise ValueError('unknown value distribution: ' + str(mode))
    values = component()
    if dtype.is_complex:
        return torch.complex(values, component()).to(dtype)
    if dtype == torch.bool:
        return values.bool()
    if not dtype.is_floating_point:
        info = torch.iinfo(dtype)
        # Float64 cannot represent int64.max exactly. Use a safe bound before
        # conversion, then clamp narrower integer types to their legal domain.
        upper = min(info.max, 2**63 - 1024)
        return values.round().clamp(info.min, upper).to(dtype)
    return values.to(dtype)
