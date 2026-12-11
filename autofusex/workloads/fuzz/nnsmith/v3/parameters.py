"""Shared legal-domain generators, with policies carried by the seed."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ParameterContext:
    rank: int
    size: int | None = None
    insertion_axis: bool = False


def embedding_gradient_flags(pick, *, max_pool=False):
    """Legal weight-gradient representations for embedding and embedding_bag."""
    sparse = not max_pool and pick('sparse', (False, True))
    frequency_scaled = not (max_pool or sparse) and pick('scale_grad_by_freq', (False, True))
    return {'sparse': sparse, 'scale_grad_by_freq': frequency_scaled}


def generate(kind, seed, stream, context, *, candidates=None):
    rng = seed.rng(stream)
    policy = seed.policy(kind)
    if context.rank < 0:
        raise ValueError('negative rank')
    if kind == 'axis':
        # Scalar reduction axes are op-specific; do not guess them here.
        extent = context.rank + int(context.insertion_axis)
        if extent == 0:
            raise ValueError('scalar axis requires a family rule')
        domain = tuple(range(-extent, extent))
        return policy.choose(rng, domain, boundaries=(-extent, -1, 0, extent - 1))
    if kind == 'keepdim':
        return policy.choose(rng, (False, True), boundaries=(False, True))
    if kind in {'split_size', 'step'}:
        if context.size is None or context.size < 1:
            raise ValueError('positive dimension size required')
        domain = range(1, context.size + 1)
        return policy.choose(rng, domain, boundaries=(1, context.size))
    if kind == 'axes':
        rank = context.rank
        if rank == 0:
            raise ValueError('scalar reduction requires a family rule')
        count = policy.choose(rng, range(1, rank + 1), boundaries=(1, rank))
        axes = sorted(rng.sample(range(rank), count))
        order = seed.policy('axes_order').choose(seed.rng(stream + '/order'),
                                                ('sorted', 'shuffled'), boundaries=('sorted', 'shuffled'))
        if order == 'shuffled':
            seed.rng(stream + '/permutation').shuffle(axes)
        signs = seed.policy('axes_sign').choose(seed.rng(stream + '/sign'),
                                               ('positive', 'negative', 'mixed'), boundaries=('positive', 'mixed'))
        sign_rng = seed.rng(stream + '/signs')
        return [axis - rank if signs == 'negative' or signs == 'mixed' and sign_rng.choice((False, True))
                else axis for axis in axes]
    if candidates is not None:
        # Family rules supply dtype-aware scalar or op-specific enum domains.
        domain = candidates if isinstance(candidates, range) else tuple(candidates)
        boundaries = (domain[0], domain[-1]) if domain else ()
        return policy.choose(rng, domain, boundaries=boundaries)
    raise ValueError('no legal domain for parameter kind: ' + kind)
