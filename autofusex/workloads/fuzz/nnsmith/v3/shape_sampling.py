"""Versioned bounded dimension sampling, independent of local hardware.

Reserve the minimum feasible size of later axes before sampling an axis.
The resulting joint distribution is conditional on the element budget, not
independent draws silently clipped afterwards. No local smoke-test cap exists.
"""
import math


def dimension(rng, low, high, mode):
    if type(low) is not int or type(high) is not int or not 1 <= low <= high:
        raise ValueError('empty dimension domain')
    if mode == 'uniform':
        return rng.randint(low, high)
    if mode == 'half_normal':
        # Inverse CDF of a half normal truncated to three standard deviations.
        from statistics import NormalDist
        normal = NormalDist()
        q = .5 + rng.random() * (normal.cdf(3) - .5)
        fraction = normal.inv_cdf(q) / 3
    elif mode == 'log_normal':
        from statistics import NormalDist
        normal = NormalDist()
        q = normal.cdf(-3) + rng.random() * (normal.cdf(3) - normal.cdf(-3))
        z = normal.inv_cdf(q)
        fraction = (math.exp(z) - math.exp(-3)) / (math.exp(3) - math.exp(-3))
    else:
        raise ValueError('unknown dimension distribution: ' + str(mode))
    return min(high, low + int(fraction * (high - low + 1)))


def shape(config, rng, *, rank=None, ranks=(1, 2, 3), multiples=None):
    low, high = config['dim_min'], config['dim_max']
    budget = config['max_elem_per_tensor']
    multiples = dict(multiples or {})
    if any(type(i) is not int or i < 0 or type(m) is not int or m < 1 for i, m in multiples.items()):
        raise ValueError('invalid dimension multiple')
    if rank is None:
        def feasible(r):
            if type(r) is not int or r < 0 or any(i >= r for i in multiples):
                return False
            minimum = [((low + multiples.get(i, 1) - 1) // multiples.get(i, 1)) * multiples.get(i, 1) for i in range(r)]
            return all(v <= high for v in minimum) and math.prod(minimum) <= budget
        eligible = tuple(r for r in ranks if feasible(r))
        if not eligible:
            raise ValueError('no rank fits seed element budget')
        rank = rng.choice(eligible)
    if type(rank) is not int or rank < 0:
        raise ValueError('invalid rank')
    if any(type(i) is not int or not 0 <= i < rank or type(m) is not int or m < 1 for i, m in multiples.items()):
        raise ValueError('invalid dimension multiple')
    mins = [((low + multiples.get(i, 1) - 1) // multiples.get(i, 1)) * multiples.get(i, 1) for i in range(rank)]
    if any(v > high for v in mins) or math.prod(mins) > budget:
        raise ValueError('dimension constraints incompatible with seed bounds')
    result = [None] * rank
    order = list(range(rank)); rng.shuffle(order)
    used = 1
    for position, axis in enumerate(order):
        reserve = math.prod(mins[i] for i in order[position + 1:])
        upper = min(high, budget // (used * reserve))
        multiple = multiples.get(axis, 1)
        result[axis] = multiple * dimension(rng, mins[axis] // multiple, upper // multiple, config['dim_dist_mode'])
        used *= result[axis]
    return tuple(result)


def diagonal_shape(config, rng, *, offset, flatten=False, ranks=(1, 2, 3)):
    """Joint domain for diag_embed or diagflat, without allocating outputs."""
    low, high = config['dim_min'], config['dim_max']
    budget = config['max_elem_per_tensor']
    padding = abs(offset)
    if flatten:
        # diagflat output is (prod(input) + abs(offset)) squared.
        limit = math.isqrt(budget) - padding
        return shape(dict(config, max_elem_per_tensor=min(budget, limit)), rng, ranks=ranks)
    eligible = tuple(r for r in ranks if r >= 1 and low ** (r - 1) * (low + padding) ** 2 <= budget)
    if not eligible:
        raise ValueError('diagonal output incompatible with seed budget')
    rank = rng.choice(eligible)
    prefix = shape(dict(config, max_elem_per_tensor=budget // (low + padding) ** 2), rng, rank=rank - 1)
    upper = min(high, math.isqrt(budget // math.prod(prefix)) - padding)
    last = dimension(rng, low, upper, config['dim_dist_mode'])
    return prefix + (last,)


def joint_dimensions(config, rng, tensor_axes, *, multiples=None, storage_alignment=None):
    """Sample shared symbolic extents under every tensor's element budget.

    Axis names may repeat (e.g. a square matrix); unsampled axes reserve their
    minima. Bounds are monotone so integer binary search avoids float rounding.
    """
    constraints = tuple(tuple(axes) for axes in tensor_axes)
    names = sorted({name for axes in constraints for name in axes})
    low, high, budget = config['dim_min'], config['dim_max'], config['max_elem_per_tensor']
    multiples = dict(multiples or {})
    if any(n not in names or type(m) is not int or m < 1 for n, m in multiples.items()):
        raise ValueError('invalid joint dimension multiple')
    storage_alignment = dict(storage_alignment or {})
    def storage_size(axes, name=None, trial=None):
        result = 1
        for axis in axes:
            extent = trial if axis == name else values[axis]
            unit = storage_alignment.get((axes, axis), 1)
            result *= (extent + unit - 1) // unit * unit
        return result
    values = {n: ((low + multiples.get(n, 1) - 1) // multiples.get(n, 1)) * multiples.get(n, 1) for n in names}
    if any(v > high for v in values.values()):
        raise ValueError('joint alignment incompatible with seed bounds')
    if any(storage_size(axes) > budget for axes in constraints):
        raise ValueError('joint tensor shapes incompatible with seed budget')
    rng.shuffle(names)
    for name in names:
        multiple = multiples.get(name, 1)
        left, right = values[name] // multiple, high // multiple
        relevant = [axes for axes in constraints if name in axes]
        while left < right:
            middle = (left + right + 1) // 2
            if all(storage_size(axes, name, middle * multiple) <= budget for axes in relevant):
                left = middle
            else:
                right = middle - 1
        values[name] = multiple * dimension(rng, values[name] // multiple, left, config['dim_dist_mode'])
    return values
