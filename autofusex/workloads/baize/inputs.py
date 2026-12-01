"""Baize input variants, materialized only in the execution process."""
def materialize(parameters, seed):
    import numpy as np
    import torch
    rng = np.random.RandomState(seed)
    counts = {len(spec['shape']) for spec in parameters.values() if spec.get('dy_shape', 'None') != 'None'}
    if len(counts) > 1:
        raise ValueError('input variant counts differ')
    variants = [[] for _ in range(next(iter(counts), 1))]
    low, high = -2, 2
    for name, spec in parameters.items():
        shape = spec['shape']
        dynamic = spec.get('dy_shape', 'None') != 'None'
        shapes = shape if dynamic else [shape]
        if dynamic and (not shapes or not isinstance(shapes[0], (tuple, list))):
            raise ValueError('dynamic inputs require concrete shape variants')
        count = len(shapes)
        if count != len(variants):
            if not dynamic:
                shapes = shapes * len(variants)
            else:
                raise ValueError('input variant counts differ')
        low, high = spec.get('min_value', low), spec.get('max_value', high)
        dtype = spec['dtype']
        numpy_dtype = 'float32' if dtype == 'bfloat16' else dtype
        for index, dimensions in enumerate(shapes):
            if any(type(d) is not int or d < 0 for d in dimensions):
                raise ValueError('input dimensions must be concrete nonnegative integers')
            data = spec.get('data')
            if data is None or isinstance(data, str):
                # Baize draws a seed for each deferred random input.
                random = np.random.RandomState(rng.randint(0, 2**31 - 1))
                if data == 'normal':
                    data = random.normal(low, abs(high) + 1e-4, dimensions)
                elif data is None:
                    data = random.uniform(low, high, dimensions)
                else:
                    raise ValueError('unsupported input distribution')
            elif dynamic:
                data = data[index]
            array = np.asarray(data, dtype=numpy_dtype)
            if tuple(array.shape) != tuple(dimensions):
                raise ValueError('input data shape differs from declaration: ' + name)
            variants[index].append(torch.from_numpy(array.copy()).to(getattr(torch, dtype)))
    if not parameters:
        raise ValueError('empty inputs require an explicit conversion rule')
    return tuple(tuple(inputs) for inputs in variants)
