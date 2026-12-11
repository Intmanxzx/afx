"""A/B nested values via the existing non-pickle array artifact protocol."""
from .alias_signature import signature, check_compiled_aliases


def pack(value):
    import torch
    buffers = []

    def visit(item):
        if isinstance(item, torch.Tensor):
            if item.layout != torch.strided or item.is_quantized:
                raise ValueError('A/B staged artifacts do not yet support sparse or quantized tensors')
            tensor = item.detach().cpu().resolve_conj().resolve_neg()
            # Singleton expanded tensors can be contiguous with stride zero.
            # Allocate flat unit-stride storage before the byte reinterpretation.
            flat = torch.empty(tensor.numel(), dtype=tensor.dtype, device='cpu')
            flat.copy_(tensor.reshape(-1))
            index = len(buffers)
            buffers.append(flat.view(torch.uint8))
            return ['tensor', index, str(tensor.dtype).removeprefix('torch.'), list(tensor.shape)]
        if isinstance(item, (list, tuple)):
            return [type(item).__name__, [visit(x) for x in item]]
        if type(item) is bool or type(item) is int or item is None:
            return ['scalar', item]
        if type(item) is float:
            return ['float', item.hex()]
        if type(item) is complex:
            return ['complex', item.real.hex(), item.imag.hex()]
        raise ValueError(f'unsupported A/B staged value: {type(item).__name__}')

    return {'layout': visit(value), 'topology': signature(value)}, tuple(buffers)


def unpack(header, tensors):
    import torch

    def visit(node):
        kind, *parts = node
        if kind == 'tensor':
            index, dtype, shape = parts
            storage = tensors[index]
            if not storage.numel():
                # NumPy assigns stride zero to an empty 1-D array.
                return torch.empty(shape, dtype=getattr(torch, dtype))
            return storage.view(getattr(torch, dtype)).reshape(shape)
        if kind in {'list', 'tuple'}:
            items = [visit(x) for x in parts[0]]
            return tuple(items) if kind == 'tuple' else items
        if kind == 'float':
            return float.fromhex(parts[0])
        if kind == 'complex':
            return complex(*map(float.fromhex, parts))
        if kind == 'scalar':
            return parts[0]
        raise ValueError('unknown A/B artifact value type')

    return visit(header['layout'])


def move(inputs, device):
    """Copy full backing storages first, then reconstruct aliased views."""
    import torch
    from .execution import isolated_copy
    if device.type == 'cpu':
        return isolated_copy(inputs)
    objects, storages = {}, {}

    def visit(value):
        if id(value) in objects:
            return objects[id(value)]
        if isinstance(value, torch.Tensor):
            if value.layout != torch.strided or value.is_quantized:
                from autofusex.execution.backends.base import UnsupportedBackend
                raise UnsupportedBackend('A/B staged device binding requires dense non-quantized inputs')
            storage = value.untyped_storage()
            if storage._cdata not in storages:
                raw = torch.empty(0, dtype=torch.uint8).set_(storage, 0, (storage.nbytes(),), (1,))
                storages[storage._cdata] = raw.to(device).untyped_storage()
            result = torch.empty(0, dtype=value.dtype, device=device).set_(
                storages[storage._cdata], value.storage_offset(), value.shape, value.stride())
            if value.is_conj():
                result = result.conj()
            if value.is_neg():
                result = torch._neg_view(result)
            result.requires_grad_(value.requires_grad)
        elif isinstance(value, list):
            result = [visit(x) for x in value]
        elif isinstance(value, tuple):
            result = tuple(visit(x) for x in value)
        else:
            return value
        objects[id(value)] = result
        return result

    return visit(inputs)


def assert_close(actual, expected):
    import torch
    from autofusex.execution.compare import resolve_tolerances

    def compare(a, b):
        if type(a) is not type(b):
            raise AssertionError('A/B output value type mismatch')
        if isinstance(a, (tuple, list)):
            if len(a) != len(b):
                raise AssertionError('A/B output length mismatch')
            for x, y in zip(a, b):
                compare(x, y)
        elif isinstance(a, torch.Tensor):
            rtol, atol, _ = resolve_tolerances(b.dtype, a.dtype)
            if a.dtype == b.dtype and str(a.dtype).startswith(('torch.float8', 'torch.float4')):
                a, b = a.float(), b.float()
            torch.testing.assert_close(a, b, rtol=rtol, atol=atol, equal_nan=True)
        elif isinstance(a, (float, complex)):
            torch.testing.assert_close(a, b, equal_nan=True)
        elif a != b:
            raise AssertionError('A/B scalar value mismatch')

    actual_header, actual_tensors = actual
    expected_header, expected_tensors = expected
    check_compiled_aliases(expected_header['topology'], actual_header['topology'])
    compare(unpack(actual_header, actual_tensors), unpack(expected_header, expected_tensors))
