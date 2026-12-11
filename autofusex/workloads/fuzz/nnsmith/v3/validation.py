"""Local execution validators; never substitute for preallocation constraints."""

META_GAPS = {
    'aten._unique.default': 'meta_reports_constant_one_for_data_dependent_extent',
}

FOREACH_COEFFICIENTS = {'aten._foreach_addcdiv.Tensor', 'aten._foreach_addcmul.Tensor'}

BATCH_NORM_CHANNEL_OPS = {f'aten.{packet}.default' for packet in (
    '_batch_norm_impl_index', '_batch_norm_no_update', '_batch_norm_with_update',
    '_batch_norm_with_update_functional', '_native_batch_norm_legit',
    '_native_batch_norm_legit_functional', '_native_batch_norm_legit_no_training',
    'batch_norm', 'native_batch_norm', 'batch_norm_update_stats', 'native_batch_norm_backward',
)} | {'aten._native_batch_norm_legit.no_stats'}


OBSERVER_OPS = {'aten.fused_moving_avg_obs_fake_quant.default',
                'aten._fused_moving_avg_obs_fq_helper_functional.default'}
OBSERVER_STATE = ('running_min', 'running_max', 'scale', 'zero_point')


def _check_observer_extents(op, args, kwargs):
    if str(op) not in OBSERVER_OPS:
        return
    b = dict(zip((a.name for a in op._schema.arguments), args), **kwargs)
    if b['per_row_fake_quant'] and (b['ch_axis'] != 0 or b['self'].ndim < 1):
        raise ValueError('per-row observer requires leading row axis')
    size = b['self'].shape[0] if b['per_row_fake_quant'] else 1
    if any(tuple(b[k].shape) != (size,) for k in OBSERVER_STATE):
        raise ValueError('observer state extent mismatch')
    if any(b[k].numel() != 1 for k in ('observer_on', 'fake_quant_on')):
        raise ValueError('observer enable flag must be a singleton')


def _check_batch_norm_channels(op, args, kwargs):
    if str(op) not in BATCH_NORM_CHANNEL_OPS:
        return
    b = dict(zip((a.name for a in op._schema.arguments), args), **kwargs)
    x = b['input']
    if x.ndim < 2:
        raise ValueError('batch norm requires a channel axis')
    if 'grad_out' in b and tuple(b['grad_out'].shape) != tuple(x.shape):
        raise ValueError('batch norm gradient must match input shape')
    for key in ('weight', 'bias', 'running_mean', 'running_var'):
        if b.get(key) is not None and tuple(b[key].shape) != (x.shape[1],):
            raise ValueError(f'batch norm channel/stat shape mismatch: {key}')
    training = b.get('training', b.get('train', False)) or str(op) in {
        'aten._batch_norm_with_update.default', 'aten._batch_norm_with_update_functional.default',
        'aten.batch_norm_update_stats.default'}
    if training and x.numel() <= x.shape[1]:
        raise ValueError('batch norm training requires multiple values per channel')

QUANTIZE_TARGETS = {'aten.quantize_per_tensor.default', 'aten.quantize_per_tensor.tensor_qparams',
                    'aten.quantize_per_tensor.tensors', 'aten.quantize_per_tensor_dynamic.default',
                    'aten.quantize_per_channel.default', 'aten._make_per_tensor_quantized_tensor.default',
                    'aten._make_per_channel_quantized_tensor.default'}


def _quantize_extent_source(op, args, kwargs):
    # Each quantized result has exactly its source shape. No fake quantized
    # dtype, value or alias may be inferred from this extent-only proxy.
    b = dict(zip((a.name for a in op._schema.arguments), args), **kwargs)
    if 'tensors' in b:
        count = len(b['tensors'])
        if any(tuple(b[k].shape) != (count,) for k in ('scales', 'zero_points')):
            raise ValueError('quantize list requires one scale and zero point per tensor')
        return b['tensors']
    x = b['self']
    if 'axis' in b:
        channels = x.size(b['axis'])
        if any(tuple(b[k].shape) != (channels,) for k in ('scales','zero_points','scale','zero_point') if k in b):
            raise ValueError('per-channel quantization parameter extent mismatch')
    return x


def _foreach_shape_call(op, args, kwargs):
    """Fake-only shape evaluation: coefficients cannot affect broadcast extents."""
    import torch
    bound = {a.name: v for a, v in zip(op._schema.arguments, args)}
    bound.update(kwargs)
    lists = [bound[k] for k in ('self', 'tensor1', 'tensor2')]
    coefficients = bound['scalars']
    count = len(lists[0])
    if any(len(xs) != count for xs in lists) or tuple(coefficients.shape) != (count,):
        raise ValueError('foreach requires one coefficient per tensor triple')
    packet = getattr(torch.ops.aten, str(op).split('.')[1])
    return packet.ScalarList, (*lists, [1] * count), {}


def _scaled_output(op, args, kwargs):
    """Per-tensor FP8 scale recipe: CPU has no CUDA 16-element size rule."""
    import torch
    b = dict(zip((a.name for a in op._schema.arguments), args), **kwargs)
    x, y = b['self'], b['mat2']
    if (x.device.type != 'cpu' or x.dtype != torch.float8_e4m3fn or y.dtype != x.dtype or
            b.get('bias') is not None or b.get('scale_result') is not None or
            b.get('out_dtype') not in (6, torch.float32) or
            any(b[k].ndim != 0 or b[k].dtype != torch.float32 for k in ('scale_a','scale_b'))):
        return None
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[0]:
        raise ValueError('scaled_mm contraction extent mismatch')
    return x, (x.shape[0], y.shape[1])


def _grouped_output(op, args, kwargs):
    """CPU 3D-by-3D without offsets: padded row-major result, no aliases."""
    import torch
    scalar_type = {torch.float16: 5, torch.float32: 6, torch.bfloat16: 15}
    bound = dict(zip((a.name for a in op._schema.arguments), args), **kwargs)
    x, y = bound['self'], bound['mat2']
    if (x.device.type != 'cpu' or x.ndim != 3 or y.ndim != 3 or
            bound.get('offs') is not None or bound.get('bias') is not None or
            x.dtype not in scalar_type or x.dtype != y.dtype or
            bound.get('out_dtype') not in (None, x.dtype, scalar_type[x.dtype])):
        return None
    b, m, k = x.shape
    if y.shape[:2] != (b, k):
        raise ValueError('grouped_mm batch or contraction extent mismatch')
    n = y.shape[-1]
    unit = 16 // x.element_size()
    pitch = (n + unit - 1) // unit * unit
    return x, (b, m, n), (m * pitch, pitch, 1)


def _inverse_view(args, kwargs):
    # The functionalization inverse restores src's layout on self storage;
    # it is neither a slice of self nor a copy of src's elements.
    x = args[0] if args else kwargs['self']
    src = args[1] if len(args) > 1 else kwargs['src']
    if src.numel():
        last = src.storage_offset() + sum((d - 1) * s for d, s in zip(src.shape, src.stride()))
        if (last + 1) * x.element_size() > x.untyped_storage().nbytes():
            raise ValueError('inverse view exceeds self storage')
    return x.as_strided(src.shape, src.stride(), src.storage_offset())


def check_value_budget(value, max_elements, *, location='input'):
    import torch
    if type(max_elements) is not int or max_elements < 1:
        raise ValueError('positive element budget required')
    if isinstance(value, torch.Tensor):
        if value.numel() > max_elements:
            raise ValueError(f'intermediate tensor exceeds seed element budget at {location}: '
                             f'{value.numel()} > {max_elements}')
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            check_value_budget(child, max_elements, location=f'{location}[{index}]')
    elif isinstance(value, dict):
        for key, child in value.items():
            check_value_budget(child, max_elements, location=f'{location}[{key!r}]')


UNIQUE_TARGETS = {'aten._unique.default', 'aten._unique2.default', 'aten.unique_dim.default',
                  'aten.unique_consecutive.default', 'aten.unique_dim_consecutive.default'}


def _unique_bounds(op, args, kwargs):
    """Per-result worst cases; independent of tie pattern and return flags."""
    import torch
    values = {a.name: v for a, v in zip(op._schema.arguments, args)}
    values.update(kwargs)
    x, dim = values['self'], values.get('dim')
    if dim is None:
        entries = x.numel()
        shapes = [(entries,), tuple(x.shape)]
    else:
        entries = x.size(dim)
        shapes = [tuple(x.shape), (entries,)]
    if len(op._schema.returns) == 3:
        shapes.append((entries,))
    return [(x, s, x.dtype if i == 0 else torch.int64) for i, s in enumerate(shapes)]


def _terminal_tuple(node):
    import operator
    return all(u.op == 'output' or (u.op == 'call_function' and u.target is operator.getitem
               and type(u.args[1]) is int and all(v.op == 'output' for v in u.users)) for u in node.users)


def _selection_bound(target, args, kwargs):
    """Maximum output shape, independent of the selected values."""
    import torch
    if target == torch.ops.aten.narrow.Tensor:
        values = {a.name: v for a, v in zip(target._schema.arguments, args)}
        values.update(kwargs)
        x, start, dim, length = (values[k] for k in ('self', 'start', 'dim', 'length'))
        if start.ndim != 0 or not 0 <= length <= x.size(dim):
            raise ValueError('invalid tensor start rank or narrow length')
        # The start value affects slice validity and storage offset, not the
        # result extent. Never fabricate a view for downstream consumers.
        shape = list(x.shape)
        shape[dim] = length
        return x, tuple(shape), x.dtype
    if str(target) in {'aten.quantile.default', 'aten.quantile.scalar',
                       'aten.nanquantile.default', 'aten.nanquantile.scalar'}:
        values = {a.name: v for a, v in zip(target._schema.arguments, args)}
        values.update(kwargs)
        x, q = values['self'], values['q']
        dim, keep = values.get('dim'), values.get('keepdim', False)
        shape = list(x.shape)
        if dim is None:
            shape = [1] * x.ndim if keep else []
        elif x.ndim:
            if keep:
                shape[dim] = 1
            else:
                del shape[dim]
        if isinstance(q, torch.Tensor):
            if q.ndim > 1:
                raise ValueError('quantile q must be scalar or one-dimensional')
            shape = list(q.shape) + shape
        return x, tuple(shape), x.dtype
    if target in (torch.ops.aten.nonzero.default, torch.ops.aten.argwhere.default):
        x = args[0] if args else kwargs['self']
        return x, (x.numel(), x.ndim), torch.int64
    if target == torch.ops.aten.masked_select.default:
        import math
        x = args[0] if args else kwargs['self']
        mask = args[1] if len(args) > 1 else kwargs['mask']
        return x, (math.prod(torch.broadcast_shapes(x.shape, mask.shape)),), x.dtype


def _segment_shape(args, kwargs):
    data = args[0] if args else kwargs['data']
    lengths = kwargs.get('lengths')
    offsets = kwargs.get('offsets')
    part = lengths if lengths is not None else offsets
    if part is None:
        return None
    axis = kwargs.get('axis', 0) % data.ndim
    if part.ndim != axis + 1 or part.shape[:-1] != data.shape[:axis]:
        raise ValueError('segment partition prefix incompatible with reduction axis')
    size = part.shape[-1] - int(lengths is None)
    if size < 0:
        raise ValueError('offsets require at least one boundary')
    return data, (*data.shape[:axis], size, *data.shape[axis+1:])


def _check_segment_offsets(args, kwargs):
    offsets = kwargs.get('offsets')
    if offsets is None:
        return
    data, _ = _segment_shape(args, kwargs)
    extent = data.shape[kwargs.get('axis', 0)]
    if ((offsets < 0).any() or (offsets > extent).any() or
            (offsets[..., 1:] < offsets[..., :-1]).any()):
        raise ValueError('segment offsets outside axis or not monotonic')


def _input_repeat_counts(module, inputs):
    """Read direct input counts only while no earlier op could have mutated them."""
    import torch
    args = dict(zip((n for n in module.graph.nodes if n.op == 'placeholder'), inputs))
    known = {}
    for node in module.graph.nodes:
        if node.op == 'placeholder':
            continue
        if node.op != 'call_function' or not isinstance(node.target, torch._ops.OpOverload):
            break
        if node.target._schema.is_mutable:
            break
        if str(node.target) not in {'aten.repeat_interleave.Tensor', 'aten.repeat_interleave.self_Tensor'}:
            continue
        bound = dict(zip((a.name for a in node.target._schema.arguments), node.args))
        bound.update(node.kwargs)
        if bound.get('output_size') is not None or bound['repeats'] not in args:
            continue
        counts = args[bound['repeats']]
        if counts.ndim > 1 or counts.dtype not in (torch.int32, torch.int64):
            raise ValueError('invalid repeat counts')
        entries = counts.reshape(-1).tolist()
        if any(n < 0 for n in entries):
            raise ValueError('negative repeat count')
        known[node] = len(entries), sum(entries)  # Python integers avoid int64 overflow.
    return known


def _check_gather_coordinates(target, args, kwargs, budget):
    if str(target) == 'aten.gather_backward.default':
        b = dict(zip(('grad', 'self', 'dim', 'index', 'sparse_grad'), args), **kwargs)
        if b['sparse_grad'] and b['self'].ndim * b['index'].numel() > budget:
            raise ValueError('sparse gather coordinates exceed seed element budget')


def _input_scalars(module, inputs):
    """Read exact scalar operands before fake execution, never through a writer.

    Only walk a proven read-only prefix; even a write to a different named
    input might change the source through shared storage. No real arithmetic
    or allocation from the graph is run here.
    """
    import torch
    from .factory_family import SCALAR_EXTRACTIONS
    views = dict(zip((n for n in module.graph.nodes if n.op == 'placeholder'), inputs))
    known = {}
    for node in module.graph.nodes:
        if node.op == 'placeholder':
            continue
        if node.op != 'call_function':
            break
        op = str(node.target)
        if op == 'aten.select.int':
            if (len(node.args) == 3 and not node.kwargs and node.args[0] in views and
                    all(type(arg) is int for arg in node.args[1:])):
                x = views[node.args[0]]
                if type(x) is torch.Tensor and x.layout == torch.strided:
                    views[node] = x.select(*node.args[1:])
        elif op in SCALAR_EXTRACTIONS:
            arg = node.args[0] if node.args else node.kwargs.get('a')
            x = views.get(arg)
            if type(x) is torch.Tensor and x.device.type == 'cpu' and x.numel() == 1:
                known[node] = node.target(x)
        elif op not in {'aten.clamp.default', 'aten.relu.default', 'aten.add.Tensor', 'aten.mul.Tensor'}:
            break
    return known


def budgeted_interpreter(module, max_elements, *, terminal_bounds=False, repeat_extents=None, terminal_reads=(), input_scalars=None):
    import torch
    check_value_budget((), max_elements)

    class BudgetInterpreter(torch.fx.Interpreter):
        def call_function(self, target, args, kwargs):
            _check_observer_extents(target, args, kwargs)
            _check_batch_norm_channels(target, args, kwargs)
            if not terminal_bounds and target == torch.ops.aten.put.default:
                b = dict(zip(('self', 'index', 'source', 'accumulate'), args), **kwargs)
                if not b.get('accumulate', False) and b['index'].numel():
                    size = b['self'].numel()
                    idx = b['index'].flatten()
                    if (idx < -size).any() or (idx >= size).any():
                        raise ValueError('put index outside flattened tensor')
                    if idx.remainder(size).unique().numel() != idx.numel():
                        raise ValueError('put overwrite indices collide')
            if not terminal_bounds and target == torch.ops.aten.segment_reduce.default:
                _check_segment_offsets(args, kwargs)
            _check_gather_coordinates(target, args, kwargs, max_elements)
            if terminal_bounds and str(target) == 'aten._scaled_mm.default':
                spec = _scaled_output(target, args, kwargs)
                if spec is not None:
                    x, shape = spec
                    return x.new_empty(shape, dtype=torch.float32)
            if str(target) in {'aten._reshape_alias.default', 'aten._reshape_alias_copy.default'}:
                import math
                b = dict(zip((a.name for a in target._schema.arguments), args), **kwargs)
                x, size, stride = b['self'], b['size'], b['stride']
                if (len(size) != len(stride) or any(d < 0 for d in (*size, *stride)) or
                        math.prod(size) != x.numel()):
                    raise ValueError('reshape alias requires explicit size/stride and equal numel')
                last = x.storage_offset() + sum((d - 1) * s for d, s in zip(size, stride))
                if x.numel() and (last + 1) * x.element_size() > x.untyped_storage().nbytes():
                    raise ValueError('reshape alias exceeds source storage')
            if terminal_bounds and str(target) == 'aten.slice_inverse.default':
                return _inverse_view(args, kwargs)
            if terminal_bounds and str(target) == 'aten._grouped_mm.default':
                spec = _grouped_output(target, args, kwargs)
                if spec is not None:
                    x, shape, strides = spec
                    if shape[0] * strides[0] > max_elements:
                        raise ValueError('intermediate tensor exceeds budget: grouped matrix padded output')
                    return x.new_empty_strided(shape, strides)
            if terminal_bounds and str(target) in FOREACH_COEFFICIENTS:
                target, args, kwargs = _foreach_shape_call(target, args, kwargs)
            if terminal_bounds and target == torch.ops.aten.segment_reduce.default:
                spec = _segment_shape(args, kwargs)
                if spec is not None:
                    data, shape = spec
                    return data.new_empty(shape)  # exact shape in fake-only interpreter
            return super().call_function(target, args, kwargs)

        def run_node(self, node):
            if terminal_bounds and input_scalars and node in input_scalars:
                return input_scalars[node]
            if terminal_bounds and node in terminal_reads:
                return None  # concrete extent checked, no computation consumes the result
            if terminal_bounds and node.op == 'call_method' and node.target == 'sort':
                args, _ = self.fetch_args_kwargs_from_env(node)
                xs = args[0]
                # Comparing fake scalar tensors needs their values. For an
                # output-only list, a permutation changes no element budget.
                # Never use the original order to infer a later operation.
                if (isinstance(xs, list) and all(isinstance(x, torch.Tensor) and x.ndim == 0 for x in xs)
                        and node.args[0].op == 'placeholder'
                        and all(u.op == 'output' or (u.op == 'call_method' and u.target == 'sort'
                                and u.args == (node.args[0],)) for u in node.args[0].users)):
                    check_value_budget(xs, max_elements, location=node.name)
                    return None
            if terminal_bounds and node.op == 'call_function' and all(u.op == 'output' for u in node.users):
                from .factory_family import SCALAR_EXTRACTIONS
                if node.target == torch.ops.aten.index.list_Tensor:
                    # The terminal return is an int; fake tensors cannot
                    # answer value equality. Real execution still must find
                    # the needle. Never substitute an index for a consumer.
                    args, kwargs = self.fetch_args_kwargs_from_env(node)
                    xs = args[0] if args else kwargs['self']
                    needle = args[1] if len(args) > 1 else kwargs['el']
                    if needle.ndim == 0 and all(x.ndim == 0 for x in xs):
                        return None
                if str(node.target) in SCALAR_EXTRACTIONS:
                    args, kwargs = self.fetch_args_kwargs_from_env(node)
                    x = args[0] if args else kwargs['a']
                    if x.numel() != 1:
                        raise ValueError('scalar extraction requires a single element')
                    # The result is a Python number, not a tensor allocation.
                    # Its unknown value must never propagate into another op.
                    return None
            if (terminal_bounds and node.op == 'call_function' and str(node.target) in QUANTIZE_TARGETS
                    and all(u.op == 'output' for u in node.users)):
                args, kwargs = self.fetch_args_kwargs_from_env(node)
                proxy = _quantize_extent_source(node.target, args, kwargs)
                check_value_budget(proxy, max_elements, location=node.name)
                return proxy
            if repeat_extents and node in repeat_extents:
                args, kwargs = self.fetch_args_kwargs_from_env(node)
                count, extent = repeat_extents[node]
                bound = dict(zip((a.name for a in node.target._schema.arguments), args), **kwargs)
                if 'self' in bound:
                    x, dim = bound['self'], bound.get('dim')
                    size = x.numel() if dim is None else x.shape[dim] if x.ndim else 1
                    if count not in (1, size):
                        raise ValueError('repeat counts must match selected axis')
                    if count == 1:
                        extent *= size
                if extent > max_elements:
                    raise ValueError('repeat output exceeds seed element budget')
                result = node.target(*args, **dict(kwargs, output_size=extent))
                check_value_budget(result, max_elements, location=node.name)
                return result
            if terminal_bounds and node.op == 'call_function' and node.target == torch.ops.aten.tensor_split.tensor_indices_or_sections:
                args, kwargs = self.fetch_args_kwargs_from_env(node)
                x = args[0] if args else kwargs['self']
                cuts = args[1] if len(args) > 1 else kwargs['tensor_indices_or_sections']
                if cuts.ndim != 1 or not _terminal_tuple(node):
                    from torch._subclasses.fake_tensor import DataDependentOutputException
                    raise DataDependentOutputException(node.target)
                # Indices produce len(indices)+1 views, each bounded by the
                # already checked input. Do not propagate a guessed extent.
                return [x] * (cuts.numel() + 1)
            if (terminal_bounds and node.op == 'call_function' and node.target == torch.ops.aten.where.default
                    and _terminal_tuple(node)):
                args, kwargs = self.fetch_args_kwargs_from_env(node)
                x = args[0] if args else kwargs['condition']
                rank = max(1, x.ndim)
                if x.numel() * rank > max_elements:
                    raise ValueError('where coordinate matrix bound exceeds seed element budget')
                return [x.new_empty((x.numel(),), dtype=torch.int64) for _ in range(rank)]
            if (terminal_bounds and node.op == 'call_function' and str(node.target) in UNIQUE_TARGETS
                    and _terminal_tuple(node)):
                import math
                args, kwargs = self.fetch_args_kwargs_from_env(node)
                bounds = _unique_bounds(node.target, args, kwargs)
                if any(math.prod(shape) > max_elements for _, shape, _ in bounds):
                    raise ValueError('unique output bound exceeds seed element budget')
                return tuple(x.new_empty(shape, dtype=dtype) for x, shape, dtype in bounds)
            # The bound is not an exact shape. Never pass it to consumers:
            # subsequent shape arithmetic need not be monotone.
            if terminal_bounds and node.op == 'call_function' and all(u.op == 'output' for u in node.users):
                args, kwargs = self.fetch_args_kwargs_from_env(node)
                bound = _selection_bound(node.target, args, kwargs)
                if bound is not None:
                    x, shape, dtype = bound
                    import math
                    if math.prod(shape) > max_elements:
                        raise ValueError(f'selection output bound exceeds seed element budget at {node.name}')
                    return x.new_empty(shape, dtype=dtype)
            result = super().run_node(node)
            check_value_budget(result, max_elements, location=node.name)
            return result

    interpreter = BudgetInterpreter(module)
    def execute(*inputs):
        # Check every input before any graph node can execute or allocate.
        placeholders = [node.name for node in module.graph.nodes if node.op == 'placeholder']
        for index, value in enumerate(inputs):
            location = placeholders[index] if index < len(placeholders) else f'input[{index}]'
            check_value_budget(value, max_elements, location=location)
        return interpreter.run(*inputs)
    return execute


def _pure_aten_or_tuple_projection(n):
    import operator
    import torch
    if n.op != 'call_function':
        return False
    if isinstance(n.target, torch._ops.OpOverload):
        return not n.target._schema.is_mutable
    # FX unpacks multi-result ATen calls via integer tuple projections.
    # Do not generalize to Tensor indexing or arbitrary __getitem__.
    if n.target is operator.getitem and len(n.args) == 2 and type(n.args[1]) is int:
        src = n.args[0]
        return (isinstance(src, torch.fx.Node) and src.op == 'call_function'
                and isinstance(src.target, torch._ops.OpOverload)
                and len(src.target._schema.returns) > 1)
    return False


def _terminal_quantized_reads(module, inputs, max_elements):
    """Prove extents without converting quantized inputs into fake tensors."""
    import torch
    placeholders = dict(zip((n for n in module.graph.nodes if n.op == 'placeholder'), inputs))
    reads = {'aten.dequantize.list', 'aten.dequantize.tensors', 'aten.dequantize.self',
             'aten.dequantize.tensor', 'aten.int_repr.default', 'aten.q_per_channel_axis.default',
             'aten.q_per_channel_scales.default', 'aten.q_per_channel_zero_points.default',
             'aten.quantized_batch_norm.default'}
    nodes = [n for n in module.graph.nodes if n.op not in ('output', 'placeholder')]
    # A write through an alias could invalidate the original input metadata.
    if not all(_pure_aten_or_tuple_projection(n) for n in nodes):
        return set()
    proven = set()
    for n in nodes:
        if (str(n.target) not in reads or any(u.op != 'output' for u in n.users)
                or any(i not in placeholders for i in n.all_input_nodes)):
            continue
        binding = dict(zip((a.name for a in n.target._schema.arguments), n.args), **n.kwargs)
        args = {k: placeholders.get(v, v) if isinstance(v, torch.fx.Node) else v for k,v in binding.items()}
        src = args[n.target._schema.arguments[0].name]
        tensors = src if isinstance(src, (list,tuple)) else (src,)
        if not all(isinstance(x,torch.Tensor) and x.is_quantized for x in tensors):
            continue
        if str(n.target).startswith('aten.q_per_channel_'):
            # qparams have one element per channel (also on empty tensors).
            if src.qscheme() != torch.per_channel_affine:
                continue
            check_value_budget((src.q_per_channel_scales(), src.q_per_channel_zero_points()), max_elements)
        if str(n.target) == 'aten.quantized_batch_norm.default':
            if src.ndim < 2 or any(args.get(k) is not None and tuple(args[k].shape) != (src.shape[1],)
                                   for k in ('weight','bias','mean','var')):
                raise ValueError('quantized batch norm channel extent mismatch')
        # Dequantization, int_repr and batch_norm preserve input extents.
        check_value_budget(src, max_elements)
        proven.add(n)
    return proven


def _initialized_allocation_budget(module, inputs, max_elements):
    """Interpret only size -> allocator -> full fill edges, without allocating."""
    import math
    import torch
    from .empty_family import TARGETS
    nodes = list(module.graph.nodes)
    if not any(str(n.target) in TARGETS for n in nodes):
        return set()
    # Only read original placeholder extents in a functional graph. Leave
    # mutations and unknown Python calls to the ordinary interpreter.
    for n in nodes:
        if n.op in ('placeholder', 'output') or (n.op == 'call_method' and n.target == 'size'):
            continue
        if not _pure_aten_or_tuple_projection(n):
            return set()
    placeholders = dict(zip((n for n in nodes if n.op == 'placeholder'), inputs))
    sizes, allocations, fills = {}, set(), set()
    for n in nodes:
        if n.op in ('placeholder', 'output'):
            continue
        if n.op == 'call_method' and n.target == 'size' and len(n.args) == 1 and n.args[0] in placeholders:
            sizes[n] = tuple(placeholders[n.args[0]].shape)
        elif n.op == 'call_function' and str(n.target) in TARGETS:
            b = dict(zip((a.name for a in n.target._schema.arguments), n.args), **n.kwargs)
            shape = b['size']
            if isinstance(shape, torch.fx.Node):
                if shape not in sizes:
                    return set()
                shape = sizes[shape]
            if any(type(d) is not int or d < 0 for d in shape) or math.prod(shape) > max_elements:
                raise ValueError('quantized allocation exceeds seed element budget')
            if 'scales' in b:
                for key in ('scales', 'zero_points'):
                    if b[key] not in placeholders:
                        return set()
                    if tuple(placeholders[b[key]].shape) != (shape[b['axis']],):
                        raise ValueError('quantized allocation channel extent mismatch')
            if any(str(u.target) != 'aten.fill.Scalar' for u in n.users):
                return set()
            allocations.add(n)
        elif (n.op == 'call_function' and str(n.target) == 'aten.fill.Scalar' and
              n.args[0] in allocations and all(u.op == 'output' for u in n.users)):
            fills.add(n)  # Full initialization returns exactly the allocation shape.
    if not all(n.users and set(n.users) <= fills for n in allocations):
        return set()
    return allocations | fills | {n for n in sizes if n.users and set(n.users) <= allocations}


def preflight_budget(module, inputs, max_elements):
    """Return checked/unavailable; propagate proven budget violations.

    Fake execution is isolated from real input storage/state. Unsupported fake
    kernels and data-dependent extents cannot prove safety and are reported.
    """
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode, UnsupportedFakeTensorException, UnsupportedOperatorException, DynamicOutputShapeException, DataDependentOutputException
    from torch.utils._pytree import tree_map
    check_value_budget(inputs, max_elements)
    terminal_reads = (_terminal_quantized_reads(module, inputs, max_elements) |
                      _initialized_allocation_budget(module, inputs, max_elements))
    placeholders = [n for n in module.graph.nodes if n.op == 'placeholder']
    if len(placeholders) != len(inputs):
        raise ValueError('preflight input arity mismatch')
    checked_inputs = tuple(None if n.users and set(n.users) <= terminal_reads else v
                           for n, v in zip(placeholders, inputs))
    for node in module.graph.nodes:
        if node.op == 'call_function' and str(node.target) in META_GAPS:
            if str(node.target) in UNIQUE_TARGETS and _terminal_tuple(node):
                continue
            # Explicitly unavailable, never a safety proof. Runtime budget
            # checks remain active; dynamic shape generation requires checked.
            return {'status': 'unavailable', 'reason': META_GAPS[str(node.target)]}
    repeat_extents = _input_repeat_counts(module, inputs)
    input_scalars = _input_scalars(module, inputs)
    mode = FakeTensorMode(allow_non_fake_inputs=False)
    try:
        with mode:
            fake_inputs = tree_map(lambda x: mode.from_tensor(x) if isinstance(x, torch.Tensor) else x, checked_inputs)
            budgeted_interpreter(module, max_elements, terminal_bounds=True, repeat_extents=repeat_extents,
                                 terminal_reads=terminal_reads, input_scalars=input_scalars)(*fake_inputs)
        return {'status': 'checked'}
    except (UnsupportedFakeTensorException, UnsupportedOperatorException,
            DynamicOutputShapeException, DataDependentOutputException) as exc:
        return {'status': 'unavailable', 'reason': type(exc).__name__ + ': ' + str(exc)[:300]}


from contextvars import ContextVar
from contextlib import contextmanager

_active_budget = ContextVar('ab_element_budget', default=None)


@contextmanager
def generation_budget(max_elements):
    token = _active_budget.set(max_elements)
    try:
        yield
    finally:
        _active_budget.reset(token)


def check_generation_shape(shape):
    """Validate concrete dimensions before shared value samplers allocate."""
    import math
    shape = tuple(shape)
    if any(type(d) is not int or d < 0 for d in shape):
        raise ValueError('generation shape requires nonnegative integer dimensions')
    budget = _active_budget.get()
    if budget is not None and math.prod(shape) > budget:
        raise ValueError(f'generation shape exceeds seed element budget: {math.prod(shape)} > {budget}')
    return shape


def check_generation_value(value):
    import torch
    budget = _active_budget.get()
    if budget is None:
        return
    if isinstance(value, torch.Tensor):
        if value.numel() > budget:
            raise ValueError(f'generation tensor exceeds seed element budget: {value.numel()} > {budget}')
    elif isinstance(value, (tuple, list)):
        for child in value:
            check_generation_value(child)
    elif isinstance(value, dict):
        for child in value.values():
            check_generation_value(child)


def preflight_operator(op, args, kwargs):
    import torch
    if _active_budget.get() is None:
        return {'status': 'not_requested'}
    from torch._subclasses.fake_tensor import FakeTensorMode, UnsupportedFakeTensorException, UnsupportedOperatorException, DynamicOutputShapeException, DataDependentOutputException
    from torch.utils._pytree import tree_map
    check_generation_value((args, kwargs))
    _check_observer_extents(op, args, kwargs)
    _check_batch_norm_channels(op, args, kwargs)
    _check_gather_coordinates(op, args, kwargs, _active_budget.get())
    if op == torch.ops.aten._fused_dropout.default:
        # Activation and byte mask both have the input shape, even at p=0.
        # Avoid fake decomposition's division by zero, not real dispatch.
        x = args[0] if args else kwargs['self']
        check_generation_shape(tuple(x.shape))
        return {'status': 'checked', 'reason': 'dropout_output_and_mask_match_input'}
    if str(op) == 'aten._scaled_mm.default':
        spec = _scaled_output(op, args, kwargs)
        if spec is not None:
            check_generation_shape(spec[1])
            return {'status': 'checked', 'reason': 'scaled_matrix_extent'}
    from .empty_family import TARGETS as QUANTIZED_ALLOCATIONS
    if str(op) in QUANTIZED_ALLOCATIONS:
        check_generation_shape(args[0] if args else kwargs['size'])
        return {'status': 'checked', 'reason': 'explicit_quantized_allocation_extent'}
    if str(op) in QUANTIZE_TARGETS:
        check_generation_value(_quantize_extent_source(op, args, kwargs))
        return {'status': 'checked', 'reason': 'shape_preserving_quantization'}
    if str(op) == 'aten.slice_inverse.default':
        check_generation_value(_inverse_view(args, kwargs))
        return {'status': 'checked', 'reason': 'inverse_view_source_layout'}
    if str(op) == 'aten._grouped_mm.default':
        spec = _grouped_output(op, args, kwargs)
        if spec is not None:
            check_generation_shape((spec[1][0], spec[2][0]))
            return {'status': 'checked', 'reason': 'batched_grouped_matrix_extent'}
    if op == torch.ops.aten.tensor_split.tensor_indices_or_sections:
        cuts = args[1] if len(args) > 1 else kwargs['tensor_indices_or_sections']
        if cuts.ndim == 1:
            return {'status': 'checked', 'reason': 'each_split_view_bounded_by_input'}
        return {'status': 'unavailable', 'reason': 'scalar_section_count_requires_value'}
    if str(op) in FOREACH_COEFFICIENTS:
        op, args, kwargs = _foreach_shape_call(op, args, kwargs)
    if op == torch.ops.aten.segment_reduce.default:
        _check_segment_offsets(args, kwargs)
        spec = _segment_shape(args, kwargs)
        if spec is not None:
            check_generation_shape(spec[1])
            return {'status': 'checked', 'reason': 'segment_lengths_output_shape'}
    if op == torch.ops.aten.where.default:
        condition = args[0] if args else kwargs['condition']
        check_generation_shape((condition.numel(), max(1, condition.ndim)))
        return {'status': 'checked', 'reason': 'coordinate_matrix_upper_bound'}
    if str(op) in UNIQUE_TARGETS:
        for _, shape, _ in _unique_bounds(op, args, kwargs):
            check_generation_shape(shape)
        return {'status': 'checked', 'reason': 'unique_output_upper_bounds'}
    bound = _selection_bound(op, args, kwargs)
    if bound is not None:
        check_generation_shape(bound[1])
        return {'status': 'checked', 'reason': 'value_independent_output_bound'}
    # Torch 2.9.1 Meta dispatch is absent for quantized allocation and its
    # grouped-mm Meta rule rejects fp16 although the CPU kernel accepts it.
    # Do not treat these known preflight gaps as real execution failures.
    if str(op) in META_GAPS:
        return {'status': 'unavailable', 'reason': META_GAPS[str(op)]}
    mode = FakeTensorMode(allow_non_fake_inputs=False)
    try:
        with mode:
            fake_args, fake_kwargs = tree_map(lambda x: mode.from_tensor(x) if isinstance(x, torch.Tensor) else x, (args, kwargs))
            check_generation_value(op(*fake_args, **fake_kwargs))
        return {'status': 'checked'}
    except (UnsupportedFakeTensorException, UnsupportedOperatorException,
            DynamicOutputShapeException, DataDependentOutputException) as exc:
        # Not a safety proof; real-result validation remains mandatory.
        return {'status': 'unavailable', 'reason': type(exc).__name__}
