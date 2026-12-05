"""Address-independent input alias topology for exact seed reconstruction."""


def signature(value):
    import torch
    objects, storages = {}, {}
    retained = []  # Sparse accessors create temporary Tensor wrappers.
    def visit(item):
        if isinstance(item, (torch.Tensor, list, tuple, dict)):
            identity = id(item)
            if identity in objects:
                return {'ref': objects[identity]}
            number = len(objects)
            objects[identity] = number
            retained.append(item)
        else:
            return {'scalar_type': type(item).__name__}
        result = {'object': number, 'kind': type(item).__name__}
        if isinstance(item, torch.Tensor):
            result.update(dtype=str(item.dtype), shape=list(item.shape), layout=str(item.layout))
            result.update(conjugate=item.is_conj(), negative=item.is_neg())
            if item.is_quantized:
                scheme = item.qscheme()
                quantizer = {'scheme': str(scheme)}
                if scheme in {torch.per_tensor_affine, torch.per_tensor_symmetric}:
                    quantizer.update(scale=item.q_scale(), zero_point=item.q_zero_point())
                else:
                    quantizer.update(axis=item.q_per_channel_axis(),
                                     scales=item.q_per_channel_scales().tolist(),
                                     zero_points=item.q_per_channel_zero_points().tolist())
                result['quantizer'] = quantizer
            if item.layout == torch.strided:
                storage = item.untyped_storage()._cdata
                result.update(storage=storages.setdefault(storage, len(storages)),
                              offset=item.storage_offset(), stride=list(item.stride()))
            elif item.layout == torch.sparse_coo:
                result.update(indices=visit(item._indices()), values=visit(item._values()))
            else:
                # Compressed layouts expose two index arrays and value storage.
                row = item.layout in {torch.sparse_csr, torch.sparse_bsr}
                result.update(compressed=visit(item.crow_indices() if row else item.ccol_indices()),
                              plain=visit(item.col_indices() if row else item.row_indices()),
                              values=visit(item.values()))
        elif isinstance(item, dict):
            result['items'] = [(repr(key), visit(child)) for key, child in item.items()]
        else:
            result['items'] = [visit(child) for child in item]
        return result
    return visit(value)


def check_compiled_aliases(expected, actual):
    """Compare the observable sharing relation, not private result layouts."""
    from collections import Counter

    def relations(tree):
        storage_counts = Counter()
        def visit(x, project):
            if isinstance(x, (list, tuple)):
                return [visit(v, project) for v in x]
            if not isinstance(x, dict):
                return x
            shared = False
            if 'storage' in x:
                if not project:
                    storage_counts[x['storage']] += 1
                shared = storage_counts[x['storage']] > 1
            return {k: visit(v, project) for k, v in x.items()
                    if shared or k not in {'offset', 'stride'}}
        visit(tree, False)
        return visit(tree, True)

    if relations(expected) != relations(actual):
        raise ValueError('compiled input-output alias topology mismatch')
