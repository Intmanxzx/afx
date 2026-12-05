"""Single executable-family registry, separate from presentation categories."""
from . import scalar_family, tensor_family, reduce_family, index_family
from . import elementwise_family, view_family, sort_family, norm_family, factory_family
from . import index_extra_family, optimizer_family, quantized_family
from . import observer_family, matrix_extra_family
from . import sparse_family, empty_family, einsum_family

FAMILIES = (einsum_family, scalar_family, tensor_family, reduce_family, index_family,
            elementwise_family, view_family, sort_family, norm_family, factory_family, index_extra_family, optimizer_family, quantized_family, observer_family, matrix_extra_family, sparse_family, empty_family)


def family_for(target):
    return next((family for family in FAMILIES if family.supports(target)), None)


def make_case(seed, target, *, reserve_dynamic_axis=False, dynamic_sizes=False, scalar_types=()):
    family = family_for(target)
    if family is None:
        raise ValueError('missing executable family: ' + target)
    import json
    from .validation import generation_budget
    with generation_budget(json.loads(seed.payload)['sampling']['max_elem_per_tensor']):
        if dynamic_sizes and family is scalar_family and target.startswith('aten.sort.'):
            return family.make_case(seed, target, dynamic_sizes=True)
        if dynamic_sizes and family in (index_family, norm_family, sort_family, reduce_family, factory_family, index_extra_family, empty_family):
            return family.make_case(seed, target, dynamic_sizes=True)
        if reserve_dynamic_axis and family is tensor_family:
            return family.make_case(seed, target, reserve_dynamic_axis=True)
        if dynamic_sizes and family is view_family and target in view_family.DYNAMIC_SIZE_TARGETS:
            return family.make_case(seed, target, dynamic_sizes=True)
        if (scalar_types or dynamic_sizes) and family is elementwise_family:
            return family.make_case(seed, target, scalar_types=scalar_types, dynamic_sizes=dynamic_sizes)
        return family.make_case(seed, target)
