"""Stable operator categories for reporting and filtering."""

from autofusex.workloads.fuzz.nnsmith.operator_metadata import BY_TARGET

_OP_CATEGORY = {target: row.category for target, row in BY_TARGET.items()}
# A packet may contain distinct categories. Prefer its default overload for
# legacy source-only records; exact ATen identities always retain their category.
for _target, _row in BY_TARGET.items():
    _packet = _target.split('.')[1]
    _OP_CATEGORY.setdefault(_packet, _row.category)
    if _target.endswith('.default'):
        _OP_CATEGORY[_packet] = _row.category

OP_CATEGORY = _OP_CATEGORY
SUPPORTED_CATEGORIES = tuple(sorted(set(_OP_CATEGORY.values())))


def categories(spec):
    import json
    graph = json.loads(spec.graph_json)
    result = {_OP_CATEGORY.get(node['op'], 'Other') for node in graph['nodes']}
    if graph.get('reduce_axis') is not None:
        result.add('Reduce')
    return tuple(sorted(result))
