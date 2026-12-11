"""Import-light filters for current and historical cases, not generation membership."""
from autofusex.workloads.fuzz.nnsmith.operator_metadata import BY_TARGET

RULES = tuple(BY_TARGET.values())

OP_ALIASES = {rule.target: rule.target for rule in RULES}
OP_ALIASES.update({rule.target.split('.')[1]: rule.target.split('.')[1] for rule in RULES})
OP_ALIASES.update({'Add':'add', 'Sub':'sub', 'Mul':'mul', 'Div':'div', 'ReLU':'relu',
                  'ReduceSum':'sum', 'ReduceMean':'mean', 'ReduceMin':'amin', 'ReduceMax':'amax',
                  'Transpose':'transpose', 'Reshape':'reshape', 'Clip':'clamp', 'Equal':'eq'})
OP_ALIASES.update({'core.'+k:v for k,v in tuple(OP_ALIASES.items()) if k[0].isupper()})
DISPLAY_NAMES = {}
for _rule in RULES:
    DISPLAY_NAMES.setdefault(_rule.display_name, []).append(_rule.target)
for _name in DISPLAY_NAMES:
    OP_ALIASES.setdefault(_name, _name)

CATEGORY_ALIASES = {rule.category.lower(): rule.category for rule in RULES}


def operator_metadata(op):
    """Shared display/category lookup for ATen identities and Torch source names."""
    from autofusex.workloads.fuzz.generation.categories import OP_CATEGORY
    name = op.removeprefix('torch.ops.').removeprefix('torch.')
    exact = BY_TARGET.get(name)
    if exact is not None:
        return {'display_names': [exact.display_name], 'categories': [exact.category]}
    packet = name.split('.')[1] if name.startswith('aten.') else name.split('.')[-1]
    packet = {'multiply':'mul', 'subtract':'sub', 'divide':'div', 'concat':'cat',
              'concatenate':'cat', 'absolute':'abs', 'negative':'neg'}.get(packet, packet)
    matches = [rule for rule in RULES if rule.target.split('.')[1] == packet]
    return {'display_names': sorted({rule.display_name for rule in matches}) or [packet],
            'categories': sorted({rule.category for rule in matches}) or [OP_CATEGORY.get(name, OP_CATEGORY.get(packet, 'Other'))]}


def normalize_ops(values):
    if values is None:
        return None
    if isinstance(values, str):
        values = values.split(',')
    result = []
    for value in values:
        value = str(value).strip()
        if not value:
            continue
        category = CATEGORY_ALIASES.get(value.lower())
        if value not in OP_ALIASES and category is None:
            raise ValueError(f'unknown op {value!r}; use a registered ATen target, packet, display name or category')
        canonical = category or OP_ALIASES[value]
        if canonical not in result:
            result.append(canonical)
    if not result:
        raise ValueError('--ops requires at least one operator')
    return tuple(result)


def matches_ops(op, accepted):
    if op in accepted or (op.startswith('aten.') and op.split('.')[1] in accepted):
        return True
    rule = BY_TARGET.get(op)
    return bool(rule and (rule.display_name in accepted or
                         any(value.lower() == rule.category.lower() for value in accepted)))
