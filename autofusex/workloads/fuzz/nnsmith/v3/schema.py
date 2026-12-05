"""Lazy ATen schema inspection. No heuristic turns Tensor inputs into scalars."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Argument:
    name: str
    type_name: str
    keyword_only: bool
    has_default: bool
    default: object
    writes: bool


def inspect(target):
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import CURRENT_BY_TARGET
    if target not in CURRENT_BY_TARGET:
        raise ValueError('target outside approved catalog: ' + target)
    import torch
    _, name, overload = target.split('.')
    schema = getattr(getattr(torch.ops.aten, name), overload)._schema
    return tuple(Argument(a.name, str(a.type), a.kwarg_only,
                          a.has_default_value(), a.default_value,
                          bool(a.alias_info and a.alias_info.is_write))
                 for a in schema.arguments)


def parameter_kind(argument):
    """Return a generic kind only when both name and type establish semantics.

    None means family binding is required, not permission to silently skip it.
    """
    typ = argument.type_name
    if 'Tensor' in typ:
        return None
    if argument.name in {'dim', 'axis'} and typ in {'int', 'Optional[int]'}:
        return 'axis'
    if argument.name in {'dim', 'dims', 'axes'} and typ in {'List[int]', 'Optional[List[int]]'}:
        return 'axes'
    if argument.name == 'keepdim' and typ == 'bool':
        return 'keepdim'
    if argument.name == 'split_size' and typ == 'int':
        return 'split_size'
    # Strings, numeric bounds and dtype are op-specific. Schema does not
    # enumerate valid string choices or encode dtype-dependent legality.
    return None
