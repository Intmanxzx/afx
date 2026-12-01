"""Conservative source features, not a substitute for captured graph metadata."""
import ast


def source_features(code):
    tree = ast.parse(code)
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                aliases[item.asname or item.name.split('.')[0]] = item.name
        elif isinstance(node, ast.ImportFrom):
            for item in node.names:
                aliases[item.asname or item.name] = (node.module or '') + '.' + item.name
    def target(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return target(node.value) + '.' + node.attr
        return ''
    ops, dtypes, shapes = set(), set(), set()
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        for fn in (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward'):
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    name = target(node.func)
                    if name.startswith(('torch.', 'torch_npu.')):
                        ops.add(name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if not isinstance(key, ast.Constant):
                    continue
                if key.value == 'dtype':
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        dtypes.add(value.value)
                    elif target(value).startswith('torch.'):
                        dtypes.add(target(value).removeprefix('torch.'))
                if key.value == 'shape':
                    shapes.add(ast.unparse(value)[:256])
    from autofusex.workloads.fuzz.generation.operator_catalog import operator_metadata
    metadata = [operator_metadata(op) for op in ops]
    categories = {category for item in metadata for category in item['categories']}
    display_names = {name for item in metadata for name in item['display_names']}
    return dict(basis='source', ops=sorted(ops), categories=sorted(c.lower() for c in categories),
                op_display=sorted(display_names), dtypes=sorted(dtypes), shapes=sorted(shapes))
