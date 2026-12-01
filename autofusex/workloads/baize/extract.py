"""Static extraction of Baize Torch model factories; never executes source code."""
import ast
import builtins
import hashlib
import symtable

VERSION = 1


class SkippedFramework(ValueError):
    """A recognized framework outside the Torch-only import scope."""


def environment_before(tree, function, statement):
    """Record literal assignments in execution order; reject conditional settings."""
    values = {}
    candidates = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    candidates += function.body[:function.body.index(statement)]
    for node in candidates:
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                receiver = child.func.value
                if ((isinstance(receiver, ast.Attribute) and receiver.attr == 'environ')
                        or child.func.attr in {'putenv', 'unsetenv'}):
                    raise ValueError('environment mutation requires a conversion rule')
        settings = [child for child in ast.walk(node) if isinstance(child, ast.Subscript)
                    and isinstance(child.value, ast.Attribute) and child.value.attr == 'environ'
                    and isinstance(child.ctx, ast.Store)]
        if not settings:
            continue
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or node.targets[0] is not settings[0]:
            raise ValueError('conditional environment settings require separate variants')
        try:
            name, value = ast.literal_eval(settings[0].slice), ast.literal_eval(node.value)
        except (ValueError, TypeError):
            raise ValueError('dynamic environment setting requires a conversion rule') from None
        if not isinstance(name, str) or not isinstance(value, str):
            raise ValueError('environment settings must be strings')
        values[name] = value
    return values


def globals_used(node):
    table = symtable.symtable(ast.unparse(node), '<baize>', 'exec')
    def collect(table):
        result = {s.get_name() for s in table.get_symbols() if s.is_referenced() and s.is_global()}
        for child in table.get_children():
            result.update(collect(child))
        return result
    return collect(table) - set(dir(builtins))


def names(node, context):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, context)}


def extract(source):
    # Some repository files have blank lines before their BOM.
    tree = ast.parse(source.lstrip('\ufeff\r\n'))
    calls = []
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef):
            continue
        for call in ast.walk(function):
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'run_af'
                    and any(k.arg == 'framework' and isinstance(k.value, ast.Constant)
                            and k.value.value == 'pytorch' for k in call.keywords)):
                calls.append((function, call))
    if not calls:
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.add((node.module or '').split('.')[0])
        if 'tensorflow' in modules and not modules.intersection({'torch', 'torch_npu'}):
            raise SkippedFramework('已跳过：TensorFlow 用例；当前仅导入 Torch 用例')
        raise ValueError('no explicit PyTorch run_af entry')
    if len(calls) != 1:
        raise ValueError('multiple run_af calls need separate variants')
    function, call = calls[0]
    statement = next(n for n in function.body if any(child is call for child in ast.walk(n)))
    if not isinstance(statement, (ast.Assign, ast.Expr)):
        raise ValueError('run_af inside control flow requires a conversion rule')
    environment = environment_before(tree, function, statement)
    for node in function.body[function.body.index(statement) + 1:]:
        if any(isinstance(n, ast.Attribute) and n.attr in {'environ', 'putenv', 'unsetenv'} for n in ast.walk(node)):
            raise ValueError('environment changes after execution require a conversion rule')
    keywords = {k.arg: k.value for k in call.keywords}
    inputs = call.args[0] if call.args else keywords.get('inputs_param')
    model = call.args[1] if len(call.args) > 1 else keywords.get('build_graph')
    if inputs is None or model is None:
        raise ValueError('missing model or inputs')
    config = call.args[6] if len(call.args) > 6 else keywords.get('config_dict', ast.Constant(None))
    needed = names(inputs, ast.Load) | names(model, ast.Load) | names(config, ast.Load)
    selected = []
    for node in reversed(function.body[:function.body.index(statement)]):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(not isinstance(target, ast.Name) and names(target, ast.Load) & needed for target in targets):
                raise ValueError('input dependency is modified in place')
        writes = names(node, ast.Store)
        if not writes & needed:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and names(node, ast.Load) & needed:
                raise ValueError('input or model mutation requires a conversion rule')
            continue
        if not isinstance(node, ast.Assign) or not all(isinstance(t, ast.Name) for t in node.targets):
            raise ValueError('input dependency uses control flow or mutation')
        selected.insert(0, node)
        needed = (needed - writes) | names(node.value, ast.Load)
    if needed & {arg.arg for arg in function.args.args}:
        raise ValueError('inputs depend on harness arguments')
    result = ast.Return(value=ast.Dict(keys=[ast.Constant('model'), ast.Constant('parameters'), ast.Constant('config')],
                                     values=[model, inputs, config]))
    factory = ast.FunctionDef(name='create_baize_case',
        args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=selected + [result], decorator_list=[])
    ast.fix_missing_locations(factory)
    definitions = {}
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            definitions[node.name] = node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    definitions[target.id] = node
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                key = alias.asname or (alias.name.split('.')[0] if isinstance(node, ast.Import) else alias.name)
                definitions[key] = node
    pending = globals_used(factory)
    retained = {}
    while pending:
        key = pending.pop()
        if key in retained:
            continue
        node = definitions.get(key)
        if node is None:
            raise ValueError('unresolved dependency: ' + key)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or '']
            if any(m.split('.')[0] not in {'torch', 'numpy', 'math', 'operator', 'functools', 'typing', 'collections'} for m in modules):
                raise ValueError('unsupported dependency: ' + ', '.join(modules))
        retained[key] = node
        pending.update(globals_used(node) - retained.keys())
    nodes = sorted({id(n): n for n in retained.values()}.values(), key=lambda n: n.lineno)
    code = ast.unparse(ast.Module(body=nodes + [factory], type_ignores=[])) + '\n'
    # Original bytes and provenance are stored separately from executable identity.
    return {'converter_version': VERSION, 'code': code, 'environment': environment,
            'fingerprint': hashlib.sha256(code.encode()).hexdigest(),
            'source_sha256': hashlib.sha256(source.encode()).hexdigest()}
