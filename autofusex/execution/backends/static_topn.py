"""Optional process-local adaptation of static TopN compiler scheduling."""
import ast
import copy
import importlib
import inspect
import logging
import os
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor

MODULE = 'torch_npu._inductor.ascendc.compiler._compiler'
_original = {}
_prepared = {}
_lock = threading.RLock()


def enabled():
    return os.environ.get('AFX_STATIC_TOPN_OVERLAP', '1').lower() not in {'0', 'false', 'off'}


def transform(source):
    """Recognize one explicit TopN block; unknown layouts fail before execution."""
    tree = ast.parse(textwrap.dedent(source))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError('expected one function')
    fn = tree.body[0]
    if fn.decorator_list:
        raise ValueError('decorated compiler entry')
    matches = []
    for node in ast.walk(fn):
        body = getattr(node, 'body', None)
        if not isinstance(body, list):
            continue
        for i, stmt in enumerate(body[:-1]):
            if not isinstance(stmt, ast.With) or len(stmt.body) != 1:
                continue
            assign = stmt.body[0]
            if not (isinstance(assign, ast.Assign) and len(assign.targets) == 1
                    and isinstance(assign.targets[0], ast.Name) and assign.targets[0].id == 'lib_wrapper'
                    and isinstance(assign.value, ast.Call) and isinstance(assign.value.func, ast.Name)
                    and assign.value.func.id == 'compile_wrapper'):
                continue
            if not any(isinstance(x, ast.Constant) and x.value == 'BuildKernelWrapperTopn'
                       for x in ast.walk(stmt)):
                continue
            loop = body[i + 1]
            if not (isinstance(loop, ast.For) and isinstance(loop.iter, ast.Name)
                    and loop.iter.id == 'tiling_infos' and not loop.orelse):
                raise ValueError('TopN loop changed')
            if any(isinstance(x, (ast.Return, ast.Yield, ast.YieldFrom, ast.Break, ast.Continue))
                   for x in ast.walk(loop)):
                raise ValueError('early exit in TopN loop')
            if any(isinstance(x, ast.Name) and x.id == 'lib_wrapper' for x in ast.walk(loop)):
                raise ValueError('device loop depends on wrapper')
            if any(isinstance(x, ast.Name) and x.id.startswith('_afx_topn_') for x in ast.walk(fn)):
                raise ValueError('adapter name collision')
            writes = {x.id for x in ast.walk(loop) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}
            reads = {x.id for x in ast.walk(assign.value) if isinstance(x, ast.Name)}
            if writes & reads:
                raise ValueError('wrapper arguments depend on device loop')
            matches.append((body, i, stmt, loop))
    if len(matches) != 1:
        raise ValueError('expected exactly one static TopN block')
    body, i, wrapper, loop = matches[0]
    wrapper = copy.deepcopy(wrapper)
    wrapper.body[0] = ast.Return(value=wrapper.body[0].value)
    helper = ast.parse('def _afx_topn_wrapper():\n    pass').body[0]
    helper.body = [wrapper]
    region = ast.parse('with _afx_topn_executor(max_workers=1) as _afx_topn_pool:\n'
                       '    _afx_topn_future = _afx_topn_pool.submit(_afx_topn_wrapper)\n'
                       '    pass\n'
                       '    lib_wrapper = _afx_topn_future.result()').body[0]
    region.body[1] = loop
    body[i:i + 2] = [helper, region]
    return ast.fix_missing_locations(tree)


def prepare(original):
    tree = transform(inspect.getsource(original))
    namespace = dict(original.__globals__, _afx_topn_executor=ThreadPoolExecutor)
    exec(compile(tree, inspect.getsourcefile(original) or '<afx-topn>', 'exec'), namespace)
    result = namespace[original.__name__]
    if inspect.signature(result) != inspect.signature(original):
        raise ValueError('compiler signature mismatch')
    return result


class CompilerEntry:
    """Pickleable entry: adaptation runs inside the actual compile worker."""
    def __init__(self, module=MODULE):
        self.module = module

    def __call__(self, *args, **kwargs):
        with _lock:
            module = importlib.import_module(self.module)
            original = _original.get(self.module)
            if original is None:
                original = module.compile_ascendc
                if isinstance(original, CompilerEntry):
                    raise RuntimeError('original compiler unavailable')
                _original[self.module] = original
            if self.module not in _prepared and enabled():
                try:
                    _prepared[self.module] = prepare(original)
                except Exception as exc:
                    # Preparation only: no compiler tasks or partial artifacts exist.
                    _prepared[self.module] = original
                    logging.getLogger(__name__).warning(
                        'AFX static TopN adaptation unavailable; retaining original compiler: %s', exc)
            function = _prepared.get(self.module, original) if enabled() else original
        # Never retry real compiler failures: executor exit joins both branches.
        return function(*args, **kwargs)


def install():
    if not enabled():
        return False
    with _lock:
        try:
            module = importlib.import_module(MODULE)
            if not isinstance(module.compile_ascendc, CompilerEntry):
                _original[MODULE] = module.compile_ascendc
                module.compile_ascendc = CompilerEntry()
            return True
        except Exception as exc:
            logging.getLogger(__name__).warning('AFX static TopN adapter not installed: %s', exc)
            return False
