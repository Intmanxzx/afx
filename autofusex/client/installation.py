"""Use the invoking installation's AFX with registered runtime dependencies."""
import os
from pathlib import Path


def execution_env(env, manifest=None):
    from autofusex.execution.environment import runtime_environment
    if manifest is not None:
        from autofusex.client.execution_environment import managed_key
        env = {key: value for key, value in env.items() if not managed_key(key)}
        env.update(manifest['env'])
    result = runtime_environment(env)
    root = str(Path(__file__).resolve().parents[2])
    result['PYTHONPATH'] = os.pathsep.join([root, *filter(None, result.get('PYTHONPATH', '').split(os.pathsep))])
    return result
