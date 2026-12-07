"""Compiler environment identity for reusable coverage observations."""
import hashlib
import json


FIELDS = ('cann', 'autofuse_binary', 'codegen_binary', 'torch_npu', 'triton')


def environment_key(environment):
    if not isinstance(environment, dict):
        return None
    if not all(environment.get(k) for k in ('cann', 'autofuse_binary', 'torch_npu')):
        return None
    value = {k: environment.get(k) for k in FIELDS}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
