"""Local runtime provenance, not an external input to seed reconstruction."""
import hashlib
import platform
import sys
from pathlib import Path


def source_digest(root, paths):
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + bytes([0]) + path.read_bytes())
    return digest.hexdigest()


def runtime_evidence():
    import torch
    import nnsmith
    here = Path(__file__).resolve().parent
    dependency = Path(nnsmith.__file__).resolve().parent
    workload = here.parent.parent
    shared = [workload / 'generation' / 'sampling.py', workload / 'limits.py',
              here.parent / 'operator_metadata.py']
    return {
        'python': platform.python_version(), 'executable': sys.executable,
        'platform': platform.platform(), 'machine': platform.machine(),
        'torch': torch.__version__, 'torch_path': str(Path(torch.__file__).resolve()),
        'torch_threads': torch.get_num_threads(),
        'generator_path': str(here),
        'generator_sha256': source_digest(here, here.glob('*.py')),
        'shared_generation_sha256': source_digest(workload, shared),
        'catalog_sha256': hashlib.sha256((here.parent / 'operators.json').read_bytes()).hexdigest(),
        'nnsmith_path': str(dependency),
        'nnsmith_sha256': source_digest(dependency, dependency.rglob('*.py')),
        'device': 'cpu', 'npu_validated': False,
    }
