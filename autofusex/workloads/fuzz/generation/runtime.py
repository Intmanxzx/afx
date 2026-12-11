"""Pinned dependency gate shared by generation and execution."""
import hashlib
from pathlib import Path

SOURCE_SHA256 = '053edee84dd8d5af1622620335373c6e272f33843c2568527ec21e1f24672794'
# The published post2 wheel reformats the E/F core without changing its AST.
# Keep the original E/F wire fingerprint even when executing that wheel.
POST2_CORE_SHA256 = '70e67003be34ebfbb748345ec5f29f37562555fd80fc86c009d0ca4a02c9b656'
POST2_EXTENSION_SHA256 = '6324605779491c7c667fa5b9a434f768b44fc81cf57b638b71968e7b9ce9822b'
Z3_VERSION = '4.12.2'
AB_EXTENSION_FILES = frozenset({'stateful.py', 'stateful_torch.py', 'einsum_sublist.py'})


def source_evidence(*, ab=False):
    import nnsmith
    import z3
    root = Path(nnsmith.__file__).resolve().parent
    digest, extensions = hashlib.sha256(), hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        name = path.relative_to(root).as_posix()
        selected = extensions if name in AB_EXTENSION_FILES else digest
        selected.update(name.encode() + bytes(1) + path.read_bytes())
    result = {'generator': 'nnsmith.graph_gen.model_gen', 'source_sha256': digest.hexdigest(),
              'z3': z3.get_version_string(), 'source_path': str(root)}
    if result['source_sha256'] not in {SOURCE_SHA256, POST2_CORE_SHA256} or result['z3'] != Z3_VERSION:
        raise ValueError(
            f'NNSmith dependency mismatch at {root}: source_sha256={result["source_sha256"]}, '
            f'z3={result["z3"]} (expected {Z3_VERSION}). '
            'Install the pinned AutofuseX NNSmith fork and remove stale PYTHONPATH entries.')
    if ab and extensions.hexdigest() != POST2_EXTENSION_SHA256:
        raise ValueError('A/B staged generation requires the published NNSmith 0.1.2.post2 stateful runtime')
    return result
