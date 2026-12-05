import json
from pathlib import Path
import subprocess
import sys

from autofusex.workloads.fuzz.nnsmith.operator_metadata import (
    BY_TARGET, CATALOG_VERSION, CURRENT_BY_TARGET, OPERATORS, VERSIONS,
)


def test_approved_scope_is_versioned_and_legacy_targets_remain_addressable():
    assert CATALOG_VERSION == 2
    assert len(OPERATORS) == len(CURRENT_BY_TARGET) == 975
    assert len(VERSIONS[1]) == 368
    assert len(set(CURRENT_BY_TARGET) & {r.target for r in VERSIONS[1]}) == 354
    assert 'aten.absolute.default' in BY_TARGET
    assert 'aten.absolute.default' not in CURRENT_BY_TARGET
    assert all(r.display_name and r.category != 'Nrom' for r in OPERATORS)


def test_every_frozen_model_uses_authoritative_presentation():
    from autofusex.workloads.fuzz.nnsmith.aten_catalog import RULES
    assert [r.target for r in RULES] == [r.target for r in VERSIONS[1]]
    for rule in RULES:
        meta = BY_TARGET[rule.target]
        assert (rule.display_name, rule.category) == (meta.display_name, meta.category)
    assert BY_TARGET['aten.select_copy.int'].display_name == 'select'
    assert BY_TARGET['aten.squeeze_copy.dim'].category == 'Squeeze'


def test_metadata_filter_and_source_reporting_agree_for_new_targets():
    from autofusex.workloads.fuzz.generation.operator_catalog import normalize_ops, matches_ops, operator_metadata
    from autofusex.workloads.fuzz.generation.categories import OP_CATEGORY
    for target in ('aten.mm.default', 'aten.native_dropout.default', 'aten.arange.start_step'):
        row = CURRENT_BY_TARGET[target]
        assert matches_ops(target, normalize_ops(target))
        assert matches_ops(target, normalize_ops(row.display_name))
        assert matches_ops(target, normalize_ops(row.category))
        assert operator_metadata('torch.ops.' + target) == {
            'display_names': [row.display_name], 'categories': [row.category]}
        assert OP_CATEGORY[target] == row.category


def test_catalog_is_available_without_execution_dependencies():
    code = '''
import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'nnsmith', 'numpy', 'z3'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from autofusex.workloads.fuzz.nnsmith.operator_metadata import OPERATORS
from autofusex.workloads.fuzz.generation.operator_catalog import operator_metadata
assert len(OPERATORS) == 975
assert operator_metadata('aten.mm.default')['categories'] == ['MatMul']
'''
    subprocess.run([sys.executable, '-c', code], check=True)


def test_exact_filters_and_reporting_preserve_both_seed_catalogs():
    from autofusex.workloads.fuzz.generation.operator_catalog import matches_ops, normalize_ops, operator_metadata
    for target, row in BY_TARGET.items():
        assert normalize_ops(target) == (target,)
        assert matches_ops(target, (target,))
        assert operator_metadata('torch.ops.' + target) == {
            'display_names': [row.display_name], 'categories': [row.category]}


def test_metadata_is_included_in_wheel_package_data(tmp_path):
    import shutil
    import zipfile
    root = Path(__file__).parents[2]
    # Build offline from a disposable source copy, not the live checkout.
    source = tmp_path / 'src'
    source.mkdir()
    for name in ('pyproject.toml', 'README.md'):
        shutil.copy(root / name, source / name)
    for package in ('autofusex', 'afx'):
        shutil.copytree(root / package, source / package, ignore=shutil.ignore_patterns('__pycache__'))
    subprocess.run([sys.executable, '-m', 'pip', '--disable-pip-version-check', 'wheel', '--no-index',
                    '--no-deps', '--no-build-isolation', '--wheel-dir', str(tmp_path), '.'],
                   cwd=source, check=True, capture_output=True, text=True)
    wheel, = tmp_path.glob('*.whl')
    member = 'autofusex/workloads/fuzz/nnsmith/operators.json'
    with zipfile.ZipFile(wheel) as archive:
        payload = archive.read(member)
    assert payload == (root / member).read_bytes()
    assert all(set(row) == {'target', 'display_name', 'category'} for row in json.loads(payload)['operators'])
