"""Single, import-light source of operator identity and presentation metadata.

Catalog versions select targets, not executable generation semantics. Version 1
identifies the frozen E/F model set; version 2 is the approved 975-op scope.
"""
from dataclasses import dataclass
from importlib.resources import files
import json
from types import MappingProxyType


@dataclass(frozen=True)
class Operator:
    target: str
    display_name: str
    category: str


def _load():
    data = json.loads(files(__package__).joinpath('operators.json').read_text(encoding='utf-8'))
    if data['schema_version'] != 1:
        raise ValueError('unsupported operator metadata schema')
    rows = tuple(Operator(**row) for row in data['operators'])
    by_target = {row.target: row for row in rows}
    if len(rows) != len(by_target):
        raise ValueError('duplicate operator metadata target')
    for row in rows:
        if not row.target.startswith('aten.') or len(row.target.split('.')) != 3:
            raise ValueError('invalid ATen target: ' + row.target)
        if not row.display_name or not row.category:
            raise ValueError('missing operator metadata: ' + row.target)
    versions = {}
    for version, targets in data['versions'].items():
        if len(targets) != len(set(targets)) or not set(targets) <= by_target.keys():
            raise ValueError('invalid operator catalog membership')
        versions[int(version)] = tuple(by_target[target] for target in targets)
    return data['catalog_version'], MappingProxyType(by_target), MappingProxyType(versions)


CATALOG_VERSION, BY_TARGET, VERSIONS = _load()
OPERATORS = VERSIONS[CATALOG_VERSION]
CURRENT_BY_TARGET = MappingProxyType({row.target: row for row in OPERATORS})


def operators(version=CATALOG_VERSION):
    return VERSIONS[version]
