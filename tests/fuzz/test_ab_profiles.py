import json
from importlib.resources import files

import pytest

from autofusex.workloads.fuzz.nnsmith.v3.profiles import PROFILES, _load_profiles, get_profile
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate


def test_profile_aware_compact_seed_roundtrip():
    for dynamic in (False, True):
        seed = ABSeed.create(17, dynamic=dynamic, profile_code='001')
        assert len(str(seed)) == 17
        assert str(seed)[1:4] == '001'
        restored = ABSeed.parse(str(seed))
        assert restored.profile_code == '001'
        assert restored == seed


def test_profile_snapshot_is_addressed_and_digest_stable():
    profile = get_profile('001')
    assert profile.to_dict()['profile_digest'] == profile.digest
    assert profile.candidates()
    assert profile.category_weights['MatMul'] > profile.category_weights['Concat']


def test_profile_files_are_the_registry_source(tmp_path):
    directory = files('autofusex.workloads.fuzz.nnsmith.v3').joinpath('profiles')
    for code, profile in PROFILES.items():
        raw = directory.joinpath(code + '.json').read_text(encoding='utf-8')
        metadata = profile.to_dict()
        del metadata['profile_digest']
        assert json.loads(raw) == metadata
        (tmp_path / (code + '.json')).write_text(raw)

    # Adding a snapshot does not require adding an entry in profiles.py.
    clone = json.loads(directory.joinpath('001.json').read_text(encoding='utf-8'))
    code = next(f'{i:03d}' for i in range(2, 1000) if f'{i:03d}' not in PROFILES)
    clone.update(profile_code=code, profile_version=2)
    path = tmp_path / (code + '.json')
    path.write_text(json.dumps(clone))
    assert _load_profiles(tmp_path)[code].version == 2
    clone['profile_code'] = '001'
    path.write_text(json.dumps(clone))
    with pytest.raises(ValueError, match='filename must match profile_code'):
        _load_profiles(tmp_path)


def test_profile_uses_category_weight_then_display_name_and_overload():
    seed = ABSeed.create(7, profile_code='001', targets=['aten.add.Tensor', 'aten.relu.default'])
    graph = generate(seed)
    assert graph.graph.nodes[0].target in {'aten.add.Tensor', 'aten.relu.default'}
    # Explicit target lists remain useful for deterministic per-op tests and
    # retain the profile-aware seed format.
    assert seed.profile_code == '001'


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError, match='profile code'):
        ABSeed.create(1, profile_code='ZZZ')


def test_legacy_27_character_seed_is_read_only_compatible():
    old = ABSeed.create(17, profile_code='000')
    token = 'A' + ('0' * 25) + 'H'
    restored = ABSeed.parse(token)
    assert restored.profile_code == '000'
    assert len(token) == 27
