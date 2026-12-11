import json
from dataclasses import replace
from importlib.resources import files

import pytest

from autofusex.workloads.fuzz.nnsmith.operator_metadata import CURRENT_BY_TARGET
from autofusex.workloads.fuzz.nnsmith.v3.profiles import PROFILES, _category_weights, _load_profiles, get_profile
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
    assert profile.category_weights.get('MatMul', 0) == 0
    assert all(op.category != 'MatMul' for op in profile.candidates())
    assert any(op.category == 'MatMul' for op in get_profile('000').candidates())


def test_profile_files_are_the_registry_source(tmp_path):
    directory = files('autofusex.workloads.fuzz.nnsmith.v3').joinpath('profiles')
    for code, profile in PROFILES.items():
        raw = directory.joinpath(code + '.json').read_text(encoding='utf-8')
        metadata = profile.to_dict()
        del metadata['profile_digest']
        config = json.loads(raw)
        config['category_weights'] = _category_weights(config)
        assert config == metadata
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


def test_category_count_labels_do_not_change_profile_identity():
    profile = get_profile('001')
    config = profile.to_dict()
    config['category_weights'] = {'Squeeze(1)': 8}
    assert _category_weights(config) == {'Squeeze': 8}
    assert replace(profile, category_weights=_category_weights(config)).digest == replace(
        profile, category_weights={'Squeeze': 8}).digest
    config['category_weights']['Squeeze'] = 8
    with pytest.raises(ValueError, match='duplicate profile category'):
        _category_weights(config)
    config['category_weights'] = {'Squeeze(3)': 8}
    with pytest.raises(ValueError, match=r'expected Squeeze\(1\)'):
        _category_weights(config)


def test_zero_category_weights_and_target_blacklist():
    profile = get_profile('001')
    disabled = {'MatMul', 'Random', 'Other', 'Factory'}
    assert all(profile.category_weights[category] == 0 for category in disabled)
    assert not disabled.intersection(op.category for op in profile.candidates())

    target = profile.candidates()[0].target
    excluded = replace(profile, excluded_targets=(*profile.excluded_targets, target))
    assert excluded.candidates() == tuple(op for op in profile.candidates() if op.target != target)
    for invalid in ({'Elementwise': -1}, {'Elementwise': 0}):
        with pytest.raises(ValueError, match='category weights'):
            replace(profile, category_weights=invalid)


def test_reclassified_targets_follow_their_computational_category_in_001():
    profile = get_profile('001')
    expected = {
        'aten._fused_rms_norm_backward.default': 'Norm',
        'aten.native_batch_norm_backward.default': 'Norm',
        'aten.native_layer_norm_backward.default': 'Norm',
        'aten._softmax_backward_data.default': 'Reduce',
    }
    eligible = {op.target for op in profile.candidates()}
    for target, category in expected.items():
        assert CURRENT_BY_TARGET[target].category == category
        assert profile.category_weights[category] > 0
        assert target not in profile.excluded_targets
        assert target in eligible
    assert CURRENT_BY_TARGET['aten.gelu_backward.default'].category == 'Elementwise'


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


def test_seed_uses_the_catalog_pinned_by_its_profile(monkeypatch):
    from autofusex.workloads.fuzz.nnsmith import operator_metadata as catalog
    from autofusex.workloads.fuzz.nnsmith.v3 import profiles

    # Use a small new catalog snapshot without changing the current catalog.
    included, excluded = 'aten.relu.default', 'aten.add.Tensor'
    future = replace(get_profile('001'), code='002', catalog_version=3)
    monkeypatch.setattr(catalog, 'VERSIONS', {**catalog.VERSIONS, 3: (CURRENT_BY_TARGET[included],)})
    monkeypatch.setattr(profiles, 'PROFILES', {**PROFILES, future.code: future})

    for targets in ([], [included]):
        seed = ABSeed.create(7, profile_code=future.code, targets=targets)
        assert json.loads(seed.payload)['catalog'] == 3
        assert ABSeed.parse(str(seed)) == seed
    with pytest.raises(ValueError, match='invalid target selection'):
        ABSeed.create(7, profile_code=future.code, targets=[excluded])
    assert ABSeed.create(7, profile_code='001', targets=[excluded])
