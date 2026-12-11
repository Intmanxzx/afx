import pytest

from autofusex.server import auth, task_config
from autofusex.server.store import Store


def principals(tmp_path):
    store = Store(tmp_path)
    auth.add_user(store, 'admin', 'admin')
    auth.add_user(store, 'developer', 'developer')
    return store, auth.Principal('admin', 'admin', 1), auth.Principal('developer', 'developer', 2)


def test_profile_catalog_is_read_only_metadata():
    profiles = task_config.profiles()
    assert {item['profile_code'] for item in profiles} == {'000', '001'}
    for item in profiles:
        assert item['target_count'] > 0
        assert item['profile_digest']
        assert item['category_weights']
        assert item['dtype_weights']
        assert sum(item['category_counts'].values()) == item['target_count']


def test_profile_sampling_metadata_matches_effective_candidates():
    from autofusex.workloads.fuzz.nnsmith.v3.profiles import get_profile

    profile = get_profile('001')
    metadata = task_config.profile_metadata('001')
    sampling = metadata['category_sampling']
    categories = {row['category']: row for row in sampling['categories']}
    assert sampling['total_weight'] == sum(profile.category_weights[c] for c in metadata['category_counts'])
    assert sum(row['probability'] for row in categories.values()) == pytest.approx(1)
    assert categories['MatMul']['probability'] == 0
    assert not categories['MatMul']['operators']
    assert {target for row in categories.values() for op in row['operators'] for target in op['targets']} == {
        op.target for op in profile.candidates()}
    elementwise_count = categories['Elementwise']['display_name_count']
    assert metadata['configuration']['category_weights'][f'Elementwise({elementwise_count})'] == profile.category_weights['Elementwise']
    for category in ('Scatter', 'Select'):
        assert categories[category]['probability'] == 0
        assert not categories[category]['operators']
    assert 'category_sampling' not in task_config.profile_metadata('000')


def test_admin_profile_selection_is_global_and_validated(tmp_path):
    store, admin, developer = principals(tmp_path)
    assert task_config.selected_profile(store, developer) == '000'

    saved = task_config.put_profile(store, admin, '000')
    assert saved['config']['workload']['generation']['profile_code'] == '000'
    assert task_config.selected_profile(store, developer) == '000'
    assert task_config.get(store, developer)['config']['workload']['generation']['profile_code'] == '000'

    with pytest.raises(auth.AuthError):
        task_config.put_profile(store, developer, '001')
    with pytest.raises(ValueError, match='unsupported A/B profile code'):
        task_config.put_profile(store, admin, 'ZZZ')
    saved = task_config.put_profile(store, admin, '001')
    assert saved['config']['workload']['generation']['profile_code'] == '001'
    assert task_config.selected_profile(store, developer) == '001'
    assert task_config.default()['workload']['generation']['profile_code'] == '000'


def test_profile_config_requires_new_client_capability():
    result = {'config': task_config.default()}
    result['config']['workload']['generation']['profile_code'] = '001'
    with pytest.raises(task_config.ProfileCompatibilityError, match='does not support'):
        task_config.for_client(result, 'cleanup-v1,dump-v1')
    with pytest.raises(task_config.ProfileCompatibilityError, match='does not support'):
        task_config.for_client(result, 'profile-v1,client-version=0.14.1')
    with pytest.raises(task_config.ProfileCompatibilityError, match='too old'):
        task_config.for_client(result, 'profile-v1,ab-staged-v1,client-version=0.9.0')
    from autofusex.workloads.fuzz.nnsmith.v3.profiles import get_profile
    profile = get_profile('001')
    capabilities = 'cleanup-v1,dump-v1,profile-v1,ab-staged-v1,client-version=' + profile.min_client_version
    with pytest.raises(task_config.ProfileCompatibilityError, match='digest'):
        task_config.for_client(result, capabilities)
    compatible = task_config.for_client(result, capabilities + ',profile-001=' + profile.digest)
    assert compatible['config']['workload']['generation']['profile_code'] == '001'


def test_legacy_client_does_not_receive_profile_code():
    from autofusex.contracts.configuration import fingerprint

    result = {'config': task_config.default()}
    generation = result['config']['workload']['generation']
    old = task_config.for_client(result, 'cleanup-v1,dump-v1')
    assert old['config']['workload']['generation'] == {
        key: value for key, value in generation.items() if key != 'profile_code'
    }
    assert old['revision'] == fingerprint(old['config'])
    assert generation['profile_code'] == '000'
    new = task_config.for_client(result, 'cleanup-v1,dump-v1,profile-v1')
    assert new['config']['workload']['generation']['profile_code'] == '000'


def test_legacy_task_fields_remain_readable_but_profile_is_overlaid(tmp_path):
    store, admin, developer = principals(tmp_path)
    legacy = task_config.default()
    legacy['workload']['generation'].update({'shape_mode': 'dynamic', 'dtype_mode': 'float32'})
    task_config.put(store, admin, {'config': legacy}, administrator=True)
    task_config.put_profile(store, admin, '000')

    visible = task_config.get(store, developer)['config']
    assert visible['workload']['generation']['profile_code'] == '000'
    assert visible['workload']['generation']['shape_mode'] == 'dynamic'
    assert visible['workload']['generation']['dtype_mode'] == 'float32'


def test_production_campaign_requires_staged_for_ab(tmp_path):
    from autofusex.contracts.execution import EvaluationConfig, ExecutionConfig
    from autofusex.workloads.fuzz.scheduling.campaign import initialize
    from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger

    ledger = TaskLedger(tmp_path / 'queue')
    with pytest.raises(ValueError, match='requires staged scheduling'):
        initialize(ledger, [ExecutionConfig('cpu', 'cpu')], EvaluationConfig(), 1,
                   profile_code='001')
