import pytest

from autofusex.server.seed_compat import (classify_seed, check_compatibility,
                                           client_capabilities, normalize_capabilities)


def test_classifies_legacy_and_profile_aware_seeds():
    assert classify_seed('E' + '0' * 26).protocol == 'EF'
    req = classify_seed('B001' + '0' * 13)
    assert req.protocol == 'AB' and req.profile_code == '001' and req.shape_mode == 'dynamic'
    assert classify_seed('A' + '0' * 26).profile_code == '000'


def test_old_client_is_rejected_before_execution():
    req = classify_seed('B001' + '0' * 13)
    error = check_compatibility(req, {'protocols': {'EF': 1}, 'profiles': {}, 'client_version': '0.1.0'})
    assert error['code'] == 'unsupported_seed_protocol'


def test_profile_and_minimum_version_are_checked():
    req = classify_seed('B001' + '0' * 13)
    error = check_compatibility(req, {'protocols': {'AB': 1}, 'profiles': {}, 'client_version': '0.1.0'})
    assert error['code'] == 'unsupported_seed_profile'


@pytest.mark.parametrize(('version', 'compatible'), [('0.13.10', False), ('0.14.0', False),
                                                    ('0.14.1', True), ('0.14.1+git.abc', True),
                                                    ('0.14.1rc1', False)])
def test_current_client_advertises_the_registered_profile_digest(monkeypatch, version, compatible):
    from autofusex.contracts.profile import metadata
    monkeypatch.setattr(metadata, 'version', lambda package: version)
    capabilities = client_capabilities()
    assert capabilities['client_version'] == version
    assert capabilities['protocols'] == {'EF': 1, 'AB': 1}
    assert set(capabilities['profiles']) == {'000', '001'}
    req = classify_seed('B001' + '0' * 13)
    result = check_compatibility(req, capabilities)
    if compatible:
        assert result is None
    else:
        assert result['code'] == 'client_version_too_old'
        assert check_compatibility(classify_seed('E' + '0' * 26), capabilities) is None


def test_unknown_profile_is_rejected_even_if_protocol_is_supported():
    req = classify_seed('BZZZ' + '0' * 13)
    error = check_compatibility(req, client_capabilities())
    assert error['code'] == 'unsupported_seed_profile'


def test_capability_payload_is_strict_and_legacy_is_empty():
    assert normalize_capabilities(None)['protocols'] == {'EF': 1}
    with pytest.raises(ValueError):
        normalize_capabilities({'protocols': {'AB': '1'}})


@pytest.mark.parametrize('dynamic', [False, True])
@pytest.mark.parametrize('profile_code', ['000', '001'])
def test_extended_seeds_use_the_replay_profile(dynamic, profile_code):
    from autofusex.workloads.fuzz.nnsmith.v3.profiles import get_profile
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed

    seed = ABSeed.create(7, dynamic=dynamic, profile_code=profile_code, max_attempts=101)
    profile = get_profile(profile_code)
    capabilities = {**client_capabilities(), 'client_version': profile.min_client_version}
    for token in (str(seed), seed.old_short, seed.identity_token):
        req = classify_seed(token)
        assert req.shape_mode == ('dynamic' if dynamic else 'static')
        assert (req.profile_code, req.profile_version, req.profile_digest) == (
            profile.code, profile.version, profile.digest)
        assert check_compatibility(req, capabilities) is None
        assert check_compatibility(req, normalize_capabilities(None))['code'] == 'unsupported_seed_protocol'


@pytest.mark.parametrize('token', [None, 'A1-!', 'A0W10', 'A0e30', 'A000' + '0' * 13])
def test_classifier_rejects_unreplayable_ab_encodings(token):
    with pytest.raises(ValueError):
        classify_seed(token)
