import base64
import hashlib
import json
import random
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution


def test_cached_seed_matches_original_encoding_streams_and_policies():
    for dynamic in [False, True]:
        seed=ABSeed.create(9,dynamic=dynamic,distributions={
            'default':Distribution('boundary_weighted',boundary_probability=.9),
            'scale':Distribution('categorical',weights=(1,2,3))})
        original=seed.identity_token
        assert seed.short == ('B0' if dynamic else 'A0') + base64.urlsafe_b64encode(seed.payload.encode()).decode().rstrip('=')
        assert ABSeed.parse(original) == seed
        assert seed.short is seed.short
        for i in range(100):
            stream='quant/scale/channel/'+str(i)
            digest=hashlib.sha256((original+':'+stream).encode()).digest()
            expected=random.Random(int.from_bytes(digest,'big'))
            actual=seed.rng(stream)
            assert [actual.random() for _ in range(5)] == [expected.random() for _ in range(5)]
        policies=json.loads(seed.payload)['distributions']
        for name in ['scale','other','default']:
            expected=Distribution.from_dict(policies.get(name,policies['default']))
            assert seed.policy(name)==expected
            assert seed.policy(name) is seed.policy(name)
        assert ABSeed.parse(str(seed))==seed


def test_cached_seed_remains_copyable():
    import copy
    seed=ABSeed.create(1,distributions={'scale':Distribution('categorical',weights=(1,2,3))})
    seed.policy('scale'); str(seed)
    rebuilt=copy.deepcopy(seed)
    assert rebuilt==seed and str(rebuilt)==str(seed)
    assert rebuilt.policy('scale')==seed.policy('scale')


def test_old_case_envelope_roundtrips_to_public_seed_with_stable_id():
    from autofusex.workloads.fuzz.nnsmith.v3.case_spec import decode, encode
    for dynamic in (False, True):
        seed = ABSeed.create(5, dynamic=dynamic)
        old_token = ('B1-' if dynamic else 'A1-') + base64.urlsafe_b64encode(seed.payload.encode()).decode().rstrip('=')
        old = json.dumps(dict(dialect='nnsmith-aten/ab', version=1, seed=old_token),
                         sort_keys=True, separators=(',', ':'))
        spec = decode(old)
        assert json.loads(encode(spec))['seed'] == seed.short
        assert spec.case_id == hashlib.sha256(old.encode()).hexdigest()
