import pytest

from autofusex.workloads.baize.extract import extract
from autofusex.workloads.baize.assets import register, scan

SOURCE = '''
import torch
import numpy as np
import os
from libs.tools import set_timeout
os.system('DO NOT EXECUTE')
class Model(torch.nn.Module):
    def forward(self, x):
        return x + 1
@set_timeout(600)
def test_case(kernel_path, case_path, case_name, soc_version, device_id):
    os.system('DO NOT EXECUTE EITHER')
    size = 4
    inputs = {'x': {'shape': (size,), 'dtype': 'float32', 'data': np.zeros(size)}}
    config = {}
    result = run_af(inputs, Model(), device_id, case_path, case_name, soc_version, config, framework='pytorch')
    return result
'''


def test_extract_dependencies_without_harness():
    result = extract(SOURCE)
    code = result['code']
    compile(code, '<generated>', 'exec')
    assert 'size = 4' in code and 'np.zeros(size)' in code
    assert 'import numpy as np' in code
    assert 'DO NOT EXECUTE' not in code
    assert 'libs.tools' not in code and 'set_timeout' not in code


def test_cosmetic_changes_deduplicate():
    assert extract(SOURCE)['fingerprint'] == extract('# comment\n' + SOURCE)['fingerprint']
    assert extract('\ufeff' + SOURCE)['fingerprint'] == extract(SOURCE)['fingerprint']


def test_environment_order_is_preserved_without_execution():
    source = SOURCE.replace("os.system('DO NOT EXECUTE')", "os.environ['AUTOFUSE_FLAGS'] = 'first'")
    source = source.replace("    size = 4", "    os.environ['AUTOFUSE_FLAGS'] = 'second'\n    size = 4")
    result = extract(source)
    assert result['environment'] == {'AUTOFUSE_FLAGS': 'second'}
    assert 'environ' not in result['code']


def test_reject_tensorflow_and_nested_entry():
    with pytest.raises(ValueError, match='no explicit PyTorch'):
        extract(SOURCE.replace("framework='pytorch'", "framework='tensorflow'"))
    nested = SOURCE.replace('    result = run_af', '    if device_id:\n        result = run_af')
    with pytest.raises(ValueError, match='control flow'):
        extract(nested)


def test_tensorflow_is_skipped_but_mixed_torch_is_not(tmp_path):
    source = "import tensorflow as tf\ndef build_graph(x):\n    return tf.abs(x)\n"
    record = register(tmp_path, 'tf.py', source.encode())
    assert record['state'] == 'skipped'
    assert record['framework'] == 'tensorflow'
    record = register(tmp_path, 'mixed.py', ('import torch\n' + source).encode())
    assert record['state'] == 'unsupported'
    record = register(tmp_path, 'torch.py', ('import tensorflow as tf\n' + SOURCE).encode())
    assert record['state'] == 'extracted'


def test_assets_preserve_provenance_and_repeated_scan(tmp_path):
    source = tmp_path / 'input'
    source.mkdir()
    (source / 'a.py').write_text(SOURCE)
    (source / 'b.py').write_text(SOURCE)
    assets = tmp_path / 'assets'
    first = scan(assets, source)
    assert first == scan(assets, source)
    assert first['extracted'] == 2
    assert len(list((assets / 'sources').iterdir())) == 1
    assert len(list((assets / 'extracted').iterdir())) == 1
    assert [r['path'] for r in first['items']] == ['a.py', 'b.py']
    assert next((assets / 'sources').glob('*/original.py')).read_text() == SOURCE


def test_invalid_paths_and_failed_files(tmp_path):
    with pytest.raises(ValueError, match='path'):
        register(tmp_path, '../escape.py', SOURCE.encode())
    record = register(tmp_path, 'broken.py', b'def broken(')
    assert record['state'] == 'unsupported'
    assert (tmp_path / 'sources' / record['source_sha256'] / 'original.py').exists()


def test_inputs_preserve_data_and_dynamic_variants():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.baize.inputs import materialize
    parameters = {
        'static': {'shape': [1], 'dtype': 'int64', 'data': [7]},
        'dynamic': {'shape': [[2], [3]], 'dy_shape': [-1], 'dtype': 'bfloat16'},
    }
    first = materialize(parameters, 123)
    second = materialize(parameters, 123)
    assert len(first) == 2
    assert first[0][1].shape == (2,) and first[1][1].shape == (3,)
    assert first[0][1].dtype == torch.bfloat16
    assert first[0][0].item() == first[1][0].item() == 7
    for left, right in zip(first, second):
        assert all(torch.equal(a, b) for a, b in zip(left, right))


def test_materialized_graph_roundtrip(tmp_path):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.baize.materialize import capture
    path = tmp_path / 'factory.py'
    path.write_text(extract(SOURCE)['code'])
    result = capture(path, tmp_path / 'graphs')
    assert result['graphs'][0]['ops'] == ['aten.add.Tensor']
    graph = torch.export.load(tmp_path / 'graphs' / result['graphs'][0]['artifact'])
    inputs, kwargs = graph.example_inputs
    assert torch.equal(graph.module()(*inputs, **kwargs), torch.ones(4))


def test_web_import_is_shared_and_contributors_are_preserved(tmp_path):
    import base64
    from types import SimpleNamespace
    from autofusex.server.auth import Principal, ANONYMOUS, AuthError
    from autofusex.server.baize_imports import upload, listing
    store = SimpleNamespace(dir=tmp_path)
    alice, bob = Principal('alice', 'developer', 1), Principal('bob', 'developer', 2)
    body = dict(path='folder/test.py', data=base64.b64encode(SOURCE.encode()).decode())
    first = upload(store, alice, body)
    assert upload(store, alice, body) == dict(first, duplicate=True)
    assert len(listing(store, alice)['items']) == 1
    assert len(listing(store, bob)['items']) == 1
    shared = upload(store, bob, body)
    assert shared['duplicate'] is True
    assert shared['contributors'] == ['alice']
    assert upload(store, bob, dict(body, path='renamed.py'))['duplicate'] is True
    assert listing(store, bob)['total'] == 1
    assert 'duplicate' not in listing(store, bob)['items'][0]
    assert len(listing(store, ANONYMOUS)['items']) == 1
    with pytest.raises(AuthError):
        upload(store, ANONYMOUS, body)


def test_upload_http_and_large_source(tmp_path):
    import base64
    from fastapi.testclient import TestClient
    from autofusex.server.server import create_app
    from autofusex.server.store import Store
    from autofusex.server import auth
    store = Store(tmp_path)
    auth.add_user(store, 'alice', 'developer')
    headers = {'Authorization': 'Bearer ' + auth.issue_token(store, 'alice')}
    body = dict(path='case.py', data=base64.b64encode((SOURCE + '\n#' + 'x'*70000).encode()).decode())
    with TestClient(create_app(store)) as client:
        assert client.post('/api/baize/imports', json=body).status_code == 401
        response = client.post('/api/baize/imports', json=body, headers=headers)
        assert response.status_code == 200, response.text
        assert response.json()['data']['state'] == 'extracted'
        assert len(client.get('/api/baize/imports', headers=headers).json()['data']['items']) == 1


def test_library_migration_filters_and_pagination(tmp_path):
    import base64
    import json
    from types import SimpleNamespace
    from autofusex.server.auth import Principal
    from autofusex.server.baize_imports import upload, listing, directory
    store = SimpleNamespace(dir=tmp_path)
    user = Principal('alice', 'developer', 1)
    records = []
    for name in ('a.py', 'b.py', 'nested/c.py'):
        records.append(upload(store, user, dict(path=name, data=base64.b64encode((SOURCE+'\n# '+name).encode()).decode())))
    root = directory(store, user)
    (root / 'index.sqlite').unlink()
    first = listing(store, user, limit=2)
    assert first['total'] == 3 and first['counts'] == {'extracted': 3}
    second = listing(store, user, limit=2, after=first['next_cursor'])
    assert len(second['items']) == 1 and second['next_cursor'] is None
    assert len({i['import_key'] for i in first['items'] + second['items']}) == 3
    assert listing(store, user, q='NESTED')['items'][0]['path'] == 'nested/c.py'
    assert listing(store, user, state='skipped')['total'] == 0
    assert listing(store, user, q='%')['total'] == 0
    with pytest.raises(ValueError):
        listing(store, user, after='../bad')


def test_private_assets_migrate_to_shared_library(tmp_path):
    import hashlib
    import json
    from types import SimpleNamespace
    from autofusex.server.auth import Principal
    from autofusex.server.baize_imports import listing, directory
    store = SimpleNamespace(dir=tmp_path)
    alice = Principal('alice', 'developer', 1)
    bob = Principal('bob', 'developer', 2)
    old = tmp_path / 'baize' / hashlib.sha256(b'alice').hexdigest()
    record = register(old, 'legacy.py', SOURCE.encode())
    record['import_key'] = hashlib.sha256(('legacy.py:' + record['source_sha256']).encode()).hexdigest()
    (old / 'records').mkdir()
    (old / 'records' / (record['import_key'] + '.json')).write_text(json.dumps(record))
    assert listing(store, bob)['total'] == 1
    assert listing(store, alice)['total'] == 1
    shared = directory(store, bob)
    assert (shared / 'sources' / record['source_sha256'] / 'original.py').read_bytes() == SOURCE.encode()
    assert (old / 'sources' / record['source_sha256'] / 'original.py').exists()


def test_library_time_features_search_and_skip(tmp_path, monkeypatch):
    import base64
    from types import SimpleNamespace
    from autofusex.server.auth import Principal
    from autofusex.server import baize_imports as library
    store = SimpleNamespace(dir=tmp_path)
    user = Principal('alice', 'developer', 1)
    def upload(name, source, timestamp):
        monkeypatch.setattr(library.time, 'time_ns', lambda: timestamp * 1000000)
        return library.upload(store, user, dict(path=name, data=base64.b64encode(source.encode()).decode()))
    upload('old.py', SOURCE, 1000)
    upload('new.py', SOURCE.replace('return x + 1','return torch.abs(x)'), 2000)
    upload('tf.py', 'import tensorflow as tf', 3000)
    upload('broken.py', 'def broken(', 3500)
    result = library.listing(store,user,limit=1)
    assert result['total'] == 2 and result['total_pages'] == 2
    assert result['items'][0]['name'] == 'new'
    assert library.listing(store,user,limit=1,page=2)['items'][0]['name'] == 'old'
    assert library.listing(store,user,sort='asc')['items'][0]['name'] == 'old'
    assert library.listing(store,user,q='op:torch.abs dtype:float32 user:alice')['total'] == 1
    assert library.listing(store,user,q='-op:torch.abs')['total'] == 1
    assert result['counts'] == {'extracted': 2}
    assert upload('old.py',SOURCE,4000)['uploaded_at'] == 1000


def test_baize_replay_uses_shared_execution(tmp_path):
    from autofusex.workloads.baize.replay import execute_case
    extracted = extract(SOURCE)
    task = dict(case_key='B:test',backends=['cpu'],spec=dict(format='baize-factory/1',code=extracted['code'],sha256=extracted['fingerprint']))
    result = execute_case(task,tmp_path,'cpu')
    assert result['results'][0]['status']=='ok'
    assert result['results'][0]['shape_results'][0]['correctness']=='pass'
    assert result['manifest']['shape_count']==1


def test_same_name_updates_stable_case_and_failed_extract_keeps_previous(tmp_path):
    import base64
    from types import SimpleNamespace
    from autofusex.server.auth import Principal
    from autofusex.server.baize_imports import upload, listing
    store = SimpleNamespace(dir=tmp_path)
    alice, bob = Principal('alice','developer',1), Principal('bob','developer',2)
    def send(user,path,source):
        return upload(store,user,dict(path=path,data=base64.b64encode(source.encode()).decode()))
    first=send(alice,'folder/case.py',SOURCE)
    changed=SOURCE.replace('return x + 1','return torch.abs(x)')
    result=send(bob,'other/case.py',changed)
    assert result['updated'] is True
    assert result['import_key']==first['import_key']
    assert result['uploaded_at']==first['uploaded_at']
    assert result['updated_by']=='bob'
    assert result['source_sha256']!=first['source_sha256']
    assert result['features']['ops']==['torch.abs']
    assert listing(store,alice)['total']==1
    assert send(bob,'other/case.py',changed)['duplicate'] is True
    assert send(bob,'other/case.py','def broken(')['state']=='unsupported'
    current=listing(store,alice)['items'][0]
    assert current['source_sha256']==result['source_sha256']
    assert 'updated' not in current
