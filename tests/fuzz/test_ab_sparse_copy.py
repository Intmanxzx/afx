import pytest


@pytest.mark.parametrize('layout', ['coo', 'csr', 'csc', 'bsr', 'bsc'])
def test_sparse_execution_copy_preserves_external_component_aliases(layout):
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.execution import isolated_copy, run
    from autofusex.workloads.fuzz.nnsmith.v3.alias_signature import signature
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    dense = torch.eye(4)
    sparse = (dense.to_sparse() if layout == 'coo' else
              getattr(dense, 'to_sparse_' + layout)(**({'blocksize': (2, 2)} if layout in {'bsr','bsc'} else {})))
    values = sparse._values() if layout == 'coo' else sparse.values()
    source = ([sparse, sparse], values)
    cloned = isolated_copy(source)
    assert signature(source) == signature(cloned)
    assert cloned[0][0] is cloned[0][1]
    def mutate(items, external):
        own = items[0]._values() if layout == 'coo' else items[0].values()
        own.add_(2)
        torch.testing.assert_close(own, external)
        return items[0].to_dense()
    result = run(ABSeed.create(1), mutate, source)
    torch.testing.assert_close(sparse.to_dense(), dense)
    torch.testing.assert_close(result, run(ABSeed.create(1), mutate, source))
    assert not torch.equal(result, dense)
