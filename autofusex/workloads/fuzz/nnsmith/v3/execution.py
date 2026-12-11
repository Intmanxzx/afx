"""CPU random execution envelope; seed replay does not consume global RNG."""
import copy


def isolated_copy(inputs):
    """Copy sparse components with the same storage memo as dense inputs."""
    import torch
    memo, retained, visited = {}, [], set()
    def prepare(value):
        if id(value) in visited:
            return
        visited.add(id(value))
        if isinstance(value, torch.Tensor) and value.layout != torch.strided:
            if value.layout == torch.sparse_coo:
                components = (value._indices(), value._values())
                retained.extend(components)
                indices, values = copy.deepcopy(components, memo)
                result = torch.sparse_coo_tensor(indices, values, value.shape,
                    dtype=value.dtype, device=value.device, is_coalesced=value.is_coalesced())
            elif value.layout in {torch.sparse_csr, torch.sparse_csc, torch.sparse_bsr, torch.sparse_bsc}:
                row = value.layout in {torch.sparse_csr, torch.sparse_bsr}
                components = (value.crow_indices() if row else value.ccol_indices(),
                              value.col_indices() if row else value.row_indices(), value.values())
                retained.extend(components)
                compressed, plain, values = copy.deepcopy(components, memo)
                result = torch.sparse_compressed_tensor(compressed, plain, values, size=value.shape,
                    dtype=value.dtype, device=value.device, layout=value.layout)
            else:
                raise ValueError('unsupported execution-copy layout: ' + str(value.layout))
            result.requires_grad_(value.requires_grad)
            memo[id(value)] = result
        elif isinstance(value, (list, tuple)):
            for child in value:
                prepare(child)
        elif isinstance(value, dict):
            for child in value.values():
                prepare(child)
    prepare(inputs)
    return copy.deepcopy(inputs, memo)


def run(seed, function, inputs):
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed.rng('execution/cpu').getrandbits(63))
        return function(*isolated_copy(inputs))


def observe(function, sink):
    """Capture post-call state inside run's isolated copy boundary."""
    def execute(*inputs):
        from .alias_signature import signature
        outputs = function(*inputs)
        sink['topology'] = signature((inputs, outputs))
        sink['inputs_after'] = inputs
        return outputs
    return execute
