"""Select the execution that represents a case/chip in automatic clustering."""


def representative(heads, cfg):
    from autofusex.server.issues import failure_dimension, _timed
    anchor = heads.get(cfg['anchor'])
    candidates = [heads[b] for b in cfg['backends'] if b in heads]

    def priority(row):
        slow = _timed(row) and anchor is not None and _timed(anchor) and row['kernel_ns'] >= cfg['slowdown'] * anchor['kernel_ns']
        return (not (failure_dimension(row) or slow), row['backend'] != 'af-mlir', row['backend'] != 'af-legacy', row['backend'])

    return min(candidates, key=priority, default=None)
