"""Registration gates are distinct from runtime/backend validation."""
from autofusex.workloads.fuzz.nnsmith.operator_metadata import operators


def test_all_approved_targets_have_an_executable_family():
    from autofusex.workloads.fuzz.nnsmith.v3.registry import family_for
    approved = operators(2)
    assert len(approved) == 975
    missing = [op.target for op in approved if family_for(op.target) is None]
    assert missing == []


def test_frozen_and_current_metadata_are_separate_catalogs():
    old = {op.target for op in operators(1)}
    current = {op.target for op in operators(2)}
    assert len(old) == 368
    assert len(current) == 975
    assert old != current
    assert all(op.category != 'Nrom' for op in operators(2))
