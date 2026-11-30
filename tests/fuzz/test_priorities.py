import pytest
from autofusex.contracts.priorities import DEFAULT_PRIORITIES
from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger
from autofusex.server.ingest import _check_setting


def test_four_classes_claim_in_descending_priority(tmp_path):
    ledger = TaskLedger(tmp_path / 'tasks.sqlite')
    ids = {}
    for kind, priority in reversed(list(DEFAULT_PRIORITIES.items())):
        ids[kind] = ledger.enqueue_many([('F0SQR0WLFHGE5JG59LC7NA60RQ1', ExecutionConfig('cpu','cpu'), EvaluationConfig(),None)], priority=priority)[0]
        ledger.set_class([ids[kind]], kind)
    assert [ledger.claim()['id'] for _ in ids] == [ids[k] for k in DEFAULT_PRIORITIES]
    assert ledger.classes() == {v:k for k,v in ids.items()}


@pytest.mark.parametrize('value', [-1, 1001, True, 1.5, '80'])
def test_priority_settings_reject_invalid_values(value):
    with pytest.raises(ValueError):
        _check_setting('scheduling.priority.verify', value)


def test_priority_settings_allow_equal_or_reordered_classes():
    for value in [0, 50, 80, 100, 1000]:
        _check_setting('scheduling.priority.fuzz', value)
