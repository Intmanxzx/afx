"""Task class and scheduling priority are independent of case identity."""
DEFAULT_PRIORITIES = {'verify': 100, 'regress': 80, 'retest': 50, 'fuzz': 0}


def validate_priority(value):
    if type(value) is not int or not 0 <= value <= 1000:
        raise ValueError('priority must be an integer from 0 to 1000')
    return value


def task_class(kind):
    return kind if kind in DEFAULT_PRIORITIES else 'retest'


def configured(home):
    from autofusex.client.store import Store
    values = Store(home).get('scheduling_priorities', {})
    return {kind: validate_priority(values.get(kind, default))
            for kind, default in DEFAULT_PRIORITIES.items()}
