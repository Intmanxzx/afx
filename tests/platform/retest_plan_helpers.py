"""Submit individually selected test cases through the plan contract."""
from autofusex.server import retest_plans, retests


def queue_cases(store, principal, payload):
    body = dict(payload)
    if 'previous_batch' in body:
        source = {'previous_batch': body.pop('previous_batch')}
    else:
        source = {'cases': body.pop('case_keys')}
    cache = store.__dict__.setdefault('_fixture_plans', {})
    identity = (principal.user_id, body['request_key'], repr(source))
    if identity not in cache:
        cache[identity] = retest_plans.prepare(store, principal, source)['plan_id']
    return retests.create_manual(store, principal, dict(body, plan_id=cache[identity]))
