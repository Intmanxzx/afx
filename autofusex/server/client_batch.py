"""Bounded transport batches, preserving each operation's identity and commit."""
import json
from pydantic import ValidationError

from autofusex.server import client_access, retests
from autofusex.server.auth import AuthError
from autofusex.server.db import QueryTimeout
from autofusex.server.ingest import UploadError, validate_request
from autofusex.server.issues import IssueError

MAX_OPERATIONS = 16


def execute(store, ingestor, principal, operations):
    principal.require_write()
    # Preflight the entire envelope before any write. Each inner request keeps
    # its existing durable idempotency key; interrupted batches may be replayed.
    if not isinstance(operations, list) or not 1 <= len(operations) <= MAX_OPERATIONS:
        raise UploadError('invalid', 'batch requires 1..16 operations')
    items = 0
    for op in operations:
        if not isinstance(op, dict) or not isinstance(op.get('body'), dict):
            raise UploadError('invalid', 'invalid batch operation')
        if op.get('kind') == 'upload':
            request = validate_request(op['body'])
            items += len(request['items'])
        elif op.get('kind') == 'complete':
            if type(op.get('task_id')) is not int or op['task_id'] < 1:
                raise UploadError('invalid', 'invalid batch task id')
            from autofusex.server.api_models import CompleteRetest
            try:
                CompleteRetest.model_validate(op['body'])
            except ValidationError as exc:
                raise UploadError('invalid', 'invalid completion in batch') from exc
        else:
            raise UploadError('invalid', 'unknown batch operation')
    if items > 100:
        raise UploadError('invalid', 'too many executions in batch')
    policy = client_access.read(store.dir)
    results = []
    for index, op in enumerate(operations):
        body = op['body']
        path = ('/api/client/executions' if op['kind'] == 'upload' else
                f"/api/client/retests/{op['task_id']}/complete")
        try:
            if not client_access.allowed(store, principal, path, 'POST', body, policy):
                raise AuthError('client access denied')
            if op['kind'] == 'upload':
                data = ingestor.upload(principal, body, json.dumps(body).encode())
            else:
                data = retests.complete(store, principal, op['task_id'], dict(body))
            results.append(dict(index=index, data=data))
        except (UploadError, IssueError, QueryTimeout) as exc:
            results.append(dict(index=index, error=dict(status=exc.status, code=exc.code, message=str(exc))))
        except AuthError as exc:
            results.append(dict(index=index, error=dict(status=403, code='forbidden', message=str(exc))))
    return dict(results=results)
