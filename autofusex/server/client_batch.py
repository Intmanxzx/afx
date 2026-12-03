"""Bounded transport batches, preserving each operation's identity and commit."""
import json
from pydantic import ValidationError

from autofusex.server import client_access, retests, source_jobs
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
        elif op.get('kind') == 'source_result':
            body = op['body']
            if not isinstance(body.get('result'), dict):
                raise UploadError('invalid', 'invalid source result in batch')
            if 'job_id' in body:
                if not isinstance(body.get('job_id'), str) or not isinstance(body.get('lease_id'), str):
                    raise UploadError('invalid', 'invalid source job receipt in batch')
            elif not isinstance(body.get('spec'), dict) or not isinstance(body.get('request_key'), str):
                raise UploadError('invalid', 'invalid source result submission in batch')
        elif op.get('kind') == 'source_case':
            from autofusex.server.api_models import SourceBundle
            try:
                SourceBundle.model_validate(op['body'])
            except ValidationError as exc:
                raise UploadError('invalid', 'invalid source case in batch') from exc
        elif op.get('kind') == 'source_artifact':
            body = op['body']
            if not all(isinstance(body.get(k), str) for k in ('job_id', 'lease_id', 'path', 'data')):
                raise UploadError('invalid', 'invalid source artifact in batch')
            if len(body['data']) > 2 * 1024 * 1024:
                raise UploadError('invalid', 'source artifact exceeds batch limit')
        else:
            raise UploadError('invalid', 'unknown batch operation')
    if items > 100:
        raise UploadError('invalid', 'too many executions in batch')
    policy = client_access.read(store.dir)
    results = []
    for index, op in enumerate(operations):
        body = op['body']
        if op['kind'] == 'upload':
            path = '/api/client/executions'
        elif op['kind'] == 'complete':
            path = f"/api/client/retests/{op['task_id']}/complete"
        elif op['kind'] == 'source_result':
            path = (f"/api/source-jobs/{body['job_id']}/complete"
                    if body.get('job_id') else '/api/source-results')
        elif op['kind'] == 'source_case':
            path = '/api/source-cases'
        else:
            path = f"/api/source-jobs/{body['job_id']}/artifacts"
        try:
            if not client_access.allowed(store, principal, path, 'POST', body, policy):
                raise AuthError('client access denied')
            if op['kind'] == 'upload':
                data = ingestor.upload(principal, body, json.dumps(body).encode())
            elif op['kind'] == 'complete':
                data = retests.complete(store, principal, op['task_id'], dict(body))
            elif op['kind'] == 'source_result':
                if 'job_id' in body:
                    data = source_jobs.complete(store, principal, body['job_id'], dict(lease_id=body['lease_id'], result=body['result']))
                else:
                    data = source_jobs.record_result(store, principal, dict(
                        spec=body['spec'], result=body['result'],
                        request_key=body['request_key']))
            elif op['kind'] == 'source_case':
                data = source_jobs.register(store, principal, dict(case=body['case'], files=body['files']))
            else:
                data = source_jobs.artifact(store, principal, body['job_id'], dict(lease_id=body['lease_id'], path=body['path'], data=body['data']))
            results.append(dict(index=index, data=data))
        except (UploadError, IssueError, QueryTimeout) as exc:
            results.append(dict(index=index, error=dict(status=exc.status, code=exc.code, message=str(exc))))
        except AuthError as exc:
            results.append(dict(index=index, error=dict(status=403, code='forbidden', message=str(exc))))
        except PermissionError as exc:
            results.append(dict(index=index, error=dict(status=403, code='forbidden', message=str(exc))))
        except LookupError as exc:
            results.append(dict(index=index, error=dict(status=404, code='not_found', message=str(exc))))
        except ValueError as exc:
            results.append(dict(index=index, error=dict(status=400, code='invalid', message=str(exc))))
    return dict(results=results)
