"""Coalesce independent retest requests without sharing run/lease identities."""
import json
import logging
import time

from autofusex.client.platform_transport import APIError, UPLOAD_BUDGET, protocol_capabilities


class Deferred(Exception):
    pass


class BatchTransport:
    def __init__(self, api):
        self.api = api
        self.pending = {}
        self.responses = {}
        self.requests = {}
        self._protocol_capabilities = vars(api).get('_protocol_capabilities')

    def call(self, method, route, body=None, **kwargs):
        if method != 'POST' or not self._batchable(route):
            return self.api.call(method, route, body, **kwargs)
        key = (route, self._key(route, body))
        if key in self.responses:
            result = self.responses[key]
            if isinstance(result, Exception):
                raise result
            return result
        if route == '/api/client/executions':
            op = dict(kind='upload', body=body)
        elif route.startswith('/api/client/retests/'):
            op = dict(kind='complete', task_id=int(route.split('/')[-2]), body=body)
        elif route == '/api/source-cases':
            op = dict(kind='source_case', body=body)
        elif route == '/api/source-results':
            op = dict(kind='source_result', body=body)
        elif route.endswith('/complete'):
            op = dict(kind='source_result', body=dict(job_id=route.split('/')[3], **body))
        else:
            op = dict(kind='source_artifact', body=dict(job_id=route.split('/')[3], **body))
        self.pending[key] = self.requests.setdefault(key, op)
        raise Deferred()

    @staticmethod
    def _batchable(route):
        return (route == '/api/client/executions' or
                route == '/api/source-cases' or route == '/api/source-results' or
                (route.startswith('/api/client/retests/') and route.endswith('/complete')) or
                (route.startswith('/api/source-jobs/') and
                 (route.endswith('/complete') or route.endswith('/artifacts'))))

    @staticmethod
    def _key(route, body):
        if route == '/api/client/executions' or route in {'/api/source-cases', '/api/source-results'}:
            return body.get('request_key') or body.get('case', {}).get('case_key') or body.get('result', {}).get('execution_id')
        if route.startswith('/api/client/retests/'):
            return ('retest:' + route.split('/')[-2] + ':' + str(body.get('request_key', 'complete')))
        return (route + ':' + str(body.get('lease_id', '')) + ':' + str(body.get('path', 'result')))

    def flush(self):
        chunk = []
        for key, op in self.pending.items():
            candidate = chunk + [(key, op)]
            size = len(json.dumps(dict(operations=[o for _, o in candidate])).encode())
            items = sum(len(o['body'].get('items', [])) for _, o in candidate)
            if chunk and (len(candidate) > 16 or size > UPLOAD_BUDGET or items > 100):
                self._send(chunk)
                chunk = []
            chunk.append((key, op))
        if chunk:
            self._send(chunk)
        self.pending.clear()

    def _send(self, chunk):
        started = time.monotonic()
        try:
            result = self.api.call('POST', '/api/client/batch', dict(operations=[o for _, o in chunk]))
        except Exception as exc:
            for key, _ in chunk:
                self.responses[key] = exc
            return
        rows = result.get('results', [])
        if (len(rows) != len(chunk) or {r.get('index') for r in rows} != set(range(len(chunk)))):
            raise APIError(502, 'invalid_batch_response', 'incomplete batch response; retained for retry')
        for row in rows:
            if 'error' in row:
                error = row['error']
                value = APIError(error['status'], error['code'], error['message'])
            else:
                value = row['data']
            self.responses[chunk[row['index']][0]] = value
        logging.info('client batch delivered: uploads=%s completions=%s source_results=%s artifacts=%s elapsed=%.3fs',
                     sum(o['kind'] == 'upload' for _, o in chunk),
                     sum(o['kind'] == 'complete' for _, o in chunk),
                     sum(o['kind'] == 'source_result' for _, o in chunk),
                     sum(o['kind'] == 'source_artifact' for _, o in chunk),
                     time.monotonic() - started)


def deliver_calls(api, calls):
    """Deliver heterogeneous POST calls through the shared batch endpoint.

    ``calls`` contains ``(method, route, body)`` tuples. The order is retained
    inside each batch, so a source case/result/artifact sequence remains valid.
    Every response is replayable by its original idempotency or identity key.
    """
    if not calls:
        return []
    # The old source upload routes were removed. Do not fall back to them:
    # retain the local journal when the server needs an upgrade.
    capabilities = protocol_capabilities(api)
    if not isinstance(capabilities.get('client_batch'), dict):
        raise APIError(426, 'client_batch_required', 'server does not support unified client batch delivery')
    transport = BatchTransport(api)
    pending = list(enumerate(calls))
    values = {}
    while pending:
        deferred = []
        for index, (method, route, body) in pending:
            try:
                values[index] = transport.call(method, route, body)
            except Deferred:
                deferred.append((index, (method, route, body)))
        if not deferred:
            break
        transport.flush()
        pending = deferred
    return [values[index] for index in range(len(calls))]


def deliver(client, tasks, action):
    """Replay local coordination after each bulk response to persist its proof.

    Only the coordinator owns these connections. JournalAPI still sees each
    completion response, fences lease_lost, and retires the individual claim.
    """
    if not tasks:
        return 0
    if not journal_api(client.api):
        return sum(action(task) for task in tasks)
    original = client.api.api
    capabilities = protocol_capabilities(original)
    if not isinstance(capabilities.get('client_batch'), dict):
        return sum(action(task) for task in tasks)
    transport = BatchTransport(original)
    client.api.api = transport
    remaining = list(tasks)
    finished = 0
    errors = []
    try:
        # Upload phase, completion phase, then persist completion responses.
        while remaining:
            deferred = []
            for task in remaining:
                try:
                    finished += action(task)
                except Deferred:
                    deferred.append(task)
                except Exception as exc:
                    errors.append(exc)
            if not deferred:
                break
            transport.flush()
            remaining = deferred
        if errors:
            raise errors[0]
        return finished
    finally:
        client.api.api = original


def journal_api(api):
    # platform_retests may be executed with runpy as __main__; class identity
    # then differs from its normal import, despite using the same journal.
    return all(callable(getattr(type(api), name, None)) for name in
               ('pending', 'claim_more', 'expire')) and 'api' in vars(api)
