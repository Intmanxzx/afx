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
        if method != 'POST' or not (route == '/api/client/executions' or
                route.startswith('/api/client/retests/') and route.endswith('/complete')):
            return self.api.call(method, route, body, **kwargs)
        key = (route, body['request_key'])
        if key in self.responses:
            result = self.responses[key]
            if isinstance(result, Exception):
                raise result
            return result
        op = (dict(kind='upload', body=body) if route == '/api/client/executions' else
              dict(kind='complete', task_id=int(route.split('/')[-2]), body=body))
        self.pending[key] = self.requests.setdefault(key, op)
        raise Deferred()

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
        logging.info('retest batch delivered: uploads=%s completions=%s elapsed=%.3fs',
                     sum(o['kind'] == 'upload' for _, o in chunk),
                     sum(o['kind'] == 'complete' for _, o in chunk), time.monotonic() - started)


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
