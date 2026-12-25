"""Idempotent platform upgrade delivery and progress reporting."""
import importlib.metadata
import json
import time
from autofusex.client.client_updates import _canonical_version


def progress(store):
    with store.connect() as db:
        row=db.execute("SELECT id,state,payload,result,created FROM operations WHERE kind='client.update' ORDER BY created DESC LIMIT 1").fetchone()
    if not row:return {'state':'idle'}
    state=row['state']
    version=json.loads(row['payload'])['version']
    result={}
    try: result=json.loads(row['result'] or '{}')
    except (TypeError, ValueError): result={}
    out=dict(state=state,version=version)
    if state in {'queued','running','activating'}:
        out.update(phase='upgrading', started_at=int((row['created'] or time.time())*1000))
    elif state in {'failed','needs_attention'}:
        out.update(phase='failed', error=str(result.get('message') or result.get('code') or '升级失败')[:500])
    elif state=='succeeded':
        out.update(phase='done')
    return out


def receive(store, version, request_id, index_url=None):
    version=_canonical_version(version)
    with store.connect() as db:
        busy=db.execute("SELECT id FROM operations WHERE kind='client.update' AND state IN ('queued','running','activating') LIMIT 1").fetchone()
    if busy:return 'upgrading'
    store.put('platform_update_request',request_id)
    payload=dict(version=version,package='autofusex')
    if isinstance(index_url,str) and index_url.startswith('https://'):
        payload['index_url']=index_url
    operation=store.submit('client.update',payload,'platform-update:'+str(request_id or version))
    with store.connect() as db:
        manifests = [json.loads(r[0]) for r in db.execute("SELECT manifest FROM environments WHERE state='ready'")]
    if _canonical_version(importlib.metadata.version('autofusex')) == version and all(m.get('afx_version') == version for m in manifests):
        store.state(operation['id'],'succeeded',dict(state='up_to_date',version=version))
        return 'up_to_date'
    return operation['state']
