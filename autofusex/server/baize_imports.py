"""Shared import assets with contributor provenance. Never executes Python."""
from autofusex.server import db as read_db
import base64
import hashlib
import json
import re
import sqlite3
import time
from pathlib import PurePosixPath

from autofusex.client.artifacts import atomic
from autofusex.workloads.baize.assets import register, put_bytes


def directory(store, principal):
    return store.dir / 'baize' / 'shared'


def upload(store, principal, body):
    principal.require_write()
    root = directory(store, principal)
    try:
        raw = base64.b64decode(body['data'], validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError('invalid base64 source') from exc
    record = register(root, body['path'], raw)
    key = hashlib.sha256((record['path'] + ':' + record['source_sha256']).encode()).hexdigest()
    record['import_key'] = key
    record['contributors'] = [principal.user_id]
    record['uploaded_at'] = time.time_ns() // 1000000
    record['uploaded_by'] = principal.user_id
    enrich(root, record)
    db = index(root)
    updated = False
    try:
        with db:
            db.execute('BEGIN IMMEDIATE')
            if record['state'] == 'extracted':
                same_name = read_db.fetch_one(db, 'baize_imports.upload.1', "SELECT record FROM imports WHERE state='extracted' AND json_extract(record,'$.name')=? ORDER BY key LIMIT 1", (record['name'],))
                if same_name:
                    old = json.loads(same_name[0])
                    if old['source_sha256'] == record['source_sha256']:
                        return dict(old, duplicate=True)
                    key = record['import_key'] = old['import_key']
                    record['updated_at'] = record['uploaded_at']
                    record['updated_by'] = principal.user_id
                    updated = True
                existing = read_db.fetch_one(db, 'baize_imports.upload.2', "SELECT record FROM imports WHERE state='extracted' AND json_extract(record,'$.source_sha256')=? ORDER BY key LIMIT 1", (record['source_sha256'],))
                if existing and not updated:
                    return dict(json.loads(existing[0]), duplicate=True)
            save_record(db, record)
            atomic(root / 'records' / (key + '.json'), record)
    finally:
        db.close()
    return dict(record, updated=True) if updated else record


def save_record(db, record):
    previous = read_db.fetch_one(db, 'baize_imports.save_record.1', 'SELECT record FROM imports WHERE key=?', (record['import_key'],))
    contributors = set(record.get('contributors', []))
    if previous:
        old = json.loads(previous[0])
        contributors.update(old.get('contributors', []))
        for field in ('uploaded_at', 'uploaded_by'):
            if field in old:
                record[field] = old[field]
    record['contributors'] = sorted(contributors)
    db.execute('INSERT OR REPLACE INTO imports VALUES (?,?,?,?)',
               (record['import_key'], record['path'], record['state'], json.dumps(record)))


def enrich(root, record):
    record['name'] = PurePosixPath(record['path']).stem
    if record.get('extraction_sha256'):
        from autofusex.workloads.baize.features import source_features
        path = root / 'extracted' / record['extraction_sha256'] / 'factory.py'
        record['features'] = source_features(path.read_text())
    else:
        record['features'] = dict(basis='source', ops=[], dtypes=[], shapes=[])


def index(root):
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / 'index.sqlite', timeout=30)
    try:
        db.execute('BEGIN IMMEDIATE')
        db.execute('CREATE TABLE IF NOT EXISTS imports (key TEXT PRIMARY KEY, path TEXT NOT NULL, state TEXT NOT NULL, record TEXT NOT NULL)')
        db.execute('CREATE INDEX IF NOT EXISTS imports_state ON imports(state,key)')
        db.execute("CREATE INDEX IF NOT EXISTS imports_source ON imports(json_extract(record,'$.source_sha256')) WHERE state='extracted'")
        db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY)')
        if not read_db.fetch_one(db, 'baize_imports.index.1', "SELECT 1 FROM metadata WHERE key='migrated'"):
            for path in sorted((root / 'records').glob('*.json')):
                save_record(db, json.loads(path.read_text()))
            db.execute("INSERT INTO metadata VALUES ('migrated')")
        if not read_db.fetch_one(db, 'baize_imports.index.2', "SELECT 1 FROM metadata WHERE key='shared-v1'"):
            owners = {}
            core = root.parent.parent / 'core.db'
            if core.exists():
                with sqlite3.connect(core) as users:
                    owners = {hashlib.sha256(row[0].encode()).hexdigest(): row[0]
                              for row in read_db.fetch_all(users, 'baize_imports.index.5', 'SELECT user_id FROM users')}
            for legacy in sorted(root.parent.iterdir()):
                if not re.fullmatch('[0-9a-f]{64}', legacy.name) or not legacy.is_dir():
                    continue
                for path in sorted((legacy / 'records').glob('*.json')):
                    record = json.loads(path.read_text())
                    for section, field, filename in (('sources', 'source_sha256', 'original.py'),
                                                      ('extracted', 'extraction_sha256', 'factory.py')):
                        digest = record.get(field)
                        if digest is None:
                            continue
                        if not re.fullmatch('[0-9a-f]{64}', digest):
                            raise ValueError('invalid legacy asset digest')
                        raw = (legacy / section / digest / filename).read_bytes()
                        if hashlib.sha256(raw).hexdigest() != digest:
                            raise ValueError('legacy asset checksum mismatch')
                        destination = root / section / digest / filename
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        put_bytes(destination, raw)
                    if legacy.name in owners:
                        record['contributors'] = [owners[legacy.name]]
                    save_record(db, record)
                    atomic(root / 'records' / (record['import_key'] + '.json'), record)
            db.execute("INSERT INTO metadata VALUES ('shared-v1')")
        if not read_db.fetch_one(db, 'baize_imports.index.3', "SELECT 1 FROM metadata WHERE key='library-v4'"):
            for (raw,) in read_db.fetch_all(db, 'baize_imports.index.4', 'SELECT record FROM imports'):
                record = json.loads(raw)
                enrich(root, record)
                save_record(db, record)
                atomic(root / 'records' / (record['import_key'] + '.json'), record)
            db.execute("INSERT INTO metadata VALUES ('library-v4')")
        db.commit()
        return db
    except Exception:
        db.close()
        raise


def listing(store, principal, *, after='', limit=100, q='', state='', page=1, sort='desc', user='', op='', dtype='', category='', keys_only=False):
    import shlex
    if not 1 <= limit <= 200 or len(q) > 256 or page < 1 or sort not in {'asc', 'desc'}:
        raise ValueError('invalid import filters')
    db = index(directory(store, principal))
    try:
        clauses, args = ["state='extracted'"], []
        fields = {'name': "json_extract(record,'$.name')", 'path':'path',
                  'user':"json_extract(record,'$.contributors')", 'op':"json_extract(record,'$.features.ops')",
                  'dtype':"json_extract(record,'$.features.dtypes')", 'shape':"json_extract(record,'$.features.shapes')",
                  'category':"json_extract(record,'$.features.categories')", 'status':'state', 'source':"'baize'"}
        def term(field, value, negative=False):
            if field not in fields:
                raise ValueError('unsupported Baize search field: ' + field)
            values = value.split(',')
            if field in {'user','op','dtype','category'}:
                condition = 'EXISTS (SELECT 1 FROM json_each(' + fields[field] + ') WHERE value IN (' + ','.join('?' for _ in values) + '))'
            elif field in {'status','source'}:
                condition = fields[field] + ' IN (' + ','.join('?' for _ in values) + ')'
            else:
                condition = '(' + ' OR '.join('instr(lower(' + fields[field] + '),lower(?))>0' for _ in values) + ')'
            clauses.append(('NOT ' if negative else '') + '(' + condition + ')')
            args.extend(values)
        for field,value in (('status',state),('user',user),('op',op),('dtype',dtype),('category',category)):
            if value: term(field,value)
        for token in shlex.split(q):
            negative=token.startswith('-');token=token[1:] if negative else token
            field,sep,value=token.partition(':')
            term(field if sep else 'path',value if sep else token,negative)
        where=' AND '.join(clauses)
        if keys_only:
            return {'case_keys':['B:'+r[0] for r in read_db.fetch_all(db, 'baize_imports.listing.5', 'SELECT key FROM imports WHERE '+where+' ORDER BY key', args)]}
        total=read_db.fetch_one(db, 'baize_imports.listing.2', 'SELECT count(*) FROM imports WHERE '+where, args)[0]
        counts=dict(read_db.fetch_all(db, 'baize_imports.counts', "SELECT state,count(*) FROM imports WHERE state='extracted' GROUP BY state"))
        facets={field:[r[0] for r in read_db.fetch_all(db, 'baize_imports.listing.3', 'SELECT DISTINCT value FROM imports,json_each('+fields[field]+") WHERE state='extracted' ORDER BY value")] for field in ('user','op','dtype','category')}
        direction='DESC' if sort=='desc' else 'ASC'
        ordered=" ORDER BY CAST(json_extract(record,'$.uploaded_at') AS INTEGER) "+direction+',key '+direction
        offset=(page-1)*limit
        if after:
            keys=[r[0] for r in read_db.fetch_all(db, 'baize_imports.listing.4', 'SELECT key FROM imports WHERE '+where+ordered, args)]
            if after not in keys: raise ValueError('invalid import cursor')
            offset=keys.index(after)+1
        rows=read_db.fetch_all(db, 'baize_imports.listing.1', 'SELECT record FROM imports WHERE '+where+ordered+' LIMIT ? OFFSET ?', [*args,limit,offset])
        items=[json.loads(row[0]) for row in rows]
        return dict(items=items,total=total,counts=counts,facets=facets,page=page,page_size=limit,total_pages=(total+limit-1)//limit,
                    next_cursor=items[-1]['import_key'] if items and offset+limit<total else None)
    finally:
        db.close()


def register_for_retest(store, principal, keys):
    """Register selected shared assets without running their factory on the server."""
    from autofusex.server.ingest import Ingestor, validate_case
    selected = [key for key in keys if key.startswith('B:')]
    if not selected:
        return
    root = directory(store, principal)
    db = index(root)
    cases = []
    try:
        for key in dict.fromkeys(selected):
            row = read_db.fetch_one(db, 'baize_imports.register_for_retest.1', "SELECT record FROM imports WHERE key=? AND state='extracted'", (key[2:],))
            if row is None:
                # Existing externally registered Baize cases remain usable.
                if read_db.fetch_one(store.reader(), 'baize_imports.register_for_retest.2', 'SELECT 1 FROM cases WHERE case_key=?', (key,)):
                    continue
                raise ValueError('Baize case not found: ' + key)
            record = json.loads(row[0])
            code = (root/'extracted'/record['extraction_sha256']/'factory.py').read_text()
            if hashlib.sha256(code.encode()).hexdigest() != record['extraction_sha256']:
                raise ValueError('Baize factory checksum mismatch')
            features = record['features']
            cases.append(validate_case(dict(case_key=key, case_source='baize_torch',
                graph_fingerprint=record['specification_sha256'], shape_count=1,
                op_types=features['ops'], dtypes=features['dtypes'], external_ref=record['path'],
                features={'op_display':features.get('op_display', []), 'op_category':features.get('categories', [])},
                spec=dict(format='baize-factory/1', code=code, sha256=record['extraction_sha256'],
                          fingerprint=record['specification_sha256'], features=features,
                          environment=record.get('environment', {}), path=record['path']))))
    finally:
        db.close()
    ingestor = Ingestor(store)
    with store.write() as conn:
        for case in cases:
            ingestor._case(conn, case, store.setting(conn, 'perf.tie_threshold'))
