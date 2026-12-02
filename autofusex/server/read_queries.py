"""Snapshot-safe public list responses using the shared bounded cache."""
from autofusex.server import db as read_db
import json
from autofusex.server.db import snapshot


def response(store, kind, parameters, compute):
    # These lists are public and independent of the principal. Authentication
    # and admission still run before this function; never use it for user data.
    conn = store.reader()
    with snapshot(conn):
        revision = read_db.fetch_one(conn, 'read_queries.response.1', 'SELECT revision FROM read_revision WHERE id=1')[0]
        # Restoring previously missing logs must invalidate discovery responses.
        content_version = read_db.fetch_one(conn, 'read_queries.response.2', 'SELECT revision FROM content.read_revision WHERE id=1')[0]
        key = (kind, revision, content_version, tuple(sorted(parameters.items())))
        def encode():
            data = compute()
            if parameters.get('view') in {'rows', 'count'}:
                data = dict(data, data_version=[revision, content_version])
            return json.dumps({'schema_version': 1, 'ok': True, 'data': data},
                              ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
        return store.response_cache.get(key, encode)
