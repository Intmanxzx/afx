"""FastAPI HTTP transport for the AutofuseX platform."""
from __future__ import annotations
from autofusex.server import db as read_db

import re
import json
import inspect
import socket
import threading
import time
from importlib import resources
from typing import Optional
from typing_extensions import Annotated

import uvicorn
from fastapi import FastAPI, Request, Depends, Query, Path as PathParam, BackgroundTasks
from fastapi.exceptions import RequestValidationError
from fastapi.security import HTTPBearer
from fastapi.responses import Response, JSONResponse, FileResponse
from starlette.exceptions import HTTPException
from starlette.concurrency import run_in_threadpool

from autofusex.server import accounts
from autofusex.server import feedback
from autofusex.server import issues
from autofusex.server import knowledge
from autofusex.server import ops
from autofusex.server import profile
from autofusex.server import queries
from autofusex.server import regression
from autofusex.server import retests
from autofusex.server import search
from autofusex.server import api_models as m
from autofusex.server.auth import (ANONYMOUS, AuthError, authenticate, authenticate_session,
                                   create_session, revoke_session, set_password, user_has_password, verify_password)
from autofusex.server.ingest import Ingestor, UploadError, check_stats, update_settings
from autofusex.server.store import Store
from autofusex.server.read_cache import ReadCache

MAX_UPLOAD_BODY = 2 * 1024 * 1024
MAX_BODY = 64 * 1024
MAX_HEARTBEAT_BODY = 1024 * 1024
MAX_CONCURRENT = 16
MAX_AGGREGATE_CONCURRENT = 4

QueryValue = Annotated[Optional[str], Query(pattern=r"^[A-Za-z0-9_.:/+<>=-]{1,256}$")]
QueryText = Annotated[Optional[str], Query(min_length=1, max_length=256, pattern=r"^[^\x00-\x1f\x7f]+$")]
# Comma-separated visual selections can exceed the search text limit.
QuerySelection = Annotated[Optional[str], Query(min_length=1, max_length=4096, pattern=r"^[^\x00-\x1f\x7f]+$")]
RequiredValue = Annotated[str, Query(pattern=r"^[A-Za-z0-9_.:/+<>=-]{1,256}$")]


STATIC_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
       "font-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'")
_STATIC_NAME = re.compile(r"^[a-z0-9_-]{1,40}\.(html|js|css|svg)$")


def _static(name: str):
    if not _STATIC_NAME.match(name):
        return None
    try:
        data = resources.files("autofusex.server").joinpath("static", name).read_bytes()
    except (FileNotFoundError, OSError):
        return None
    return data, STATIC_TYPES["." + name.rsplit(".", 1)[1]]


_INDEX_CACHE: dict = {}
# The only static files index.html references by a literal name that _versioned_index rewrites
# to a content-hashed query string; only these may be cached as immutable (see _serve_static).
# app.js imports its submodules (router.js, page-*.js, ...) by plain relative path from inside
# its own source text, which this function never touches, so those files keep a stable URL and
# must stay revalidate-on-every-request or a browser could run stale code after a deploy.
_HASHED_ASSETS = ("bootstrap.js", "app.css", "favicon.svg")


def _versioned_index(html: bytes) -> bytes:
    """Reference assets by content hash so CDN/browser caches can never serve a stale script."""
    import hashlib
    assets = {asset: _static(asset) for asset in _HASHED_ASSETS}
    key = (hashlib.sha256(html).hexdigest(), tuple(
        (asset, hashlib.sha256(found[0]).hexdigest()[:12] if found else None)
        for asset, found in assets.items()))
    if key not in _INDEX_CACHE:
        out = html
        for asset, digest in key[1]:
            if digest:
                out = out.replace(f'"{asset}"'.encode(), f'"{asset}?v={digest}"'.encode())
        _INDEX_CACHE.clear()
        _INDEX_CACHE[key] = out
    return _INDEX_CACHE[key]


class RateLimiter:
    """Token bucket per (principal, class)."""

    def __init__(self, per_minute: int):
        self.rate = per_minute / 60.0
        self.capacity = float(per_minute)
        self.buckets: dict = {}
        self.lock = threading.Lock()

    def allow(self, key) -> bool:
        now = time.monotonic()
        with self.lock:
            tokens, last = self.buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens < 1:
                self.buckets[key] = (tokens, now)
                return False
            self.buckets[key] = (tokens - 1, now)
            if len(self.buckets) > 10_000:
                self.buckets.clear()
            return True


class HTTPError(Exception):
    def __init__(self, status: int, code: str, message: str, headers=None):
        super().__init__(message)
        self.status, self.code, self.headers = status, code, headers or {}



def _error(code, message, details=None):
    error = {'code': code, 'message': message}
    if details:
        error.update(details)
    return {'schema_version': 1, 'ok': False, 'error': error}


def _success(data):
    return {'schema_version': 1, 'ok': True, 'data': data}


def _rate_key(request, principal):
    if not principal.anonymous:
        return principal.token_id
    peer = request.client.host if request.client else ''
    forwarded = request.headers.get('X-Forwarded-For')
    if forwarded and peer in ('127.0.0.1', '::1'):
        peer = forwarded.split(',')[0].strip()[:64]
    return 'ip:' + peer


bearer = HTTPBearer(auto_error=False)


def identity(request: Request, credentials=Depends(bearer)):
    header = request.headers.get('Authorization')
    if header is not None:
        try:
            return authenticate(request.app.state.store, header)
        except AuthError as exc:
            raise HTTPError(401, 'unauthorized', str(exc)) from None
    session = request.cookies.get('afx_session')
    if session:
        try:
            return authenticate_session(request.app.state.store, session)
        except AuthError:
            return ANONYMOUS
    return ANONYMOUS


def writer(principal=Depends(identity)):
    if principal.anonymous:
        raise HTTPError(401, 'unauthorized', 'Bearer token required')
    principal.require_write()
    return principal


def administrator(principal=Depends(writer)):
    principal.require_admin()
    return principal


def data(body):
    # Preserve omission vs explicit null and unknown extension fields for idempotency.
    return body.model_dump(exclude_unset=True)


def create_app(store: Store, read_pool=None) -> FastAPI:
    app = FastAPI(title='AutofuseX Platform API', version='1', docs_url=None, redoc_url=None,
                  redirect_slashes=False)
    app.state.store = store
    ingestor = Ingestor(store)
    from autofusex.server.classification_jobs import RefreshJobs
    refresh_jobs = RefreshJobs(store)
    app.add_event_handler('startup', refresh_jobs.start)
    @app.on_event('startup')
    def resume_testdev_classification():
        from autofusex.server import testdev
        testdev.resume_background(store)
    slots = threading.BoundedSemaphore(MAX_CONCURRENT)
    aggregate_slots = threading.BoundedSemaphore(MAX_AGGREGATE_CONCURRENT)
    overview_cache = ReadCache(max_entries=128, max_bytes=32 * 1024 * 1024, size=len)
    read_limit, upload_limit = RateLimiter(600), RateLimiter(1200)
    application_limit, application_global_limit, receipt_limit = RateLimiter(3), RateLimiter(30), RateLimiter(60)

    @app.middleware('http')
    async def transport(request: Request, call_next):
        if not slots.acquire(blocking=False):
            return JSONResponse(_error('busy', 'server busy'), 503, headers={'Retry-After': '2'})
        try:
            length = request.headers.get('Content-Length')
            if request.headers.get('Transfer-Encoding'):
                raise HTTPError(411, 'length_required', 'chunked bodies are not accepted; send Content-Length')
            if length is not None and not length.isdigit():
                raise HTTPError(400, 'invalid', 'invalid Content-Length')
            path = request.url.path
            plog_upload = path.startswith('/api/client/testdev/plog-requests/') and path.endswith('/upload')
            limit = (300 * 1024 * 1024 if plog_upload else
                     16 * 1024 * 1024 if path in {'/api/retest-plans', '/api/retests', '/api/regression/pins'} else MAX_UPLOAD_BODY if path in {'/api/client/batch','/api/client/executions','/api/source-cases','/api/baize/imports'} or path.startswith('/api/source-jobs/') else
                     MAX_HEARTBEAT_BODY if path == '/api/client/heartbeat' else
                     256 * 1024 if path.startswith('/api/testdev/tasks/') and path.endswith('/complete') else MAX_BODY)
            if length is not None and int(length) > limit:
                raise HTTPError(413, 'too_large', f'body exceeds {limit} bytes')
            raw = bytearray()
            async for chunk in request.stream():
                raw.extend(chunk)
                if len(raw) > limit:
                    raise HTTPError(413, 'too_large', f'body exceeds {limit} bytes')
            request._body = bytes(raw)
            request.state.raw = bytes(raw)
            if path.startswith('/api/'):
                public_application = request.method == 'POST' and path in (
                    '/api/registration/apply', '/api/registration/status', '/api/registration/claim',
                    '/api/auth/login', '/api/auth/logout', '/api/auth/change-password')
                if public_application:
                    principal = ANONYMOUS
                else:
                    principal = await run_in_threadpool(identity, request, None)
                    if principal.anonymous and (request.method != 'GET' or path == '/api/me'):
                        raise HTTPError(401, 'unauthorized', 'Bearer token required')
                limiter = upload_limit if path in {'/api/client/executions', '/api/client/batch'} else read_limit
                if not limiter.allow(_rate_key(request, principal)):
                    raise HTTPError(429, 'rate_limited', 'too many requests', {'Retry-After': '5'})
                needs_body = request.method in ('POST', 'PUT') or (
                    request.method == 'DELETE' and path.startswith('/api/regression/pins/'))
                if needs_body:
                    if length is None:
                        raise HTTPError(411, 'length_required', 'Content-Length is required')
                    content_type = request.headers.get('Content-Type', '').split(';')[0].strip()
                    if not plog_upload and content_type != 'application/json':
                        raise HTTPError(415, 'unsupported_media_type', 'Content-Type must be application/json')
            from autofusex.server.client_access import allowed, protected, read as access_policy
            if protected(path, request.method):
                try:
                    policy = access_policy(store.dir)
                    if not policy['enabled']:
                        admitted = True
                    else:
                        body = json.loads(raw) if raw else {}
                        admitted = allowed(store, principal, path, request.method, body if isinstance(body, dict) else {}, policy)
                except (ValueError, OSError, TypeError, AttributeError):
                    admitted = False
                if not admitted:
                    raise HTTPError(503, 'client_paused', 'Client admission is temporarily restricted', {'Retry-After': '60'})
            response = await call_next(request)
        except HTTPError as exc:
            response = JSONResponse(_error(exc.code, str(exc)), exc.status, headers=exc.headers)
        except Exception:
            response = JSONResponse(_error('internal', 'internal error'), 500)
        finally:
            slots.release()
        response.headers.setdefault('X-Content-Type-Options', 'nosniff')
        response.headers.setdefault('Cache-Control', 'no-store')
        return response

    @app.exception_handler(HTTPError)
    async def http_error(request, exc):
        return JSONResponse(_error(exc.code, str(exc)), exc.status, headers=exc.headers)

    @app.exception_handler(AuthError)
    async def auth_error(request, exc):
        return JSONResponse(_error('forbidden', str(exc)), 403)

    @app.exception_handler(accounts.AccountError)
    async def account_error(request, exc):
        return JSONResponse(_error('account_error', str(exc)), exc.status)

    async def business_error(request, exc):
        return JSONResponse(_error(exc.code, str(exc), getattr(exc, 'details', None)),
                            getattr(exc, 'status', 400))
    from autofusex.server.db import QueryTimeout
    from autofusex.server.task_config import ProfileCompatibilityError
    for error_type in (UploadError, issues.IssueError, search.SearchError, QueryTimeout, ProfileCompatibilityError):
        app.add_exception_handler(error_type, business_error)

    @app.exception_handler(ValueError)
    async def value_error(request, exc):
        return JSONResponse(_error('invalid', str(exc)), 400)

    @app.exception_handler(PermissionError)
    async def permission_error(request, exc):
        return JSONResponse(_error('forbidden', str(exc)), 403)

    @app.exception_handler(LookupError)
    async def lookup_error(request, exc):
        return JSONResponse(_error('not_found', str(exc)), 404)

    @app.exception_handler(queries.QueryError)
    async def query_error(request, exc):
        return JSONResponse(_error('invalid', str(exc)), 400)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        errors = exc.errors()
        code = 'invalid_json' if any(e['type'] == 'json_invalid' for e in errors) else 'invalid'
        message = '; '.join('.'.join(map(str, e['loc'])) + ': ' + e['msg'] for e in errors)
        return JSONResponse(_error(code, message), 400)

    @app.exception_handler(HTTPException)
    async def framework_error(request, exc):
        # Preserve the old transport's 404 for unsupported methods.
        status = 404 if exc.status_code == 405 else exc.status_code
        return JSONResponse(_error('not_found' if status == 404 else 'http_error', str(exc.detail)), status)

    def route(path, method='GET', **kwargs):
        def register(endpoint):
            dependencies = [getattr(p.default, 'dependency', None)
                            for p in inspect.signature(endpoint).parameters.values()]
            extra = {}
            if identity in dependencies:
                extra['security'] = [{}, {'HTTPBearer': []}]
            if administrator in dependencies:
                extra['x-required-role'] = 'admin'
            elif writer in dependencies:
                extra['x-required-role'] = 'developer'
            return app.api_route(path, methods=[method], response_model=kwargs.pop('response_model',m.Success),
                                 responses={400: {'model': m.Error}, 401: {'model': m.Error},
                                            403: {'model': m.Error}, 404: {'model': m.Error},
                                            409: {'model': m.Error}, 429: {'model': m.Error},
                                            500: {'model': m.Error}, 503: {'model': m.Error}},
                                 openapi_extra=extra, **kwargs)(endpoint)
        return register

    def aggregate():
        if not aggregate_slots.acquire(timeout=5):
            raise HTTPError(503, 'busy', 'aggregate queries busy', {'Retry-After': '2'})
        try:
            yield
        finally:
            aggregate_slots.release()

    def overview(key):
        from autofusex.server import overview as reads
        conn = store.reader()
        with read_db.snapshot(conn):
            current = reads.version(conn)
            def load():
                if read_pool is not None:
                    content = read_pool.submit(reads.read_overview, key, current).result()
                    if content is not None:
                        return content
                # A write can advance the worker's snapshot between dispatch and
                # execution. Compute against this request's original snapshot.
                return reads.encode(store, key)
            content = overview_cache.get((current, key), load)
        return Response(content, media_type='application/json')

    @route('/api/me')
    def me(principal=Depends(writer)):
        return _success({'user_id': principal.user_id, 'role': principal.role})

    @route('/api/auth/login', 'POST')
    def login(request: Request, body: m.Login):
        principal = verify_password(store, body.user_id, body.password)
        if principal is None:
            raise HTTPError(401, 'unauthorized', '用户名或密码错误')
        token, expires = create_session(store, principal.user_id, remember=body.remember)
        max_age = max(1, int((expires - time.time() * 1000) // 1000)) if body.remember else None
        cookie = f"afx_session={token}; Path=/; HttpOnly; SameSite=Lax"
        if max_age:
            cookie += f"; Max-Age={max_age}"
        if request.url.scheme == 'https':
            cookie += '; Secure'
        return Response(json.dumps(_success({'user_id': principal.user_id, 'role': principal.role})),
                        media_type='application/json', headers={'Set-Cookie': cookie})

    @route('/api/auth/logout', 'POST')
    def logout(request: Request):
        revoke_session(store, request.cookies.get('afx_session'))
        cookie = "afx_session=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0"
        if request.url.scheme == 'https':
            cookie += '; Secure'
        return Response(json.dumps(_success({'logged_out': True})),
                        media_type='application/json', headers={'Set-Cookie': cookie})

    @route('/api/auth/password', 'POST')
    def change_password(body: m.PasswordChange, principal=Depends(writer)):
        if user_has_password(store, principal.user_id):
            if not body.old_password or verify_password(store, principal.user_id, body.old_password) is None:
                raise HTTPError(400, 'invalid_password', '旧密码错误')
        set_password(store, principal.user_id, body.new_password, actor=principal.user_id)
        return _success({'user_id': principal.user_id})

    @route('/api/auth/change-password', 'POST')
    def change_password_public(body: m.PasswordChangePublic):
        if verify_password(store, body.user_id, body.old_password) is None:
            raise HTTPError(401, 'invalid_password', '用户名或旧密码错误')
        set_password(store, body.user_id, body.new_password, actor=body.user_id)
        return _success({'user_id': body.user_id})

    @route('/api/retest-users')
    def retest_users(principal=Depends(writer)):
        """Active users selectable as the execution scope of a retest batch."""
        from autofusex.server import accounts
        return _success(accounts.retest_users(store, principal))

    @route('/api/cases')
    def cases(after: Optional[int] = None, limit: int = 50, page: Optional[int] = None, backend: QueryValue = None,
              status: QueryValue = None, arch: QueryValue = None, case_key: QueryValue = None,
              case_id: Optional[int] = None, q: QueryText = None, results: QuerySelection = None, selected_backends: QuerySelection = None, chips: QuerySelection = None, view: str = "full", principal=Depends(identity)):
        from autofusex.server.read_queries import response
        parameters = dict(after=after, limit=limit, backend=backend, status=status, arch=arch,
                          case_key=case_key, case_id=case_id, q=q, results=results,
                          selected_backends=selected_backends, chips=chips, page=page, view=view)
        from autofusex.server.search import has_batch
        if has_batch(q):
            # Claim-only changes do not advance the execution read revision.
            return _success(queries.case_page(store, **parameters))
        return Response(response(store, 'cases', parameters, lambda: queries.case_page(store, **parameters)),
                        media_type='application/json')

    @route('/api/retest-plans', 'POST', response_model=m.RetestPlanResponse)
    def prepare_retest_plan(body: m.FilteredCases | m.SelectedCases | m.PreviousBatch, principal=Depends(writer)):
        """Freeze matching cases for a retest. Returns plan_id and count without creating tasks."""
        from autofusex.server.retest_plans import prepare
        return _success(prepare(store, principal, data(body)))

    @route('/api/cases/{case_key:path}/history')
    def case_history(case_key: str, after: Optional[int] = None, limit: int = 50,
                     view: Literal["full", "rows"] = "full", principal=Depends(identity)):
        """Execution history with an env summary matching the case detail runtime environment.

        Saved environment values take precedence over execution context fallbacks.
        User, client and chip remain in user_name/user_id, client_name and npu_arch.
        """
        return _success(queries.case_history(store, case_key, after=after, limit=limit, view=view))

    @route('/api/cases/{case_key:path}/spec')
    def case_spec(case_key: str, principal=Depends(identity)):
        return _success(queries.case_spec(store, case_key))

    @route('/api/executions/{exec_uuid:path}')
    def execution(exec_uuid: str, view: Literal["full", "summary"] = "full", principal=Depends(identity)):
        result = queries.execution_detail(store, exec_uuid, view=view)
        if result is None:
            raise HTTPError(404, 'not_found', 'execution not found')
        return _success(result)

    @route('/api/clients')
    def clients(principal=Depends(identity)):
        return _success(queries.clients(store))

    @route('/api/settings')
    def settings(principal=Depends(identity)):
        return _success(queries.settings(store))

    @route('/api/environment-config')
    def environment_config(principal=Depends(identity)):
        return _success({key: value for key, value in store.settings().items() if key.startswith('environment.')})

    @route('/api/search/fields')
    def search_fields(principal=Depends(identity)):
        return _success(search.field_values(store))

    @route('/api/issues')
    def issue_list(dimension: QueryText = None, backend: QueryValue = None, status: QueryText = None,
                   q: QueryText = None, after: QueryValue = None, limit: int = 50, page: int | None = None,
                   results: QuerySelection = None, selected_backends: QuerySelection = None, chips: QuerySelection = None,
                   categories: QueryText = None, treatment: QueryText = None, scope: str = 'all',
                   case_q: QueryText = None, comparison_scope: QueryValue = None, issue_type: QueryText = None,
                   membership_status: QueryValue = None, owner: QueryValue = None, current_case: QueryText = None,
                   mainline_status: QueryText = None, view: str = "full", associations: bool = True, principal=Depends(identity)):
        from autofusex.server.read_queries import response
        parameters = dict(dimension=dimension, backend=backend, status=status, q=q, after=after,
                          limit=limit, page=page, results=results, selected_backends=selected_backends,
                          chips=chips, categories=categories, treatment=treatment, scope=scope, case_q=case_q,
                          comparison_scope=comparison_scope, issue_type=issue_type, membership_status=membership_status,
                          current_case=current_case, mainline_status=mainline_status, view=view, associations=associations, owner=owner)
        return Response(response(store, 'issues', parameters, lambda: issues.list_issues(store, **parameters)),
                        media_type='application/json')

    @route('/api/issues/associations')
    def issue_associations(ids: str = Query(max_length=2000), principal=Depends(identity)):
        from autofusex.server import issue_queries
        from autofusex.server.read_queries import response
        identities = list(dict.fromkeys(ids.split(',')))
        if not 1 <= len(identities) <= 100 or any(not re.fullmatch(r'[MH]?[FAPC][0-9]{1,9}', value) for value in identities):
            raise HTTPError(400, 'invalid', 'specify 1..100 issue IDs')
        def compute():
            items = [{'issue_id': identity} for identity in identities]
            issue_queries.enrich_issues(store.reader(), items)
            return {'issues': items}
        return Response(response(store, 'issue_associations', {'ids':ids, 'view':'rows'}, compute),
                        media_type='application/json')

    @route('/api/issues/{issue_id}/events')
    def issue_events(issue_id: str, before: Optional[int] = None,
                     limit: int = Query(default=20, ge=1, le=100), principal=Depends(identity)):
        from autofusex.server import db
        rows = db.fetch_all(store.reader(), 'issues.event_page',
            'SELECT event_id,at,actor,kind,from_status,to_status,detail FROM issue_events '
            'WHERE issue_id=? AND (? IS NULL OR event_id<?) ORDER BY event_id DESC LIMIT ?',
            (issue_id, before, before, limit + 1))
        return _success({'events':[dict(row) for row in rows[:limit]],
                         'next_cursor':rows[limit - 1]['event_id'] if len(rows) > limit else None})

    @route('/api/admin/issues/{issue_id}/status', 'POST')
    def issue_status(issue_id: str, body: m.IssueStatus, principal=Depends(administrator)):
        return _success(issues.set_status(store, principal, issue_id, data(body)))

    @route('/api/admin/issues/{issue_id}/treatment', 'POST')
    def issue_treatment(issue_id: str, body: m.IssueTreatment, principal=Depends(administrator)):
        return _success(issues.set_treatment(store, principal, issue_id, data(body)))

    @route('/api/issues/assign', 'POST')
    def issue_assign(body: m.IssueOwnerChange, principal=Depends(administrator)):
        from autofusex.server import issues
        return _success(issues.assign(store, principal, data(body)))

    @route('/api/issues/transfer', 'POST')
    def issue_transfer(body: m.IssueOwnerChange, principal=Depends(writer)):
        from autofusex.server import issues
        return _success(issues.transfer(store, principal, data(body)))

    @route('/api/issues/claim-many', 'POST')
    def issue_claim_many(body: m.IssueClaimMany, principal=Depends(writer)):
        from autofusex.server import issues
        return _success(issues.claim_many(store, principal, data(body)))

    @route('/api/issues/claim', 'POST')
    def claim(body: m.Claim, principal=Depends(writer)):
        return _success(issues.claim(store, principal, data(body)))

    @route('/api/issues/repair/claim', 'POST')
    def repair_claim(body: m.Claim, principal=Depends(writer)):
        payload = dict(data(body))
        payload["repair"] = True
        return _success(issues.claim(store, principal, payload))

    @route('/api/issues/mainline/latest')
    def issues_mainline_latest(principal=Depends(identity)):
        from autofusex.server import mainline
        return _success(mainline.latest(store, principal))

    @route('/api/client/mainline/pending')
    def client_mainline_pending(machine_id: str = Query(min_length=1, max_length=128), principal=Depends(writer)):
        from autofusex.server import mainline
        return _success(mainline.pending_runs(store, principal, machine_id=machine_id))

    @route('/api/client/mainline/runs', 'POST')
    def client_mainline_create(body: m.MainlineCreate, principal=Depends(writer)):
        from autofusex.server import mainline
        return _success(mainline.create_run(store, principal, data(body)))

    @route('/api/client/mainline/runs/{run_id}/claim', 'POST')
    def client_mainline_claim(run_id: int, body: m.MainlineMachine, principal=Depends(writer)):
        from autofusex.server import mainline
        return _success(mainline.claim_run(store, principal, run_id, data(body)))

    @route('/api/client/mainline/runs/{run_id}/status', 'POST')
    def client_mainline_status(run_id: int, body: m.MainlineProgress, principal=Depends(writer)):
        from autofusex.server import mainline
        return _success(mainline.update_progress(store, principal, run_id, data(body)))

    @route('/api/client/mainline/runs/{run_id}/dispatch', 'POST')
    def client_mainline_dispatch(run_id: int, body: m.MainlineMachine, principal=Depends(writer)):
        from autofusex.server import mainline
        return _success(mainline.dispatch_run(store, principal, run_id, data(body)))

    @route('/api/client/mainline/runs/{run_id}/fail', 'POST')
    def client_mainline_fail(run_id: int, body: m.MainlineFail, principal=Depends(writer)):
        from autofusex.server import mainline
        return _success(mainline.fail_run(store, principal, run_id, data(body)))

    @route('/api/issues/{issue_id}')
    def issue_detail(issue_id: str = PathParam(pattern='^(?:[MH]?[FAPC])[0-9]{1,9}$'), view: str = 'full', principal=Depends(identity)):
        return _success(issues.issue_detail(store, issue_id, view=view))

    @route('/api/cases/{case_id}/issue-history')
    def case_issue_history(case_id: int, before: int | None = None, limit: int = 20, principal=Depends(identity)):
        from autofusex.server import issue_assignment
        return _success(issue_assignment.history(store, case_id=case_id, before=before, limit=limit))

    @route('/api/issues/{issue_id}/operations')
    def issue_operations(issue_id: str, before: int | None = None, limit: int = 20, principal=Depends(identity)):
        from autofusex.server import issue_assignment
        return _success(issue_assignment.operations(store, issue_id, before=before, limit=limit))

    @route('/api/issues/{issue_id}/membership-history')
    def issue_membership_history(issue_id: str, before: int | None = None, limit: int = 20, principal=Depends(identity)):
        from autofusex.server import issue_assignment
        return _success(issue_assignment.history(store, issue_id=issue_id, before=before, limit=limit))

    @route('/api/cases/{case_id}/issue-assignment')
    def current_issue_assignment(case_id: int, npu_arch: str | None = None, principal=Depends(identity)):
        from autofusex.server import issue_assignment
        state = issue_assignment.state(store.reader(), case_id, npu_arch)
        issue_ids = sorted({member['issue_id'] for member in state['members'] if member['issue_id']})
        assignable = bool(state['members'])
        return _success({'case_id':case_id, 'issue_ids':issue_ids, 'assignable':assignable,
            'dimensions':state['dimensions'],
            'reason':None if assignable else '该 case 最新结果均通过，没有可标记的失败证据'})

    @route('/api/cases/{case_id}/issue-assignment', 'POST')
    def assign_issue(case_id: int, body: m.IssueAssignment, principal=Depends(identity)):
        from autofusex.server import issue_assignment
        if principal.anonymous:
            raise HTTPError(401, 'unauthorized', 'Bearer token required')
        return _success(issue_assignment.assign(store, principal, case_id, body.model_dump(exclude_unset=True)))

    @route('/api/issues/{issue_id}/report')
    def issue_report(issue_id: str, before: int | None = None, limit: int = 20, principal=Depends(identity)):
        from autofusex.server import issue_reports
        return _success(issue_reports.read(store, issue_id, before=before, limit=limit))

    @route('/api/issues/{issue_id}/report', 'PUT')
    def update_issue_report(issue_id: str, body: m.IssueReport, principal=Depends(identity)):
        from autofusex.server import issue_reports
        if principal.anonymous:
            raise HTTPError(401, 'unauthorized', 'Bearer token required')
        return _success(issue_reports.edit(store, principal, issue_id, body.model_dump(exclude_unset=True)))

    @route('/api/issues/{issue_id}/cases')
    def issue_cases(issue_id: str, role: RequiredValue = 'affected', after: Optional[int] = None,
                    scope: str = 'all', limit: int = 100, page: Optional[int] = None,
                    principal=Depends(identity)):
        return _success(issues.issue_cases(store, issue_id, role, after, limit, scope, page))

    @route('/api/issues/{issue_id}/rounds/{round_no}/tasks')
    def round_tasks(issue_id: str, round_no: int, page: Optional[int] = None,
                    limit: Optional[int] = None, principal=Depends(identity)):
        """Round tasks, optionally paginated; exec_uuid is the latest target-backend execution."""
        if page is not None or limit is not None:
            return _success(retests.round_task_page(store, issue_id, round_no,
                                                    page=1 if page is None else page,
                                                    limit=20 if limit is None else limit))
        return _success(retests.round_tasks(store, issue_id, round_no))

    @route('/api/issues/{issue_id}/rounds/{round_no}/cancel', 'POST')
    def cancel_round_tasks(issue_id: str, round_no: int, body: m.RoundCancel, principal=Depends(writer)):
        from autofusex.server import issue_retry
        if body.round_no != round_no:
            raise HTTPError(400, 'invalid', 'round_no in path and body differ')
        return _success(issue_retry.cancel(store, principal, issue_id, data(body)))

    @route('/api/issues/{issue_id}/renew', 'POST')
    def renew(issue_id: str, body: m.Lease, principal=Depends(writer)):
        return _success(issues.renew(store, principal, issue_id, data(body)))

    @route('/api/issues/{issue_id}/release', 'POST')
    def release(issue_id: str, body: m.Lease, principal=Depends(writer)):
        """Return an issue held by the caller using the lease_id from claim.

        Clears the owner and lease; claimed issues return to open and may be claimed
        again. Verification, regression and summary stages keep their progress.
        Identical request_key retries return the original response. A stale lease
        or another user's lease returns 409 lease_lost.
        """
        return _success(issues.release(store, principal, issue_id, data(body)))

    @route('/api/issues/{issue_id}/pr', 'POST')
    def issue_pr(issue_id: str, body: m.IssuePR, principal=Depends(writer)):
        return _success(issues.set_pr(store, principal, issue_id, data(body)))

    @route('/api/issues/{issue_id}/unresolvable', 'POST')
    def issue_unresolvable(issue_id: str, body: m.IssueUnresolvable, principal=Depends(writer)):
        return _success(issues.mark_unresolvable(store, principal, issue_id, data(body)))

    @route('/api/issues/{issue_id}/repair-progress', 'POST')
    def issue_repair_progress(issue_id: str, body: m.IssueRepairProgress, principal=Depends(writer)):
        return _success(issues.report_repair_progress(store, principal, issue_id, data(body)))

    @route('/api/issues/{issue_id}/verify', 'POST')
    def verify(issue_id: str, body: m.Verify | m.VerifyRetry, principal=Depends(writer)):
        """Submit verification as the lease holder or administrator.

        For abnormal terminal tasks in the current round, send round_no and
        task_ids instead of a candidate. Any developer may retry on their own
        clients without an issue lease; administrators may pass user_ids to
        assign those tasks. The candidate and original package fingerprint stay
        fixed, and unaffected tasks and the issue owner retain their assignments.

        Sealed issues verify every retained affected case, including prior skips.
        Explicit version and SHA are required, including for repeated candidates. If the latest
        regression passed on the identical version and SHA, successful supplemental
        verification returns to summarizing without rerunning regression.
        Running verification/regression rounds cannot be resubmitted.
        """
        return _success(issues.verify(store, principal, issue_id, data(body)))

    @route('/api/issues/{issue_id}/regression-cases', 'POST')
    def issue_pins(issue_id: str, body: m.IssuePins, principal=Depends(writer)):
        return _success(issues.pin_cases(store, principal, issue_id, data(body)))

    @route('/api/issues/{issue_id}/knowledge', 'POST')
    def submit_knowledge(issue_id: str, body: m.SubmitKnowledge, principal=Depends(writer)):
        return _success(issues.submit_knowledge(store, principal, issue_id, data(body)))

    @route('/api/admin/issues/{issue_id}/close', 'POST')
    def close_issue(issue_id: str, body: m.CloseIssue, principal=Depends(administrator)):
        return _success(issues.close(store, principal, issue_id, data(body)))

    @route('/api/issues/{issue_id}/merge', 'POST')
    @route('/api/admin/issues/{issue_id}/merge', 'POST')
    def merge_issue(issue_id: str, body: m.MergeIssue, principal=Depends(identity)):
        if principal.anonymous:
            raise HTTPError(401, 'unauthorized', 'Bearer token required')
        return _success(issues.merge(store, principal, issue_id, data(body)))

    @route('/api/ops/summary')
    def summary(scope: RequiredValue = 'all', principal=Depends(identity)):
        return _success(ops.summary(store, principal, scope))

    @route('/api/ops/client-version')
    def client_version(principal=Depends(identity)):
        return _success({'latest_afx_version': ops.latest_pypi_version(store, refresh=True)})

    @route('/api/ops/efficiency')
    def efficiency(client_id: Optional[int] = None, principal=Depends(identity)):
        return _success(ops.efficiency(store, client_id))

    @route('/api/baize/imports', 'POST')
    def baize_import(body: m.BaizeSource, principal=Depends(writer)):
        from autofusex.server import baize_imports
        return _success(baize_imports.upload(store, principal, data(body)))

    @route('/api/baize/selection')
    def baize_selection(q: QueryText = None, user: str = '', op: str = '', dtype: str = '', category: str = '', principal=Depends(writer)):
        from autofusex.server import baize_imports
        return _success(baize_imports.listing(store, principal, q=q or '', user=user, op=op, dtype=dtype, category=category, keys_only=True))

    @route('/api/baize/imports')
    def baize_list(after: str = '', limit: int = Query(default=100, ge=1, le=200),
                   q: str = Query(default='', max_length=256), state: str = '', page: int = Query(default=1, ge=1), sort: str = 'desc', user: str = '', op: str = '', dtype: str = '', category: str = '', principal=Depends(identity)):
        from autofusex.server import baize_imports
        return _success(baize_imports.listing(store, principal, after=after, limit=limit, q=q, state=state, page=page, sort=sort, user=user, op=op, dtype=dtype, category=category))

    @route('/api/testdev/sync', 'POST')
    def testdev_sync(body: m.TestdevSync, principal=Depends(administrator)):
        from autofusex.server import testdev
        return _success(testdev.sync(store, principal, **data(body)))

    @route('/api/testdev/classify/start', 'POST')
    def testdev_classify_start(principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.start_background(store))

    @route('/api/testdev/classify/status')
    def testdev_classify_status(principal=Depends(identity)):
        from autofusex.server import testdev
        return _success(testdev.status_info(store))

    @route('/api/testdev/cases')
    def testdev_cases(framework: QueryText = None, q: QueryText = None, directory: QueryText = None,
                      repo_consistent: QueryText = None,
                      page: int = Query(default=1, ge=1),
                      limit: int = Query(default=100, ge=1, le=500), principal=Depends(identity)):
        from autofusex.server import testdev
        return _success(testdev.list_cases(store, framework=framework, q=q or '', directory=directory,
                                           repo_consistent=repo_consistent, page=page, limit=limit))

    @route('/api/testdev/cases/{case_id}/framework', 'POST')
    def testdev_set_framework(case_id: int, body: m.TestdevFramework, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.set_framework(store, principal, case_id, body.framework))

    @route('/api/testdev/cases/{case_id}')
    def testdev_get_case(case_id: int, principal=Depends(identity)):
        from autofusex.server import testdev
        return _success(testdev.get_case(store, case_id))

    @route('/api/testdev/cases/{case_id}/edit', 'POST')
    def testdev_edit_case(case_id: int, body: m.TestdevEdit, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.edit_case(store, principal, case_id, body.source))

    @route('/api/testdev/cases/{case_id}/history')
    def testdev_case_history(case_id: int, principal=Depends(identity)):
        from autofusex.server import testdev
        return _success(testdev.case_history(store, case_id))

    @route('/api/testdev/reset', 'POST')
    def testdev_reset(body: m.TestdevReset, principal=Depends(writer)):
        from autofusex.server import testdev
        values = data(body)
        if "all" in values:
            values["all_cases"] = values.pop("all")
        if values.get("all_cases"):
            principal.require_admin()
        return _success(testdev.reset_cases(store, principal, **values))

    @route('/api/testdev/import', 'POST')
    def testdev_import(body: m.TestdevImport, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.import_case(store, principal, **data(body)))

    @route('/api/testdev/runs', 'POST')
    def testdev_create_run(body: m.TestdevRun, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.create_run(store, principal, **data(body)))

    @route('/api/testdev/runs/retest', 'POST')
    def testdev_retest_runs(body: m.TestdevRunRetest, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.retest_runs(store, principal, **data(body)))

    @route('/api/testdev/runs')
    def testdev_list_runs(limit: int = Query(default=20, ge=1, le=200), page: int = Query(default=1, ge=1),
                          scope: str = "mine", run_kind: str = "batch", principal=Depends(identity)):
        from autofusex.server import testdev
        return _success(testdev.list_runs(store, principal, limit=limit, page=page, scope=scope, run_kind=run_kind))

    @route('/api/testdev/task-records')
    def testdev_task_records(scope: str = "mine", page: int = Query(default=1, ge=1),
                             limit: int = Query(default=20, ge=1, le=500),
                             sort: str = Query(default="", max_length=32), principal=Depends(identity)):
        from autofusex.server import testdev
        return _success(testdev.list_task_records(store, principal, scope=scope, page=page, limit=limit, sort=sort))

    @route('/api/testdev/tasks/{task_id}/plog-request', 'POST')
    def testdev_plog_request(task_id: int, body: m.RequestKey, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.request_plog(store, principal, task_id))

    @route('/api/testdev/plog-requests/{request_id}')
    def testdev_plog_status(request_id: int, principal=Depends(identity)):
        from autofusex.server import testdev
        return _success(testdev.plog_request_status(store, principal, request_id))

    @route('/api/testdev/plog-requests/{request_id}/download')
    def testdev_plog_download(request_id: int, background_tasks: BackgroundTasks, principal=Depends(identity)):
        from autofusex.server import testdev
        path, filename = testdev.plog_request_file(store, principal, request_id)
        background_tasks.add_task(testdev.consume_plog_request, store, request_id)
        return FileResponse(path, filename=filename, media_type="application/gzip")

    @route('/api/client/testdev/plog-requests/claim', 'POST')
    def testdev_plog_claim(body: m.PlogClaim, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.claim_plog_request(store, principal, body.machine_id))

    @route('/api/client/testdev/plog-requests/{request_id}/upload', 'POST')
    async def testdev_plog_upload(request_id: int, request: Request,
                                  machine_id: str = Query(..., min_length=1, max_length=128),
                                  error: Optional[str] = Query(default=None, max_length=1000),
                                  principal=Depends(writer)):
        from autofusex.server import testdev
        raw = getattr(request.state, "raw", b"")
        return _success(await run_in_threadpool(
            testdev.upload_plog_request, store, principal, request_id,
            machine_id=machine_id, data=raw, error=error))

    @route('/api/testdev/tasks/{task_id}/retry', 'POST')
    def testdev_retry_task(task_id: int, body: m.RequestKey, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.retry_task(store, principal, task_id))

    @route('/api/testdev/runs/{run_id}/retry', 'POST')
    def testdev_retry_tasks(run_id: int, body: m.TestdevRetryTasks, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.retry_tasks(store, principal, run_id, **data(body)))

    @route('/api/testdev/runs/{run_id}/stop', 'POST')
    def testdev_stop_run(run_id: int, body: m.RequestKey, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.stop_run(store, principal, run_id))

    @route('/api/testdev/runs/{run_id}/resume', 'POST')
    def testdev_resume_run(run_id: int, body: m.TestdevResume, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.resume_run(store, principal, run_id, environments=body.environments))

    @route('/api/testdev/tasks/{task_id}/status')
    def testdev_task_status(task_id: int, machine_id: Optional[str] = Query(default=None, min_length=1, max_length=128),
                            principal=Depends(identity)):
        from autofusex.server import testdev
        return _success(testdev.task_status(store, task_id, principal, machine_id))

    @route('/api/testdev/runs/{run_id}')
    def testdev_get_run(run_id: int, page: int = Query(default=1, ge=1),
                        limit: int = Query(default=200, ge=1, le=500),
                        q: str = Query(default="", max_length=256),
                        outcome: str = Query(default="", max_length=256),
                        failure_type: str = Query(default="", max_length=256),
                        analysis_status: str = Query(default="", max_length=256),
                        reason: str = Query(default="", max_length=256),
                        issue: str = Query(default="", max_length=256),
                        sort: str = Query(default="", max_length=32),
                        principal=Depends(identity)):
        from autofusex.server import testdev
        return _success(testdev.get_run(store, run_id, page=page, limit=limit, principal=principal,
                                       q=q, outcome=outcome, failure_type=failure_type,
                                       analysis_status=analysis_status, reason=reason, issue=issue, sort=sort))

    @route('/api/testdev/tasks/claim', 'POST')
    def testdev_claim_tasks(body: m.TestdevClaim, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.claim_tasks(store, principal, **data(body)))

    @route('/api/testdev/tasks/{task_id}/bundle')
    def testdev_task_bundle(task_id: int, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.task_bundle(store, task_id))

    @route('/api/testdev/tasks/{task_id}/complete', 'POST')
    def testdev_complete_task(task_id: int, body: m.TestdevComplete, principal=Depends(writer)):
        from autofusex.server import testdev
        return _success(testdev.complete_task(store, principal, task_id, **data(body)))

    @route('/api/client/agent-analysis/tasks/claim', 'POST')
    def agent_analysis_claim(body: m.AgentAnalysisClaim, principal=Depends(writer)):
        from autofusex.server import agent_analysis
        return _success(agent_analysis.claim_analysis(store, principal, data(body)))

    @route('/api/client/agent-analysis/tasks/{task_id}/events', 'POST')
    def agent_analysis_progress(task_id: int, body: m.AgentAnalysisProgress, principal=Depends(writer)):
        from autofusex.server import agent_analysis
        return _success(agent_analysis.progress_analysis(store, principal, task_id, data(body)))

    @route('/api/client/agent-analysis/tasks/{task_id}/complete', 'POST')
    def agent_analysis_complete(task_id: int, body: m.AgentAnalysisComplete, principal=Depends(writer)):
        from autofusex.server import agent_analysis
        return _success(agent_analysis.complete_analysis(store, principal, task_id, data(body)))

    @route('/api/client/agent-cluster/tasks/claim', 'POST')
    def agent_cluster_claim(body: m.AgentClusterClaim, principal=Depends(writer)):
        from autofusex.server import agent_analysis
        return _success(agent_analysis.claim_cluster(store, principal, data(body)))

    @route('/api/client/agent-cluster/tasks/{task_id}/events', 'POST')
    def agent_cluster_progress(task_id: int, body: m.AgentAnalysisProgress, principal=Depends(writer)):
        from autofusex.server import agent_analysis
        return _success(agent_analysis.progress_cluster(store, principal, task_id, data(body)))

    @route('/api/client/agent-cluster/tasks/{task_id}/complete', 'POST')
    def agent_cluster_complete(task_id: int, body: m.AgentClusterComplete, principal=Depends(writer)):
        from autofusex.server import agent_analysis
        return _success(agent_analysis.complete_cluster(store, principal, task_id, data(body)))

    @route('/api/agent-analysis/runs/{run_id}')
    def agent_analysis_run(run_id: int, principal=Depends(identity)):
        from autofusex.server import agent_analysis
        return _success(agent_analysis.run_detail(store, principal, run_id))

    @route('/api/agent-analysis/runs/{run_id}/cancel', 'POST')
    def agent_analysis_cancel(run_id: int, body: m.RequestKey, principal=Depends(writer)):
        from autofusex.server import agent_analysis
        return _success(agent_analysis.cancel_run_analysis(store, principal, run_id))

    @route('/api/source-cases', 'POST')
    def source_case(body: m.SourceBundle, principal=Depends(writer)):
        from autofusex.server import source_jobs
        return _success(source_jobs.register(store, principal, data(body)))

    @route('/api/source-jobs', 'POST')
    def source_submit(body: m.SourceJob, principal=Depends(writer)):
        from autofusex.server import source_jobs
        return _success(source_jobs.submit(store, principal, data(body)))

    @route('/api/source-jobs/claim', 'POST')
    def source_claim(body: m.SourceClaim, principal=Depends(writer)):
        from autofusex.server import source_jobs
        return _success(source_jobs.claim(store, principal, body.machine_id))

    @route('/api/source-jobs')
    def source_list(principal=Depends(writer)):
        from autofusex.server import source_jobs
        return _success(source_jobs.list_jobs(store, principal))

    @route('/api/source-jobs/{job_id}')
    def source_get(job_id: str, principal=Depends(writer)):
        from autofusex.server import source_jobs
        return _success(source_jobs.get(store, principal, job_id))

    @app.get('/api/source-jobs/{job_id}/artifact')
    def source_artifact_get(job_id: str, path: str, principal=Depends(writer)):
        from autofusex.server import source_jobs
        raw=source_jobs.artifact(store, principal, job_id, path=path)
        return Response(raw, media_type='application/octet-stream', headers={
            'Content-Disposition':'attachment; filename="artifact"',
            'Content-Security-Policy':"default-src 'none'; sandbox"})

    @route('/api/client/heartbeat', 'POST')
    def heartbeat(body: m.Heartbeat, principal=Depends(writer)):
        return _success(ops.heartbeat(store, principal, data(body)))

    @route('/api/admin/clients/update', 'POST')
    def client_update(body: m.ClientUpdate, principal=Depends(administrator)):
        return _success(ops.request_update(store, principal, data(body)))

    @route('/api/clients/daemon', 'POST')
    def client_daemon(body: m.ClientControl, principal=Depends(writer)):
        return _success(ops.request_daemon_state(store, principal, data(body)))

    @route('/api/admin/clients/{client_id}/component-update', 'POST')
    def client_component_update(client_id: int, body: m.ComponentUpdate, principal=Depends(administrator)):
        return _success(ops.request_component_update(store, principal, client_id, data(body)))

    @route('/api/client/component-updates')
    def client_component_updates(machine_id: str = Query(min_length=1, max_length=128), principal=Depends(writer)):
        return _success(ops.list_component_updates(store, principal, machine_id=machine_id))

    @route('/api/client/component-updates/{request_id}/status', 'POST')
    def client_component_update_status(request_id: str, body: m.ComponentUpdateStatus, principal=Depends(writer)):
        return _success(ops.update_component_update_status(store, principal, request_id, data(body)))

    @route('/api/admin/clients/{client_id}', 'DELETE')
    def delete_client(client_id: int, principal=Depends(administrator)):
        return _success(ops.delete_client(store, principal, client_id))

    @route('/api/client/protocol', dependencies=[Depends(writer)])
    def upload_protocol():
        from autofusex.server.failure_attribution import VERSION
        return _success({"protocol_versions": [1, 2], "capture_versions": [1, 2],
                         "preferred_protocol": 2, "classifier_version": VERSION,
                         "client_batch": {"max_operations": 16, "max_items": 100}})

    @route('/api/client/batch', 'POST')
    def client_batch(body: m.ClientBatch, principal=Depends(writer)):
        from autofusex.server.client_batch import execute
        return _success(execute(store, ingestor, principal, data(body)['operations']))

    @route('/api/client/executions', 'POST')
    def upload(request: Request, body: m.Upload, principal=Depends(writer)):
        return _success(ingestor.upload(principal, data(body), request.state.raw))

    @route('/api/retests/failed-selection', dependencies=[Depends(writer)])
    def failed_retest_selection():
        return _success(retests.failed_selection(store))

    @route('/api/retests/batch/{batch:path}/configuration')
    def retest_configuration(batch: str, principal=Depends(writer)):
        return _success(retests.manual_configuration(store, principal, batch))

    @route('/api/retests/batch/{batch:path}/cancel', 'POST')
    def cancel_retest_batch(batch: str, body: m.RequestKey, principal=Depends(writer)):
        return _success(retests.cancel_manual(store, principal, batch, data(body)))

    @route('/api/retests/batch/{batch:path}/participants', 'POST')
    def add_retest_participants(batch: str, body: m.RetestParticipants, principal=Depends(writer)):
        return _success(retests.add_manual_participants(store, principal, batch, data(body)))

    @route('/api/retests/batch/{batch:path}')
    def retest_batch(batch: str, page: int = Query(1, ge=1), limit: int = Query(100, ge=1, le=200), requested_by: str | None = None,
                     principal=Depends(identity)):
        return _success(retests.list_manual_batch(store, principal, batch, page, limit, requested_by))

    @route('/api/retests')
    def retest_list(before: int | None = Query(None,gt=0), limit: int = Query(50,ge=1,le=100), principal=Depends(identity)):
        from autofusex.server import retest_queries
        return _success(retest_queries.list_manual(store, principal, limit, before))

    @route('/api/retests', 'POST', response_model=m.RetestBatchResponse)
    def manual_retest(body: m.ManualRetest, principal=Depends(writer)):
        """Start one batch from a frozen plan. tasks counts initial queued tasks. Client claims refill the queue."""
        return _success(retests.create_manual(store, principal, data(body)))

    @route('/api/client/retests/claim', 'POST')
    def claim_retests(body: m.ClaimRetests, principal=Depends(writer)):
        return _success(retests.claim(store, principal, data(body)))

    @route('/api/client/retests/{task_id}/complete', 'POST')
    def complete_retest(task_id: int, body: m.CompleteRetest, principal=Depends(writer)):
        return _success(retests.complete(store, principal, task_id, data(body)))

    @route('/api/regression/preview')
    def preview(issue_id: str, principal=Depends(identity)):
        return _success(regression.preview(store, issue_id))

    @route('/api/regression/pins')
    def pins(scope: QueryValue = None, principal=Depends(identity)):
        return _success(regression.list_pins(store, scope))

    @route('/api/regression/pins', 'POST')
    def add_pins(body: m.Pins, principal=Depends(administrator)):
        return _success(regression.add_pins(store, principal, data(body)))

    @route('/api/regression/pins/{pin_id}', 'DELETE')
    def revoke_pin(pin_id: int, body: m.RequestKey, principal=Depends(administrator)):
        return _success(regression.revoke_pin(store, principal, pin_id, data(body)))

    @route('/api/regression/full/cases')
    def full_regression_cases(principal=Depends(identity)):
        return _success({'cases': regression.full_cases(store)})

    @route('/api/regression/full', 'POST')
    def full_regression(body: m.FullRegression, principal=Depends(administrator)):
        return _success(regression.full_regression(store, principal, data(body)))

    @route('/api/knowledge/search')
    def knowledge_search(q: QueryText = None, kind: QueryValue = None,
                         op: QueryValue = None, dtype: QueryValue = None, backend: QueryValue = None,
                         confidence: QueryValue = None, after: Optional[int] = None, limit: int = 20,
                         principal=Depends(identity)):
        return _success(knowledge.search(store.reader(), q=q, kind=kind, op=op, dtype=dtype, backend=backend,
                                         confidence=confidence, after=after, limit=limit, include_unpublished=principal.role == 'admin'))

    @app.get('/api/knowledge/export', response_class=Response,
             responses={200: {'content': {'application/x-ndjson': {'schema': {'type': 'string'}}}}})
    def knowledge_export(principal=Depends(identity)):
        return Response(''.join(knowledge.export_jsonl(store.reader())), media_type='application/x-ndjson')

    @route('/api/knowledge/{knowledge_id}')
    def knowledge_item(knowledge_id: str, principal=Depends(identity)):
        return _success(knowledge.get(store.reader(), knowledge_id, include_unpublished=principal.role == 'admin'))

    @route('/api/knowledge', 'POST')
    def propose_knowledge(body: m.ProposeKnowledge, principal=Depends(writer)):
        return _success(knowledge.propose(store, principal, data(body)))

    @route('/api/admin/knowledge/{knowledge_id}/status', 'POST')
    def knowledge_status(knowledge_id: str, body: m.KnowledgeStatus, principal=Depends(administrator)):
        return _success(knowledge.set_status(store, principal, knowledge_id, data(body)))

    @route('/api/admin/settings', 'PUT')
    def change_settings(body: m.Settings, principal=Depends(administrator)):
        return _success(update_settings(store, principal.user_id, body.changes, body.base_revisions))

    @route('/api/admin/environment-config', 'PUT')
    def change_environment_config(body: m.Settings, principal=Depends(administrator)):
        changes = {key: value for key, value in body.changes.items() if key.startswith('environment.')}
        if len(changes) != len(body.changes):
            raise HTTPError(400, 'invalid', 'only environment settings may be changed')
        return _success({key: value for key, value in update_settings(store, principal.user_id, changes, body.base_revisions).items() if key.startswith('environment.')})

    @route('/api/admin/classification/rules')
    def classification_rules(principal=Depends(administrator)):
        from autofusex.server.classification_rules import load_or_builtin, BUILTIN_RULES, history, KEY
        return _success({'rules': load_or_builtin(store), 'builtin_rules': BUILTIN_RULES,
                         'revision': store.settings()[KEY]['revision'], 'history': history(store), 'busy': refresh_jobs.busy()})

    @route('/api/admin/classification/rules', 'PUT')
    def put_classification_rules(body: m.ClassificationRules, principal=Depends(administrator)):
        if body.base_revision is None:
            raise HTTPError(409, 'stale_editor', '页面版本已更新，请复制当前规则后刷新页面，重新预览并保存。规则尚未保存，存量数据尚未修改。')
        from autofusex.server.classification_rules import validate, KEY
        rules = validate(data(body)['rules'])
        return _success(update_settings(store, principal.user_id, {KEY: rules}, {KEY: body.base_revision}))

    @route('/api/admin/classification/refresh', 'POST')
    def refresh_classification(body: m.ClassificationRefresh, principal=Depends(administrator)):
        from autofusex.server.classification_rules import load, plan
        from autofusex.server.reclassification import apply_rule_changes
        rules = body.rules if body.rules is not None else load(store)
        if not body.apply: return _success(refresh_jobs.preview(principal.user_id, rules))
        with refresh_jobs.exclusive():
            changes = plan(store, rules)
            batch = body.batch_id or ('classification-rules-' + str(int(time.time())))
            return _success({'count': apply_rule_changes(store, batch, changes), 'batch_id': batch, 'applied': True})

    @route('/api/admin/classification/jobs', 'POST')
    def submit_classification_job(body: m.ClassificationJob, principal=Depends(administrator)):
        from autofusex.server.classification_rules import load
        if body.preview_id is None:
            raise HTTPError(409, 'preview_required', '请先预览，再提交已确认的记录')
        return _success(refresh_jobs.submit(principal.user_id, body.request_key, body.rules if body.rules is not None else load(store), body.preview_id))

    @route('/api/admin/classification/jobs')
    def classification_jobs(principal=Depends(administrator)):
        return _success(refresh_jobs.list())

    @route('/api/admin/classification/jobs/{job_id}')
    def classification_job(job_id: str, principal=Depends(administrator)):
        return _success(refresh_jobs.get(job_id))

    @route('/api/config/operators')
    def operators(catalog_version: Optional[int] = None, principal=Depends(writer)):
        from autofusex.workloads.fuzz.nnsmith.operator_metadata import CATALOG_VERSION, VERSIONS
        version = CATALOG_VERSION if catalog_version is None else catalog_version
        if version not in VERSIONS:
            raise HTTPError(422, 'unknown_catalog_version', '未知算子目录版本')
        return _success({'catalog_version': version, 'items': [
            {'id': r.target, 'name': r.display_name, 'category': r.category} for r in VERSIONS[version]]})

    @route('/api/config/profiles')
    def profiles(principal=Depends(writer)):
        from autofusex.server import task_config
        return _success({'profiles': task_config.profiles()})

    @route('/api/config/profile')
    def selected_profile(principal=Depends(writer)):
        from autofusex.server import task_config
        code = task_config.selected_profile(store, principal)
        return _success({'profile_code': code, 'profile': task_config.profile_metadata(code)})

    @route('/api/config/profile', 'POST')
    def put_selected_profile(body: m.ProfileSelection, principal=Depends(administrator)):
        from autofusex.server import task_config
        return _success({'profile_code': task_config.put_profile(store, principal, body.profile_code)
                         ['config']['workload']['generation']['profile_code']})

    @route('/api/config/me')
    def config_me(request: Request, principal=Depends(writer)):
        from autofusex.server import task_config
        return _success(task_config.for_client(task_config.get(store, principal), request.headers.get('X-AFX-Capabilities', '')))

    @route('/api/config/default')
    def config_default(request: Request, principal=Depends(administrator)):
        from autofusex.server import task_config
        return _success(task_config.for_client(task_config.get(store, principal, administrator=True), request.headers.get('X-AFX-Capabilities', '')))

    @route('/api/config/me', 'POST')
    def put_config_me(request: Request, body: m.Configuration, principal=Depends(writer)):
        from autofusex.server import task_config
        return _success(task_config.for_client(task_config.put(store, principal, data(body)), request.headers.get('X-AFX-Capabilities', '')))

    @route('/api/config/default', 'POST')
    def put_config_default(request: Request, body: m.Configuration, principal=Depends(administrator)):
        from autofusex.server import task_config
        return _success(task_config.for_client(task_config.put(store, principal, data(body), administrator=True), request.headers.get('X-AFX-Capabilities', '')))

    @route('/api/registration/apply', 'POST')
    def apply(request: Request, body: m.Application):
        if not application_global_limit.allow('all') or not application_limit.allow(_rate_key(request, ANONYMOUS)):
            raise HTTPError(429, 'rate_limit', '申请过于频繁，请稍后再试')
        return _success(accounts.apply(store, data(body)))

    def receipt_guard(request: Request):
        if not receipt_limit.allow(_rate_key(request, ANONYMOUS)):
            raise HTTPError(429, 'rate_limit', '请求过于频繁，请稍后再试')

    @route('/api/registration/status', 'POST', dependencies=[Depends(receipt_guard)])
    def application_status(body: m.Receipt):
        return _success(accounts.status(store, data(body)))

    @route('/api/registration/claim', 'POST', dependencies=[Depends(receipt_guard)])
    def application_claim(body: m.Receipt):
        return _success(accounts.claim(store, data(body)))

    @route('/api/admin/users')
    def users(principal=Depends(administrator)):
        return _success(accounts.listing(store, principal))

    @route('/api/admin/users/review', 'POST')
    def review(body: m.Review, principal=Depends(administrator)):
        return _success(accounts.review(store, principal, data(body)))

    @route('/api/admin/users/manage', 'POST')
    def manage(body: m.Manage, principal=Depends(administrator)):
        return _success(accounts.manage(store, principal, data(body)))

    @route('/api/feedback')
    def my_feedback(principal=Depends(writer)):
        return _success(feedback.mine(store, principal))

    @route('/api/feedback', 'POST')
    def submit_feedback(body: m.FeedbackSubmit, principal=Depends(writer)):
        return _success(feedback.submit(store, principal, data(body)))

    @route('/api/admin/feedback')
    def all_feedback(principal=Depends(administrator)):
        return _success(feedback.listing(store, principal))

    @route('/api/admin/feedback/{feedback_id}/status', 'POST')
    def feedback_status(feedback_id: int, body: m.FeedbackStatus, principal=Depends(administrator)):
        return _success(feedback.set_status(store, principal, feedback_id, data(body)))

    @route('/api/overview/totals')
    def totals(principal=Depends(identity)):
        row = read_db.fetch_one(store.reader(), 'server.totals.1', 'SELECT case_count, shape_count, record_count, execution_count '
            'FROM overview_totals WHERE id=1')
        return _success(dict(row))

    @route('/api/overview/pipeline', dependencies=[Depends(aggregate)])
    def pipeline(arch: QueryValue = None, q: QueryText = None, results: QuerySelection = None, selected_backends: QuerySelection = None, chips: QuerySelection = None, principal=Depends(identity)):
        return overview(('pipeline', arch, q, results, selected_backends, chips))

    @route('/api/overview/backend', dependencies=[Depends(aggregate)])
    def backend(backend: RequiredValue, dim: RequiredValue = 'all', arch: QueryValue = None, q: QueryText = None, results: QuerySelection = None, selected_backends: QuerySelection = None, chips: QuerySelection = None, principal=Depends(identity)):
        return overview(('backend', backend, dim, arch, q, results, selected_backends, chips))

    @route('/api/overview/perf', dependencies=[Depends(aggregate)])
    def perf(x: RequiredValue, y: RequiredValue, dim: RequiredValue = 'all', arch: QueryValue = None, q: QueryText = None, results: QuerySelection = None, selected_backends: QuerySelection = None, chips: QuerySelection = None, principal=Depends(identity)):
        return overview(('perf', x, y, dim, arch, q, results, selected_backends, chips))

    @route('/api/overview/dims', dependencies=[Depends(aggregate)])
    def dims(principal=Depends(identity)):
        return overview(('dims',))

    @route('/api/overview/matrix', dependencies=[Depends(aggregate)])
    def matrix(backends: str, arch: QueryValue = None, q: QueryText = None, results: QuerySelection = None, selected_backends: QuerySelection = None, chips: QuerySelection = None, principal=Depends(identity)):
        names = [b for b in backends.split(',') if b][:8]
        if not names or not all(re.fullmatch('[A-Za-z0-9_.:/+<>=-]{1,256}', b) for b in names):
            raise HTTPError(400, 'invalid', 'backends must be a comma separated list of backend names')
        return overview(('matrix', tuple(names), arch, q, results, selected_backends, chips))

    @route('/api/profile/axes')
    def axes(principal=Depends(identity)):
        return _success(profile.axes(store))

    @route('/api/profile/points', dependencies=[Depends(aggregate)])
    def points(x: RequiredValue, y: RequiredValue, fx: RequiredValue, fy: RequiredValue, arch: QueryValue = None, principal=Depends(identity)):
        return _success(profile.points(store, x, y, fx, fy, arch))

    @route('/api/profile/patterns', dependencies=[Depends(aggregate)])
    def patterns(x: RequiredValue, y: RequiredValue, arch: QueryValue = None, principal=Depends(identity)):
        return _success(profile.patterns(store, x, y, arch))

    @route('/api/admin/profile/drafts', 'POST')
    def drafts(body: m.Drafts, principal=Depends(administrator)):
        return _success(profile.create_drafts(store, principal, data(body)))

    @app.get('/api/capabilities', include_in_schema=False)
    def capabilities():
        return {'mode': 'server', 'read_only': False}

    @route('/healthz', include_in_schema=False)
    def health():
        return _success({'status': 'up'})

    @app.get('/', include_in_schema=False)
    @app.get('/{path}', include_in_schema=False)
    @app.get('/static/{path}', include_in_schema=False)
    def static(path: str = ''):
        full = '/' + path
        name = 'index.html' if full in ('/', '/index.html') else full.rsplit('/', 1)[-1]
        found = _static(name) if full.count('/') <= 2 and not full.startswith('/api/') else None
        if found is None:
            raise HTTPError(404, 'not_found', 'no such page')
        content, content_type = found
        if name == 'index.html':
            content = _versioned_index(content)
        return Response(content, headers={
            'Content-Type': content_type, 'Content-Security-Policy': CSP,
            'X-Frame-Options': 'DENY', 'Referrer-Policy': 'no-referrer',
            'Cache-Control': 'public, max-age=31536000, immutable' if name in _HASHED_ASSETS
                             else 'no-cache, no-store, must-revalidate',
        })

    @app.get('/api/skills')
    def skills_list(principal=Depends(identity)):
        from autofusex.server.agent_analysis import PAGE_SKILL_NAMES, skill_descriptor
        items = []
        for name in PAGE_SKILL_NAMES:
            descriptor = skill_descriptor(name)
            try:
                raw = resources.files('autofusex').joinpath('client/skills').joinpath(name).joinpath('SKILL.md').read_text(encoding='utf-8')
            except (FileNotFoundError, OSError):
                raw = ''
            match = re.search(r'^description:\s*(.*)$', raw, re.M)
            description = match.group(1).strip() if match else ''
            items.append({**descriptor, 'description': description,
                          'download_url': f'/skills/{name}/SKILL.md?download=1'})
        return _success({'skills': items})

    @app.get('/api/skills/{name}')
    def skill_detail(name: str, principal=Depends(identity)):
        from autofusex.server.agent_analysis import PAGE_SKILL_NAMES, skill_descriptor
        if name not in PAGE_SKILL_NAMES:
            raise HTTPError(404, 'not_found', 'skill not found')
        raw = resources.files('autofusex').joinpath('client/skills').joinpath(name).joinpath('SKILL.md').read_text(encoding='utf-8')
        return _success({**skill_descriptor(name), 'content': raw})

    @app.get('/skills/{name}/SKILL.md')
    def skill_markdown(name: str, download: bool = False):
        from autofusex.server.agent_analysis import PAGE_SKILL_NAMES
        if name not in PAGE_SKILL_NAMES:
            raise HTTPError(404, 'not_found', 'skill not found')
        raw = resources.files('autofusex').joinpath('client/skills').joinpath(name).joinpath('SKILL.md').read_text(encoding='utf-8')
        headers = {'Content-Disposition': f'{"attachment" if download else "inline"}; filename="SKILL.md"'}
        return Response(raw, media_type='text/markdown; charset=utf-8', headers=headers)

    generate_openapi = app.openapi

    def openapi():
        schema = generate_openapi()
        for methods in schema['paths'].values():
            for operation in methods.values():
                if isinstance(operation, dict) and 'responses' in operation:
                    if '422' in operation['responses']:
                        operation['responses'].pop('422')
                        operation['responses']['400'] = {'description': 'Invalid request',
                            'content': {'application/json': {'schema': {'$ref': '#/components/schemas/Error'}}}}
        return schema

    app.openapi = openapi
    return app


class PlatformServer:
    """Uvicorn lifecycle adapter preserving the CLI and embedded-server API."""
    def __init__(self, store: Store, address, *, read_processes=0):
        if not 0 <= read_processes <= 8:
            raise ValueError('read_processes must be between 0 and 8')
        self.store = store
        self._read_pool = None
        if read_processes:
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing
            from autofusex.server.overview import initialize_worker, worker_ready
            self._read_pool = ProcessPoolExecutor(
                read_processes, mp_context=multiprocessing.get_context('spawn'),
                initializer=initialize_worker, initargs=(str(store.dir),))
            try:
                ready = [self._read_pool.submit(worker_ready) for _ in range(read_processes)]
                for future in ready:
                    future.result(timeout=30)
            except BaseException:
                self._read_pool.shutdown(wait=True, cancel_futures=True)
                raise
        self.app = create_app(store, self._read_pool)
        self.socket = socket.socket(socket.AF_INET6 if ':' in address[0] else socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(address)
        self.socket.listen(128)
        self.server_address = self.socket.getsockname()
        self.server_port = self.server_address[1]
        self._server = uvicorn.Server(uvicorn.Config(self.app, log_level='error', access_log=False,
                                                    proxy_headers=False, timeout_keep_alive=30))
        self._finished = threading.Event()
        self._running = False

    def serve_forever(self):
        self._running = True
        try:
            self._server.run(sockets=[self.socket])
        finally:
            self._finished.set()

    def shutdown(self):
        self._server.should_exit = True
        if self._running:
            self._finished.wait(timeout=30)

    def server_close(self):
        self.shutdown()
        self.socket.close()
        if self._read_pool is not None:
            self._read_pool.shutdown(wait=True, cancel_futures=True)
            self._read_pool = None


def create_server(data_dir, host='127.0.0.1', port=8100, *, read_processes=0):
    store = Store(data_dir)
    check_stats(store)
    return PlatformServer(store, (host, port), read_processes=read_processes)
