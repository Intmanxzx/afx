"""afx server: serve the platform API and manage offline-issued users and tokens."""
from __future__ import annotations

import argparse
import json
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="afx server", description="AutofuseX platform server")
    parser.add_argument("--data", help="server data directory holding core/content/stats databases")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the HTTP API (loopback; put a TLS proxy in front)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8100)
    serve.add_argument("--read-processes", type=int, choices=range(9), default=0,
                       help="dedicated read-only overview processes (0 runs in the API process)")

    user = sub.add_parser("user", help="manage users").add_subparsers(dest="action", required=True)
    add = user.add_parser("add")
    add.add_argument("user_id")
    add.add_argument("--role", choices=("admin", "developer"), default="developer")
    add.add_argument("--name")
    for action in ("disable", "enable"):
        user.add_parser(action).add_argument("user_id")

    token = sub.add_parser("token", help="issue (one per user), list and revoke tokens").add_subparsers(dest="action", required=True)
    issue = token.add_parser("issue")
    issue.add_argument("user_id")
    issue.add_argument("--expires-days", type=int)
    token.add_parser("list").add_argument("--user")
    token.add_parser("revoke").add_argument("prefix", help="token prefix shown by 'token list'")

    sub.add_parser("rebuild-stats", help="recompute stats.db from core.db")

    optimize = sub.add_parser("compact-data", help="dry-run or apply historical success-detail compaction")
    optimize.add_argument("--apply", action="store_true", help="write compact blobs and update references")
    optimize.add_argument("--batch-size", type=int, default=200)
    optimize.add_argument("--after", type=int, default=0, help="resume after this execution ID")
    optimize.add_argument("--limit", type=int, default=200, help="maximum records scanned per invocation")
    optimize.add_argument("--timing-only", action="store_true", help="remove display timing from all execution statuses")
    optimize.add_argument("--detach-uploads", action="store_true", help="detach provably redundant raw uploads")

    backup = sub.add_parser("backup", help="consistent online backup to one .tar archive")
    backup.add_argument("--out", required=True, help="directory for the archive")
    backup.add_argument("--core-only", action="store_true", help="skip content.db (logs, case specs)")
    backup.add_argument("--tmp", help="scratch directory for snapshots (default: system temp)")
    backup.add_argument("--compression-level", type=int, choices=range(1, 10), default=1,
                        help="gzip level (default: 1, optimized for backup speed)")
    backup.add_argument("--config", action="append", default=[],
                        help="additional configuration file (repeatable)")
    verify = sub.add_parser("verify-backup", help="check archive hashes and SQLite integrity")
    verify.add_argument("archive")
    verify.add_argument("--tmp")
    restore = sub.add_parser("restore", help="restore an archive into the empty --data directory")
    restore.add_argument("archive")
    restore.add_argument("--content-from", help="full archive supplying content.db for a core-only archive")
    access = sub.add_parser('client-access', help='show or atomically apply client admission policy before startup')
    access.add_argument('action', choices=('show', 'apply'))
    access.add_argument('file', nargs='?')
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.data:
        parser.error("--data is required for server commands")
    if args.command == 'client-access':
        from autofusex.server import client_access
        try:
            if args.action == 'apply':
                if not args.file: parser.error('client-access apply requires FILE')
                from pathlib import Path
                client_access.write(args.data, json.loads(Path(args.file).read_text()))
            print(json.dumps(client_access.read(args.data), indent=2))
            return 0
        except (ValueError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
    if args.command in ("backup", "verify-backup", "restore"):
        # Never open (and so never create or migrate) the data directory here.
        from autofusex.server import backup as backups
        try:
            if args.command == "backup":
                path = backups.create(args.data, args.out, include_content=not args.core_only,
                                      tmp_dir=args.tmp, compression_level=args.compression_level,
                                      config_files=args.config)
                result = {"archive": str(path), "bytes": path.stat().st_size}
            elif args.command == "verify-backup":
                result = backups.verify(args.archive, tmp_dir=args.tmp)
            else:
                result = backups.restore(args.archive, args.data, args.content_from)
        except (ValueError, OSError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
            return 2
        print(json.dumps({"ok": True, **result}))
        return 0
    from autofusex.server import auth
    from autofusex.server.store import Store
    store = Store(args.data)
    try:
        if args.command == "serve":
            from autofusex.server.server import create_server
            server = create_server(args.data, args.host, args.port, read_processes=args.read_processes)
            print(f"afx server listening on http://{args.host}:{args.port}", file=sys.stderr)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0
        if args.command == "user":
            if args.action == "add":
                auth.add_user(store, args.user_id, args.role, args.name)
            else:
                auth.set_user_status(store, args.user_id, "disabled" if args.action == "disable" else "active")
            print(json.dumps({"ok": True}))
            return 0
        if args.command == "token":
            if args.action == "issue":
                token = auth.issue_token(store, args.user_id, args.expires_days)
                print(json.dumps({"ok": True, "token": token,
                                  "note": "shown once; any earlier token of this user is revoked"}))
            elif args.action == "list":
                print(json.dumps({"ok": True, "tokens": auth.list_tokens(store, args.user)}, indent=2))
            else:
                print(json.dumps({"ok": True, "revoked": auth.revoke_token(store, args.prefix)}))
            return 0
        if args.command == "rebuild-stats":
            from autofusex.server import aggregates
            with store.write() as conn:
                aggregates.rebuild(conn, store.setting(conn, "perf.tie_threshold"))
            print(json.dumps({"ok": True}))
            return 0
        if args.command == "compact-data":
            from autofusex.server.data_optimization import compact_success_details, detach_redundant_uploads
            if args.detach_uploads:
                result = detach_redundant_uploads(store, apply=args.apply, after=args.after, limit=args.limit)
            else:
                result = compact_success_details(store, apply=args.apply, batch_size=args.batch_size,
                                                 after=args.after, limit=args.limit, timing_only=args.timing_only)
            print(json.dumps({"ok": True, **result}))
            return 0
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 2
    return 2
