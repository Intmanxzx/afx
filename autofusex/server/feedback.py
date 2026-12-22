"""User suggestions and issue reports, readable by the submitter and administrators."""
from autofusex.server import db as read_db
from autofusex.server.store import now_ms

KINDS = ("suggestion", "issue")
STATUSES = ("open", "resolved")
MAX_CONTENT = 4000
_COLUMNS = "id,user_id,kind,content,created_at,status,handled_by,handled_at,handle_note"


def submit(store, principal, body):
    principal.require_write()
    kind = body.get("kind", "suggestion")
    if kind not in KINDS:
        raise ValueError("反馈类型无效")
    content = body.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("请填写反馈内容")
    content = content.strip()
    if len(content) > MAX_CONTENT:
        raise ValueError(f"反馈内容不能超过 {MAX_CONTENT} 字")
    now = now_ms()
    with store.write() as db:
        cursor = db.execute(
            "INSERT INTO feedback(user_id,kind,content,created_at) VALUES(?,?,?,?)",
            (principal.user_id, kind, content, now),
        )
        feedback_id = cursor.lastrowid
    return dict(id=feedback_id, user_id=principal.user_id, kind=kind, content=content,
                created_at=now, status="open", handled_by=None, handled_at=None, handle_note=None)


def mine(store, principal):
    principal.require_write()
    rows = read_db.fetch_all(
        store.reader(), "feedback.mine.1",
        f"SELECT {_COLUMNS} FROM feedback WHERE user_id=? ORDER BY created_at DESC, id DESC LIMIT 500",
        (principal.user_id,),
    )
    return dict(items=[dict(row) for row in rows])


def listing(store, principal):
    principal.require_admin()
    rows = read_db.fetch_all(
        store.reader(), "feedback.listing.1",
        f"SELECT {_COLUMNS} FROM feedback ORDER BY created_at DESC, id DESC LIMIT 500",
    )
    return dict(items=[dict(row) for row in rows])


def set_status(store, principal, feedback_id, body):
    principal.require_admin()
    status = body.get("status")
    if status not in STATUSES:
        raise ValueError("无效的反馈状态")
    note = body.get("note")
    if note is not None:
        if not isinstance(note, str) or len(note) > 2000:
            raise ValueError("处理备注不能超过 2000 字")
        note = note.strip() or None
    now = now_ms()
    with store.write() as db:
        row = read_db.fetch_one(db, "feedback.set_status.1",
            "SELECT id,status,handle_note,handled_by,handled_at FROM feedback WHERE id=?", (feedback_id,))
        if row is None:
            raise LookupError("反馈不存在")
        if note is None:
            note = row["handle_note"]
        if status == row["status"]:
            handler = row["handled_by"]
            handled_at = row["handled_at"]
        elif status == "resolved":
            handler, handled_at = principal.user_id, now
        else:
            handler, handled_at = None, None
        db.execute("UPDATE feedback SET status=?, handled_by=?, handled_at=?, handle_note=? WHERE id=?",
                   (status, handler, handled_at, note, feedback_id))
    return dict(id=feedback_id, status=status, handled_by=handler, handled_at=handled_at, handle_note=note)
