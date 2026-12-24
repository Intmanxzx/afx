import sqlite3

from autofusex.server import schema


def test_migration_86_allows_case_issue_and_preserves_reports(tmp_path):
    conn = sqlite3.connect(tmp_path / "core.db", isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    schema.apply(conn, "main", [m for m in schema.CORE if m[0] <= 85])
    assert conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 85
    conn.execute(
        "INSERT INTO issues(issue_id,dimension,backend,signature,category,title,status,first_seen_at,last_seen_at,updated_at) "
        "VALUES('F1','function','af-legacy',x'00','c','title','open',1,1,1)")
    conn.execute(
        "INSERT INTO issue_report_versions(issue_id,version,content,actor,at) VALUES('F1',1,'report','user',1)")
    conn.execute(
        "INSERT INTO agent_clusters(cluster_id,dimension,title,summary,status,confidence,created_at,updated_at) "
        "VALUES('AC1','function','title','summary','active',0.9,1,1)")
    schema.apply(conn, "main", [m for m in schema.CORE if m[0] <= 86])
    assert conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 86
    assert conn.execute("SELECT COUNT(*) FROM issue_report_versions WHERE issue_id='F1'").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM agent_clusters WHERE cluster_id='AC1'").fetchone()[0] == 1
    conn.execute(
        "INSERT INTO issues(issue_id,dimension,backend,signature,category,title,status,issue_type,first_seen_at,last_seen_at,updated_at) "
        "VALUES('C1','case_issue','af-legacy',x'01','Agent 聚类','case issue','open','C',1,1,1)")
    conn.execute(
        "INSERT INTO agent_clusters(cluster_id,dimension,title,summary,status,confidence,created_at,updated_at) "
        "VALUES('AC2','case_issue','title','summary','active',0.9,1,1)")
    assert not conn.execute("PRAGMA foreign_key_check").fetchall()
