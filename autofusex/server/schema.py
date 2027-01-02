"""Ordered schema migrations for the three platform databases.

Each migration is applied once and recorded in schema_migrations of the
database it belongs to. New nullable columns are added with ALTER TABLE in a
later migration; there are no placeholder extension columns (design 4.9).
"""
from __future__ import annotations

import sqlite3
import time

CORE = [
    (1, """
CREATE TABLE users(
  user_id TEXT PRIMARY KEY,
  display_name TEXT,
  role TEXT NOT NULL CHECK(role IN ('admin','developer','viewer')),
  status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','disabled')),
  created_at INTEGER NOT NULL,
  last_seen_at INTEGER,
  attrs TEXT
);
CREATE TABLE user_tokens(
  token_id INTEGER PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(user_id),
  kind TEXT NOT NULL CHECK(kind IN ('client','agent','web')),
  token_prefix TEXT NOT NULL,
  token_hash BLOB NOT NULL UNIQUE,
  scopes TEXT NOT NULL,
  expires_at INTEGER,
  revoked_at INTEGER,
  created_at INTEGER NOT NULL,
  last_used_at INTEGER
);
CREATE INDEX user_tokens_user ON user_tokens(user_id);

CREATE TABLE clients(
  client_id INTEGER PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(user_id),
  machine_id TEXT NOT NULL,
  hostname TEXT,
  npu_arch TEXT,
  afx_version TEXT,
  backend_versions TEXT,
  first_seen_at INTEGER NOT NULL,
  last_seen_at INTEGER NOT NULL,
  attrs TEXT,
  UNIQUE(user_id, machine_id)
);

CREATE TABLE runs(
  run_id INTEGER PRIMARY KEY,
  run_uuid TEXT NOT NULL UNIQUE,
  user_id TEXT NOT NULL,
  client_id INTEGER NOT NULL REFERENCES clients(client_id),
  kind TEXT NOT NULL CHECK(kind IN ('fuzz','retest','verify','regress','import')),
  created_at INTEGER NOT NULL,
  attrs TEXT
);

CREATE TABLE environments(
  env_id INTEGER PRIMARY KEY,
  env_hash BLOB NOT NULL UNIQUE,
  cann TEXT, python TEXT, torch TEXT, torch_npu TEXT, backend_version TEXT,
  afx TEXT, nnsmith TEXT, os TEXT, cpu_arch TEXT, gcc TEXT
);

CREATE TABLE cases(
  case_id INTEGER PRIMARY KEY,
  case_key TEXT NOT NULL UNIQUE,
  case_source TEXT NOT NULL CHECK(case_source IN ('nnsmith','baize_tf','baize_torch','model')),
  case_revision INTEGER NOT NULL DEFAULT 1,
  graph_fingerprint BLOB,
  is_dynamic INTEGER NOT NULL,
  shape_count INTEGER NOT NULL,
  node_count INTEGER,
  op_types TEXT,
  dtypes TEXT,
  max_dim INTEGER,
  max_numel INTEGER,
  spec_content_id INTEGER,
  import_source_id INTEGER,
  external_ref TEXT,
  first_seen_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL,
  attrs TEXT
);

CREATE TABLE case_revisions(
  case_id INTEGER NOT NULL,
  revision INTEGER NOT NULL,
  graph_fingerprint BLOB,
  created_at INTEGER NOT NULL,
  PRIMARY KEY(case_id, revision)
) WITHOUT ROWID;
CREATE INDEX case_revisions_fingerprint ON case_revisions(case_id, graph_fingerprint);

CREATE TABLE feature_registry(
  feature_id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  kind TEXT NOT NULL CHECK(kind IN ('discrete','numeric')),
  groupable INTEGER NOT NULL DEFAULT 0,
  axis INTEGER NOT NULL DEFAULT 0,
  extractor_version INTEGER NOT NULL DEFAULT 1,
  created_at INTEGER NOT NULL
);
CREATE TABLE feature_values(
  value_id INTEGER PRIMARY KEY,
  feature_id INTEGER NOT NULL REFERENCES feature_registry(feature_id),
  value TEXT NOT NULL,
  UNIQUE(feature_id, value)
);
CREATE TABLE case_features(
  case_id INTEGER NOT NULL,
  feature_id INTEGER NOT NULL,
  value_id INTEGER NOT NULL,
  PRIMARY KEY(case_id, feature_id, value_id)
) WITHOUT ROWID;
CREATE INDEX case_features_value ON case_features(value_id, case_id);
CREATE TABLE case_metrics(
  feature_id INTEGER NOT NULL,
  case_id INTEGER NOT NULL,
  value REAL NOT NULL,
  PRIMARY KEY(feature_id, case_id)
) WITHOUT ROWID;

CREATE TABLE executions(
  exec_id INTEGER PRIMARY KEY,
  exec_uuid TEXT NOT NULL UNIQUE,
  content_hash BLOB NOT NULL,
  case_id INTEGER NOT NULL REFERENCES cases(case_id),
  case_revision INTEGER NOT NULL,
  backend TEXT NOT NULL,
  npu_arch TEXT NOT NULL DEFAULT '',
  user_id TEXT NOT NULL,
  client_id INTEGER NOT NULL,
  run_id INTEGER NOT NULL,
  run_kind TEXT NOT NULL,
  env_id INTEGER NOT NULL REFERENCES environments(env_id),
  function_status TEXT NOT NULL,
  fail_stage TEXT,
  accuracy_status TEXT,
  accuracy_ref TEXT,
  max_abs_err REAL,
  max_rel_err REAL,
  compile_ns INTEGER,
  kernel_ns INTEGER,
  e2e_ns INTEGER NOT NULL,
  log_summary TEXT,
  log_content_id INTEGER,
  issue_signature BLOB,
  created_at INTEGER NOT NULL,
  received_at INTEGER NOT NULL,
  attrs TEXT
);
CREATE INDEX executions_case ON executions(case_id, created_at DESC);
CREATE INDEX executions_run ON executions(run_id);
CREATE INDEX executions_signature ON executions(issue_signature) WHERE issue_signature IS NOT NULL;

CREATE TABLE execution_shapes(
  exec_id INTEGER NOT NULL,
  shape_index INTEGER NOT NULL,
  function_status TEXT NOT NULL,
  accuracy_status TEXT,
  max_abs_err REAL,
  max_rel_err REAL,
  kernel_ns INTEGER,
  e2e_ns INTEGER,
  PRIMARY KEY(exec_id, shape_index)
) WITHOUT ROWID;

CREATE TABLE execution_heads(
  case_id INTEGER NOT NULL,
  backend TEXT NOT NULL,
  npu_arch TEXT NOT NULL,
  exec_id INTEGER NOT NULL,
  PRIMARY KEY(case_id, backend, npu_arch)
) WITHOUT ROWID;
CREATE INDEX execution_heads_backend ON execution_heads(backend, case_id);

CREATE TABLE upload_requests(
  user_id TEXT NOT NULL,
  request_key TEXT NOT NULL,
  body_hash BLOB NOT NULL,
  response TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  PRIMARY KEY(user_id, request_key)
) WITHOUT ROWID;

CREATE TABLE platform_settings(
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  revision INTEGER NOT NULL DEFAULT 1,
  updated_by TEXT,
  updated_at INTEGER NOT NULL
);
CREATE TABLE audit_log(
  audit_id INTEGER PRIMARY KEY,
  at INTEGER NOT NULL,
  actor TEXT NOT NULL,
  action TEXT NOT NULL,
  detail TEXT
);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT INTO meta(key, value) VALUES('ingest_seq', '0');
INSERT INTO meta(key, value) VALUES('case_count', '0');
"""),
    (2, """
CREATE TABLE issues(
  issue_no INTEGER PRIMARY KEY,
  issue_id TEXT NOT NULL UNIQUE,
  dimension TEXT NOT NULL CHECK(dimension IN ('function','accuracy','performance')),
  backend TEXT NOT NULL,
  signature BLOB NOT NULL,
  category TEXT NOT NULL,
  title TEXT NOT NULL,
  log_summary TEXT,
  status TEXT NOT NULL CHECK(status IN ('open','claimed','verifying','regressing','summarizing','resolved','closed')),
  priority INTEGER NOT NULL DEFAULT 0,
  case_count INTEGER NOT NULL DEFAULT 0,
  owner_user TEXT,
  agent_id TEXT,
  lease_id TEXT,
  lease_expires_at INTEGER,
  fix_version TEXT,
  fix_sha256 TEXT,
  fix_ref TEXT,
  knowledge_id TEXT,
  caused_by TEXT,
  duplicate_of TEXT,
  close_reason TEXT,
  round_no INTEGER NOT NULL DEFAULT 0,
  first_seen_at INTEGER NOT NULL,
  last_seen_at INTEGER NOT NULL,
  claimed_at INTEGER,
  resolved_at INTEGER,
  updated_at INTEGER NOT NULL,
  attrs TEXT,
  UNIQUE(dimension, backend, signature)
);
CREATE INDEX issues_status ON issues(status, dimension, backend, priority DESC);
CREATE INDEX issues_owner ON issues(owner_user, agent_id) WHERE lease_id IS NOT NULL;
CREATE TABLE issue_signature_alias(
  dimension TEXT NOT NULL,
  backend TEXT NOT NULL,
  signature BLOB NOT NULL,
  issue_id TEXT NOT NULL,
  PRIMARY KEY(dimension, backend, signature)
) WITHOUT ROWID;
CREATE TABLE issue_cases(
  issue_id TEXT NOT NULL,
  case_id INTEGER NOT NULL,
  role TEXT NOT NULL CHECK(role IN ('affected','regression')),
  npu_arch TEXT NOT NULL,
  pick_reason TEXT,
  case_revision INTEGER NOT NULL,
  stale INTEGER NOT NULL DEFAULT 0,
  first_exec_id INTEGER,
  last_exec_id INTEGER,
  round_no INTEGER,
  result TEXT,
  added_at INTEGER NOT NULL,
  PRIMARY KEY(issue_id, role, case_id, npu_arch)
) WITHOUT ROWID;
CREATE INDEX issue_cases_case ON issue_cases(case_id);
CREATE TABLE issue_rounds(
  issue_id TEXT NOT NULL,
  round_no INTEGER NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN ('verify','regress')),
  fix_version TEXT NOT NULL,
  fix_sha256 TEXT NOT NULL,
  selection_seed INTEGER,
  started_at INTEGER NOT NULL,
  finished_at INTEGER,
  outcome TEXT,
  pass_count INTEGER NOT NULL DEFAULT 0,
  fail_count INTEGER NOT NULL DEFAULT 0,
  invalid_count INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(issue_id, round_no)
) WITHOUT ROWID;
CREATE TABLE issue_events(
  event_id INTEGER PRIMARY KEY,
  issue_id TEXT NOT NULL,
  at INTEGER NOT NULL,
  actor TEXT NOT NULL,
  kind TEXT NOT NULL,
  from_status TEXT,
  to_status TEXT,
  detail TEXT
);
CREATE INDEX issue_events_issue ON issue_events(issue_id, event_id);

CREATE TABLE regression_pins(
  pin_id INTEGER PRIMARY KEY,
  scope TEXT NOT NULL CHECK(scope IN ('global','feature','issue')),
  scope_value TEXT NOT NULL,
  case_id INTEGER NOT NULL,
  added_by TEXT NOT NULL,
  reason TEXT,
  created_at INTEGER NOT NULL,
  revoked_at INTEGER
);
CREATE INDEX regression_pins_scope ON regression_pins(scope, scope_value) WHERE revoked_at IS NULL;

CREATE TABLE retest_tasks(
  task_id INTEGER PRIMARY KEY,
  issue_id TEXT NOT NULL,
  round_no INTEGER NOT NULL,
  case_id INTEGER NOT NULL,
  npu_arch TEXT NOT NULL,
  backends TEXT NOT NULL,
  required_backend TEXT NOT NULL,
  required_version TEXT NOT NULL,
  required_sha256 TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('pending','leased','done','invalid','cancelled')),
  client_id INTEGER,
  lease_id TEXT,
  lease_expires_at INTEGER,
  attempts INTEGER NOT NULL DEFAULT 0,
  result TEXT,
  detail TEXT,
  created_at INTEGER NOT NULL,
  finished_at INTEGER
);
CREATE INDEX retest_tasks_queue ON retest_tasks(status, npu_arch, required_backend, required_version);
CREATE INDEX retest_tasks_round ON retest_tasks(issue_id, round_no);
CREATE TABLE retest_task_execs(
  task_id INTEGER NOT NULL,
  exec_id INTEGER NOT NULL,
  PRIMARY KEY(task_id, exec_id)
) WITHOUT ROWID;

CREATE TABLE knowledge(
  knowledge_no INTEGER PRIMARY KEY,
  knowledge_id TEXT NOT NULL UNIQUE,
  kind TEXT NOT NULL,
  title TEXT NOT NULL,
  keywords TEXT NOT NULL,
  ops TEXT, dtypes TEXT, backends TEXT,
  graph_pattern TEXT,
  symptom TEXT, root_cause TEXT, solution TEXT, applicability TEXT,
  evidence TEXT,
  version_range TEXT,
  confidence TEXT NOT NULL CHECK(confidence IN ('verified','measured','proposed')),
  status TEXT NOT NULL CHECK(status IN ('draft','published','deprecated')),
  author_user TEXT NOT NULL,
  agent_id TEXT,
  body_md TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL,
  attrs TEXT
);
CREATE TABLE knowledge_links(
  knowledge_id TEXT NOT NULL,
  target_kind TEXT NOT NULL CHECK(target_kind IN ('issue','case','knowledge')),
  target_id TEXT NOT NULL,
  PRIMARY KEY(knowledge_id, target_kind, target_id)
) WITHOUT ROWID;
CREATE VIRTUAL TABLE knowledge_fts USING fts5(title, keywords, body, tokenize='trigram');
CREATE TABLE agent_requests(
  user_id TEXT NOT NULL,
  request_key TEXT NOT NULL,
  route TEXT NOT NULL,
  body_hash BLOB NOT NULL,
  status INTEGER NOT NULL,
  response TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  PRIMARY KEY(user_id, request_key)
) WITHOUT ROWID;
"""),
    (3, """
ALTER TABLE clients ADD COLUMN target_afx_version TEXT;
ALTER TABLE clients ADD COLUMN last_heartbeat_at INTEGER;
ALTER TABLE clients ADD COLUMN busy INTEGER;
ALTER TABLE clients ADD COLUMN pending_uploads INTEGER;
CREATE TABLE metric_rollups(
  client_id INTEGER NOT NULL,
  hour INTEGER NOT NULL,
  executions INTEGER NOT NULL DEFAULT 0,
  uploads INTEGER NOT NULL DEFAULT 0,
  upload_errors INTEGER NOT NULL DEFAULT 0,
  retests INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(client_id, hour)
) WITHOUT ROWID;
CREATE INDEX metric_rollups_hour ON metric_rollups(hour);
ALTER TABLE retest_tasks ADD COLUMN task_kind TEXT;
ALTER TABLE retest_tasks ADD COLUMN requested_by TEXT;
ALTER TABLE retest_tasks ADD COLUMN batch TEXT;
CREATE INDEX retest_tasks_batch ON retest_tasks(requested_by, batch) WHERE batch IS NOT NULL;
CREATE TABLE import_sources(
  import_id INTEGER PRIMARY KEY,
  framework TEXT NOT NULL CHECK(framework IN ('baize_tf','baize_torch')),
  package_version TEXT,
  user_id TEXT NOT NULL,
  case_count INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER NOT NULL,
  attrs TEXT
);
CREATE TABLE model_jobs(
  job_id TEXT PRIMARY KEY,
  model_name TEXT NOT NULL,
  model_kind TEXT NOT NULL CHECK(model_kind IN ('rec','llm')),
  config_content_id INTEGER,
  backend TEXT NOT NULL,
  npu_arch TEXT,
  env_id INTEGER,
  user_id TEXT NOT NULL,
  client_id INTEGER,
  status TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  finished_at INTEGER,
  attrs TEXT
);
CREATE TABLE model_reports(
  job_id TEXT NOT NULL,
  metric TEXT NOT NULL,
  value REAL,
  content_id INTEGER,
  PRIMARY KEY(job_id, metric)
) WITHOUT ROWID;
"""),
    (4, """
ALTER TABLE clients ADD COLUMN ordinal INTEGER;
ALTER TABLE clients ADD COLUMN display_name TEXT;
ALTER TABLE clients ADD COLUMN runtime TEXT;
ALTER TABLE clients ADD COLUMN runtime_at INTEGER;
ALTER TABLE executions ADD COLUMN detail_content_id INTEGER;
ALTER TABLE executions ADD COLUMN classifier_version INTEGER;
ALTER TABLE executions ADD COLUMN failure_owner TEXT;
CREATE TABLE efficiency_windows(
  client_id INTEGER NOT NULL,
  window_id TEXT NOT NULL,
  received_at INTEGER NOT NULL,
  payload TEXT NOT NULL,
  PRIMARY KEY(client_id, window_id)
) WITHOUT ROWID;
CREATE INDEX efficiency_windows_time ON efficiency_windows(received_at);
"""),
    # Short IDs: ISS-F-000254 -> F254, KB-000012 -> K12 (one token, double-click copies it).
    (5, """
UPDATE issues SET issue_id=substr(issue_id,5,1) || CAST(substr(issue_id,7) AS INTEGER) WHERE issue_id LIKE 'ISS-%';
UPDATE issues SET caused_by=substr(caused_by,5,1) || CAST(substr(caused_by,7) AS INTEGER) WHERE caused_by LIKE 'ISS-%';
UPDATE issues SET duplicate_of=substr(duplicate_of,5,1) || CAST(substr(duplicate_of,7) AS INTEGER) WHERE duplicate_of LIKE 'ISS-%';
UPDATE issues SET knowledge_id='K' || CAST(substr(knowledge_id,4) AS INTEGER) WHERE knowledge_id LIKE 'KB-%';
UPDATE issue_signature_alias SET issue_id=substr(issue_id,5,1) || CAST(substr(issue_id,7) AS INTEGER) WHERE issue_id LIKE 'ISS-%';
UPDATE issue_cases SET issue_id=substr(issue_id,5,1) || CAST(substr(issue_id,7) AS INTEGER) WHERE issue_id LIKE 'ISS-%';
UPDATE issue_rounds SET issue_id=substr(issue_id,5,1) || CAST(substr(issue_id,7) AS INTEGER) WHERE issue_id LIKE 'ISS-%';
UPDATE issue_events SET issue_id=substr(issue_id,5,1) || CAST(substr(issue_id,7) AS INTEGER) WHERE issue_id LIKE 'ISS-%';
UPDATE retest_tasks SET issue_id=substr(issue_id,5,1) || CAST(substr(issue_id,7) AS INTEGER) WHERE issue_id LIKE 'ISS-%';
UPDATE regression_pins SET scope_value=substr(scope_value,5,1) || CAST(substr(scope_value,7) AS INTEGER) WHERE scope='issue' AND scope_value LIKE 'ISS-%';
UPDATE knowledge SET knowledge_id='K' || CAST(substr(knowledge_id,4) AS INTEGER) WHERE knowledge_id LIKE 'KB-%';
UPDATE knowledge_links SET knowledge_id='K' || CAST(substr(knowledge_id,4) AS INTEGER) WHERE knowledge_id LIKE 'KB-%';
UPDATE knowledge_links SET target_id=substr(target_id,5,1) || CAST(substr(target_id,7) AS INTEGER) WHERE target_kind='issue' AND target_id LIKE 'ISS-%';
UPDATE knowledge_links SET target_id='K' || CAST(substr(target_id,4) AS INTEGER) WHERE target_kind='knowledge' AND target_id LIKE 'KB-%';
"""),
    # Ops throughput counts executions by when they ran.
    (6, """
CREATE INDEX executions_created ON executions(created_at);
"""),
    # One token per user, full access for the user's role: drop token kind and scopes.
    (7, """
CREATE TABLE user_tokens_new(
  token_id INTEGER PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(user_id),
  token_prefix TEXT NOT NULL,
  token_hash BLOB NOT NULL UNIQUE,
  expires_at INTEGER,
  revoked_at INTEGER,
  created_at INTEGER NOT NULL,
  last_used_at INTEGER
);
INSERT INTO user_tokens_new SELECT token_id, user_id, token_prefix, token_hash, expires_at, revoked_at, created_at, last_used_at FROM user_tokens;
DROP TABLE user_tokens;
ALTER TABLE user_tokens_new RENAME TO user_tokens;
CREATE INDEX user_tokens_user ON user_tokens(user_id);
"""),
    (8, """
ALTER TABLE clients ADD COLUMN deleted_at INTEGER;
CREATE INDEX clients_active ON clients(deleted_at, last_seen_at);
"""),
    (9, """
ALTER TABLE clients ADD COLUMN client_home TEXT;
"""),
    (10, """
ALTER TABLE clients ADD COLUMN devices TEXT;
"""),
    (11, None),  # Repair attribution columns omitted by already-applied migration 4.
    (12, "ALTER TABLE clients ADD COLUMN update_request_id TEXT;"),
    (13, """
CREATE TABLE registration_requests(
 id INTEGER PRIMARY KEY,
 user_id TEXT NOT NULL,
 receipt_hash BLOB NOT NULL UNIQUE,
 status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected','claimed','expired')),
 created_at INTEGER NOT NULL,
 expires_at INTEGER NOT NULL,
 reviewed_by TEXT
);
CREATE UNIQUE INDEX registration_pending_user ON registration_requests(user_id) WHERE status IN ('pending','approved');
"""),
    (14, """
ALTER TABLE clients ADD COLUMN target_daemon_state TEXT;
ALTER TABLE clients ADD COLUMN daemon_request_id TEXT;
"""),
    (15, """
ALTER TABLE clients ADD COLUMN update_status TEXT;
"""),
    (16, """
ALTER TABLE clients ADD COLUMN daemon_state TEXT;
ALTER TABLE clients ADD COLUMN daemon_state_at INTEGER;
"""),
    (17, """
CREATE TABLE source_cases(case_key TEXT PRIMARY KEY, revision TEXT NOT NULL, owner TEXT NOT NULL,
  workload TEXT NOT NULL, bundle TEXT NOT NULL, created_at INTEGER NOT NULL);
CREATE TABLE source_jobs(job_id TEXT PRIMARY KEY, owner TEXT NOT NULL, case_key TEXT NOT NULL,
  spec TEXT NOT NULL, state TEXT NOT NULL, machine_id TEXT, lease_id TEXT, lease_until INTEGER,
  result TEXT, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
CREATE INDEX source_jobs_pending ON source_jobs(state, created_at);
CREATE TABLE source_artifacts(job_id TEXT NOT NULL,path TEXT NOT NULL,content_id INTEGER NOT NULL,PRIMARY KEY(job_id,path));
"""),
    (18, """
ALTER TABLE executions ADD COLUMN upload_protocol_version INTEGER NOT NULL DEFAULT 1;
ALTER TABLE executions ADD COLUMN capture_version INTEGER NOT NULL DEFAULT 1;
ALTER TABLE executions ADD COLUMN reported_status TEXT;
ALTER TABLE executions ADD COLUMN reported_stage TEXT;
ALTER TABLE executions ADD COLUMN raw_upload_content_id INTEGER;
CREATE TABLE classification_changes(
 batch_id TEXT NOT NULL, exec_id INTEGER NOT NULL, before_json TEXT NOT NULL,
 after_json TEXT NOT NULL, PRIMARY KEY(batch_id,exec_id));
"""),
    # Match the list ordering so page jumps walk narrow index entries.
    (19, """
CREATE INDEX issues_page ON issues(
 CASE WHEN status IN ('claimed','verifying','regressing','summarizing') THEN 0 WHEN status='open' THEN 1 ELSE 2 END, case_count DESC, issue_no DESC);
CREATE INDEX issues_page_dimension ON issues(dimension,
 CASE WHEN status IN ('claimed','verifying','regressing','summarizing') THEN 0 WHEN status='open' THEN 1 ELSE 2 END, case_count DESC, issue_no DESC);
CREATE INDEX issues_page_status ON issues(dimension, status,
 CASE WHEN status IN ('claimed','verifying','regressing','summarizing') THEN 0 WHEN status='open' THEN 1 ELSE 2 END, case_count DESC, issue_no DESC);
"""),
    (20, """
ALTER TABLE issues ADD COLUMN treatment TEXT NOT NULL DEFAULT 'normal' CHECK(treatment IN ('ignore','low','normal','high'));
ALTER TABLE issues ADD COLUMN primary_category TEXT NOT NULL DEFAULT 'Unknown';
ALTER TABLE issues ADD COLUMN cluster_generation INTEGER NOT NULL DEFAULT 1;
ALTER TABLE issue_cases RENAME TO issue_cases_old;
CREATE TABLE issue_cases(
 issue_id TEXT NOT NULL, case_id INTEGER NOT NULL, role TEXT NOT NULL,
 npu_arch TEXT NOT NULL, backend TEXT NOT NULL DEFAULT '', pick_reason TEXT,
 case_revision INTEGER NOT NULL, stale INTEGER NOT NULL DEFAULT 0,
 first_exec_id INTEGER, last_exec_id INTEGER, round_no INTEGER, result TEXT,
 added_at INTEGER NOT NULL,
 PRIMARY KEY(issue_id,role,case_id,npu_arch,backend)
) WITHOUT ROWID;
INSERT INTO issue_cases SELECT ic.issue_id,ic.case_id,ic.role,ic.npu_arch,
 COALESCE((SELECT backend FROM executions WHERE exec_id=ic.last_exec_id),
 (SELECT backend FROM issues WHERE issue_id=ic.issue_id)),ic.pick_reason,
 ic.case_revision,ic.stale,ic.first_exec_id,ic.last_exec_id,ic.round_no,ic.result,ic.added_at FROM issue_cases_old ic;
DROP TABLE issue_cases_old;
CREATE INDEX issue_cases_case ON issue_cases(case_id,backend,npu_arch);
CREATE TABLE issue_current(case_id INTEGER NOT NULL,backend TEXT NOT NULL,npu_arch TEXT NOT NULL,
 issue_id TEXT NOT NULL,exec_id INTEGER NOT NULL,PRIMARY KEY(case_id,backend,npu_arch)) WITHOUT ROWID;
CREATE INDEX issue_current_issue ON issue_current(issue_id,case_id);
CREATE INDEX issue_current_exec ON issue_current(exec_id);
CREATE UNIQUE INDEX issues_cluster_v2 ON issues(dimension,signature) WHERE cluster_generation=2;
"""),

    (21, """
ALTER TABLE retest_tasks ADD COLUMN assigned_user TEXT;
UPDATE retest_tasks SET assigned_user=requested_by WHERE issue_id='';
CREATE INDEX retest_tasks_assignee ON retest_tasks(assigned_user,status,npu_arch,required_backend);
"""),
    (22, """
ALTER TABLE retest_tasks ADD COLUMN case_revision INTEGER;
UPDATE retest_tasks SET case_revision=(SELECT case_revision FROM cases c WHERE c.case_id=retest_tasks.case_id);
CREATE TABLE case_coverage(
 case_id INTEGER NOT NULL, case_revision INTEGER NOT NULL, backend TEXT NOT NULL, npu_arch TEXT NOT NULL,
 reason TEXT NOT NULL, task_id INTEGER NOT NULL, installed TEXT NOT NULL, observed_at INTEGER NOT NULL,
 PRIMARY KEY(case_id,case_revision,backend,npu_arch));
INSERT OR IGNORE INTO case_coverage
 SELECT t.case_id,t.case_revision,t.required_backend,t.npu_arch,t.detail,t.task_id,'{}',t.finished_at
 FROM retest_tasks t JOIN cases c ON c.case_id=t.case_id
 WHERE t.result='invalid' AND t.detail='no_autofuse_coverage'
 AND t.required_backend IN ('af-mlir','af-legacy') AND t.created_at>=c.updated_at;
"""),
    (23, """
ALTER TABLE executions ADD COLUMN invalid_reason TEXT;
ALTER TABLE executions ADD COLUMN pre_invalid_status TEXT;
UPDATE executions SET invalid_reason='no_autofuse_coverage',pre_invalid_status=function_status,function_status='invalid' WHERE exec_id IN (
 SELECT h.exec_id FROM execution_heads h JOIN case_coverage c
 ON c.case_id=h.case_id AND c.backend=h.backend AND c.npu_arch=h.npu_arch
 JOIN executions e ON e.exec_id=h.exec_id AND e.case_revision=c.case_revision);
UPDATE meta SET value=CAST(value AS INTEGER)+1 WHERE key='ingest_seq';
"""),
    (24, """
UPDATE executions SET function_status='unsupported'
 WHERE function_status='invalid' AND invalid_reason='no_autofuse_coverage';
UPDATE meta SET value=CAST(value AS INTEGER)+1 WHERE key='ingest_seq';
"""),
]

CORE.append((25, """
CREATE TABLE classification_jobs(
 job_id TEXT PRIMARY KEY, actor TEXT NOT NULL, request_key TEXT NOT NULL,
 rules TEXT NOT NULL, status TEXT NOT NULL, phase TEXT NOT NULL,
 scanned INTEGER NOT NULL DEFAULT 0, matched INTEGER NOT NULL DEFAULT 0,
 result TEXT, error TEXT, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL,
 UNIQUE(actor,request_key)
);
CREATE UNIQUE INDEX classification_jobs_active ON classification_jobs((1)) WHERE status IN ('queued','running');
"""))

CORE.append((26, """
CREATE TABLE classification_previews(
 preview_id TEXT PRIMARY KEY, actor TEXT NOT NULL, rules TEXT NOT NULL, changes TEXT NOT NULL, created_at INTEGER NOT NULL
);
ALTER TABLE classification_jobs ADD COLUMN preview_id TEXT;
"""))

CORE.append((27, """
ALTER TABLE issues ADD COLUMN similar_to TEXT;
ALTER TABLE issues ADD COLUMN canonical_signature BLOB;
ALTER TABLE issues ADD COLUMN frozen_at INTEGER;
UPDATE issues SET frozen_at=updated_at WHERE status IN ('regressing','summarizing','resolved','closed');
CREATE INDEX issues_canonical ON issues(dimension,canonical_signature);
CREATE TRIGGER issues_freeze AFTER UPDATE OF status ON issues
WHEN NEW.status IN ('regressing','summarizing','resolved','closed') AND NEW.frozen_at IS NULL
BEGIN
 UPDATE issues SET frozen_at=NEW.updated_at WHERE issue_no=NEW.issue_no;
END;
"""))

CORE.append((28, "ALTER TABLE issue_rounds ADD COLUMN reuse_regression INTEGER NOT NULL DEFAULT 0;"))

# Counters commit atomically with uploads; homepage reads one fixed-size row.
CORE.append((29, """
CREATE TABLE overview_totals(
 id INTEGER PRIMARY KEY CHECK(id=1),
 case_count INTEGER NOT NULL, shape_count INTEGER NOT NULL,
 record_count INTEGER NOT NULL, execution_count INTEGER NOT NULL
);
CREATE TABLE overview_records(
 case_id INTEGER NOT NULL, backend TEXT NOT NULL, execution_count INTEGER NOT NULL,
 PRIMARY KEY(case_id, backend)
) WITHOUT ROWID;
INSERT INTO overview_records SELECT case_id, backend, COUNT(*) FROM executions GROUP BY case_id, backend;
INSERT INTO overview_totals SELECT 1, COUNT(*), COALESCE(SUM(shape_count),0),
 (SELECT COUNT(*) FROM overview_records), (SELECT COUNT(*) FROM executions) FROM cases;
CREATE TRIGGER overview_case_insert AFTER INSERT ON cases BEGIN
 UPDATE overview_totals SET case_count=case_count+1, shape_count=shape_count+NEW.shape_count;
END;
CREATE TRIGGER overview_case_delete AFTER DELETE ON cases BEGIN
 UPDATE overview_totals SET case_count=case_count-1, shape_count=shape_count-OLD.shape_count;
END;
CREATE TRIGGER overview_case_update AFTER UPDATE OF shape_count ON cases BEGIN
 UPDATE overview_totals SET shape_count=shape_count+NEW.shape_count-OLD.shape_count;
END;
CREATE TRIGGER overview_record_insert AFTER INSERT ON overview_records BEGIN
 UPDATE overview_totals SET record_count=record_count+1;
END;
CREATE TRIGGER overview_record_delete AFTER DELETE ON overview_records BEGIN
 UPDATE overview_totals SET record_count=record_count-1;
END;
CREATE TRIGGER overview_execution_insert AFTER INSERT ON executions BEGIN
 INSERT INTO overview_records VALUES(NEW.case_id, NEW.backend, 1)
 ON CONFLICT(case_id,backend) DO UPDATE SET execution_count=execution_count+1;
 UPDATE overview_totals SET execution_count=execution_count+1;
END;
CREATE TRIGGER overview_execution_delete AFTER DELETE ON executions BEGIN
 UPDATE overview_records SET execution_count=execution_count-1 WHERE case_id=OLD.case_id AND backend=OLD.backend;
 DELETE FROM overview_records WHERE case_id=OLD.case_id AND backend=OLD.backend AND execution_count=0;
 UPDATE overview_totals SET execution_count=execution_count-1;
END;
CREATE TRIGGER overview_execution_move AFTER UPDATE OF case_id,backend ON executions
WHEN NEW.case_id<>OLD.case_id OR NEW.backend<>OLD.backend BEGIN
 UPDATE overview_records SET execution_count=execution_count-1 WHERE case_id=OLD.case_id AND backend=OLD.backend;
 DELETE FROM overview_records WHERE case_id=OLD.case_id AND backend=OLD.backend AND execution_count=0;
 INSERT INTO overview_records VALUES(NEW.case_id, NEW.backend, 1)
 ON CONFLICT(case_id,backend) DO UPDATE SET execution_count=execution_count+1;
END;
"""))

# Revision changes are transactional, including maintenance SQL outside Store.
_read_revision_sql = """
CREATE TABLE read_revision(id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL);
INSERT INTO read_revision VALUES(1,0);
"""
for _table in ('cases', 'executions', 'execution_heads', 'case_features', 'feature_registry',
               'feature_values', 'issues', 'issue_cases', 'issue_current'):
    for _event in ('INSERT', 'UPDATE', 'DELETE'):
        _read_revision_sql += f"""
CREATE TRIGGER read_revision_{_table}_{_event.lower()} AFTER {_event} ON {_table} BEGIN
 UPDATE read_revision SET revision=revision+1 WHERE id=1;
END;
"""
for _table, _columns in (('users', 'user_id,display_name'), ('clients', 'display_name')):
    for _event in ('INSERT', 'UPDATE OF ' + _columns, 'DELETE'):
        _read_revision_sql += f"""
CREATE TRIGGER read_revision_{_table}_{_event.split()[0].lower()} AFTER {_event} ON {_table} BEGIN
 UPDATE read_revision SET revision=revision+1 WHERE id=1;
END;
"""
CORE.append((30, _read_revision_sql))
CORE.append((31, """
CREATE INDEX executions_filter ON executions(exec_id,backend,npu_arch,function_status,fail_stage,accuracy_status,user_id);
"""))

CORE.append((32, """
-- A closing administrator is not necessarily the holder. Recover only a claim
-- that was not subsequently released, expired, withdrawn or reassigned.
CREATE TEMP TABLE issue_owner_recovery AS
SELECT i.issue_id, e.actor AS owner_user, e.detail AS agent_id, e.at AS claimed_at
FROM issues i JOIN issue_events e ON e.event_id=(
 SELECT MAX(h.event_id) FROM issue_events h WHERE h.issue_id=i.issue_id AND (
  h.kind IN ('claimed','released','lease_expired','work_withdrawn') OR
  (h.kind='admin_status_changed' AND h.to_status IN ('open','claimed'))))
WHERE i.status IN ('resolved','closed') AND i.owner_user IS NULL AND i.agent_id IS NULL
 AND i.lease_id IS NULL AND e.kind='claimed';
UPDATE issues SET
 owner_user=(SELECT r.owner_user FROM issue_owner_recovery r WHERE r.issue_id=issues.issue_id),
 agent_id=(SELECT r.agent_id FROM issue_owner_recovery r WHERE r.issue_id=issues.issue_id),
 claimed_at=COALESCE(claimed_at,(SELECT r.claimed_at FROM issue_owner_recovery r WHERE r.issue_id=issues.issue_id))
WHERE issue_id IN (SELECT issue_id FROM issue_owner_recovery);
INSERT INTO issue_events(issue_id,at,actor,kind,detail)
SELECT issue_id,CAST(strftime('%s','now') AS INTEGER)*1000,'system','owner_restored',
 owner_user || '/' || COALESCE(agent_id,'') FROM issue_owner_recovery;
DROP TABLE issue_owner_recovery;
"""))

CORE.append((33, """
CREATE TABLE coverage_observations(
 task_id INTEGER PRIMARY KEY REFERENCES retest_tasks(task_id),
 case_id INTEGER NOT NULL, case_revision INTEGER NOT NULL, backend TEXT NOT NULL, npu_arch TEXT NOT NULL,
 environment_key TEXT, environment TEXT NOT NULL, installed TEXT NOT NULL, evidence TEXT NOT NULL,
 observed_at INTEGER NOT NULL);
CREATE INDEX coverage_environment ON coverage_observations(case_id,case_revision,backend,npu_arch,environment_key);
INSERT INTO coverage_observations
 SELECT task_id,case_id,case_revision,required_backend,npu_arch,NULL,'{}','{}','[]',finished_at
 FROM retest_tasks WHERE detail='no_autofuse_coverage' AND finished_at IS NOT NULL AND case_revision IS NOT NULL;
UPDATE executions SET function_status=pre_invalid_status,invalid_reason=NULL,pre_invalid_status=NULL
 WHERE invalid_reason='no_autofuse_coverage' AND pre_invalid_status IS NOT NULL;
UPDATE meta SET value=CAST(value AS INTEGER)+1 WHERE key='ingest_seq';
ALTER TABLE retest_tasks ADD COLUMN force_coverage INTEGER NOT NULL DEFAULT 0;
ALTER TABLE retest_tasks ADD COLUMN coverage_environment_key TEXT;
"""))

CORE.append((34, """
ALTER TABLE clients ADD COLUMN workload_controls TEXT;
ALTER TABLE clients ADD COLUMN workload_states TEXT;
"""))

CORE.append((35, """
CREATE TABLE retest_backend_rejections(
 client_id INTEGER NOT NULL,
 backend TEXT NOT NULL,
 version TEXT NOT NULL,
 sha256 TEXT NOT NULL,
 rejected_at INTEGER NOT NULL,
 PRIMARY KEY(client_id, backend)
);
"""))

CORE.append((36, """
CREATE TABLE retest_batch_users(
 requested_by TEXT NOT NULL,
 batch TEXT NOT NULL,
 user_id TEXT NOT NULL,
 PRIMARY KEY(requested_by,batch,user_id)
);
INSERT OR IGNORE INTO retest_batch_users
 SELECT DISTINCT requested_by,batch,assigned_user FROM retest_tasks
 WHERE issue_id='' AND batch IS NOT NULL AND requested_by IS NOT NULL AND assigned_user IS NOT NULL;
INSERT OR IGNORE INTO retest_batch_users
 SELECT DISTINCT requested_by,batch,requested_by FROM retest_tasks t
 WHERE issue_id='' AND batch IS NOT NULL AND requested_by IS NOT NULL
 AND NOT EXISTS(SELECT 1 FROM retest_batch_users u WHERE u.requested_by=t.requested_by AND u.batch=t.batch);
"""))

CORE.append((37, """
CREATE TABLE issue_round_users(
 issue_id TEXT NOT NULL, round_no INTEGER NOT NULL, user_id TEXT NOT NULL,
 PRIMARY KEY(issue_id,round_no,user_id)
);
INSERT OR IGNORE INTO issue_round_users
 SELECT r.issue_id,r.round_no,i.owner_user FROM issue_rounds r JOIN issues i USING(issue_id)
 WHERE i.owner_user IS NOT NULL;
"""))

CORE.append((38, """
ALTER TABLE retest_tasks ADD COLUMN execution_environment_key TEXT;
ALTER TABLE retest_tasks ADD COLUMN retry_environment_key TEXT;
"""))

CORE.append((39, """
CREATE TABLE case_comparisons(
 case_id INTEGER NOT NULL, case_revision INTEGER NOT NULL, npu_arch TEXT NOT NULL,
 legacy_exec_id INTEGER, mlir_exec_id INTEGER, anchor_exec_id INTEGER,
 function_tag TEXT NOT NULL, accuracy_tag TEXT NOT NULL, performance_tag TEXT NOT NULL,
 updated_at INTEGER NOT NULL,
 PRIMARY KEY(case_id,npu_arch)
) WITHOUT ROWID;
CREATE INDEX comparisons_function ON case_comparisons(function_tag,case_id,npu_arch);
CREATE INDEX comparisons_accuracy ON case_comparisons(accuracy_tag,case_id,npu_arch);
CREATE INDEX comparisons_performance ON case_comparisons(performance_tag,case_id,npu_arch);
CREATE TRIGGER comparison_revision_insert AFTER INSERT ON case_comparisons BEGIN
 UPDATE read_revision SET revision=revision+1 WHERE id=1;
END;
CREATE TRIGGER comparison_revision_update AFTER UPDATE ON case_comparisons BEGIN
 UPDATE read_revision SET revision=revision+1 WHERE id=1;
END;
CREATE TRIGGER comparison_revision_delete AFTER DELETE ON case_comparisons BEGIN
 UPDATE read_revision SET revision=revision+1 WHERE id=1;
END;
"""))

CORE.append((40, """
ALTER TABLE issues ADD COLUMN comparison_scope TEXT NOT NULL DEFAULT 'general';
ALTER TABLE issues ADD COLUMN pair_no INTEGER;
UPDATE issues SET pair_no=issue_no;
DROP INDEX issues_cluster_v2;
CREATE UNIQUE INDEX issues_cluster_v2 ON issues(dimension,comparison_scope,signature) WHERE cluster_generation=2;
CREATE UNIQUE INDEX issues_pair_scope ON issues(dimension,pair_no,comparison_scope);
CREATE INDEX issues_scope_status ON issues(comparison_scope,status);
"""))

CORE.append((41, """
CREATE INDEX executions_comparison_filter ON executions(exec_id,case_id,case_revision,backend,npu_arch,function_status,fail_stage,accuracy_status,user_id);
"""))

CORE.append((42, """
CREATE TABLE execution_error_summaries(
  exec_id INTEGER PRIMARY KEY REFERENCES executions(exec_id) ON DELETE CASCADE,
  detail_content_id INTEGER,
  log_content_id INTEGER,
  fallback TEXT,
  extractor_version INTEGER NOT NULL,
  summary TEXT
);
"""))

CORE.append((44, """
CREATE INDEX IF NOT EXISTS cases_source ON cases(case_source,case_id);
"""))

CORE.append((45, """
CREATE TEMP TABLE coverage_skipped_tasks AS
 SELECT task_id,issue_id,round_no,case_id,npu_arch,required_backend FROM retest_tasks
 WHERE status='invalid' AND result='invalid'
 AND (detail='no_autofuse_coverage' OR detail LIKE 'no_autofuse_coverage: same environment, observation task %');
UPDATE retest_tasks SET status='done',result='skip',lease_id=NULL,lease_expires_at=NULL
 WHERE task_id IN (SELECT task_id FROM coverage_skipped_tasks);
UPDATE issue_cases SET result='skip' WHERE EXISTS(
 SELECT 1 FROM coverage_skipped_tasks t WHERE t.issue_id=issue_cases.issue_id
 AND t.round_no=issue_cases.round_no AND t.case_id=issue_cases.case_id
 AND t.npu_arch=issue_cases.npu_arch AND t.required_backend=issue_cases.backend
 AND issue_cases.role=CASE WHEN (SELECT kind FROM issue_rounds r
 WHERE r.issue_id=t.issue_id AND r.round_no=t.round_no)='verify' THEN 'affected' ELSE 'regression' END);
UPDATE issue_rounds SET invalid_count=(SELECT COUNT(*) FROM retest_tasks t
 WHERE t.issue_id=issue_rounds.issue_id AND t.round_no=issue_rounds.round_no
 AND t.status<>'cancelled' AND COALESCE(t.result,t.status) IN ('invalid','unknown'))
 WHERE EXISTS(SELECT 1 FROM coverage_skipped_tasks t
 WHERE t.issue_id=issue_rounds.issue_id AND t.round_no=issue_rounds.round_no);
DROP TABLE coverage_skipped_tasks;
"""))

# Repair completed rounds after migration 45 converted coverage failures to skips.
CORE.append((46, None))
CORE.append((47, """
CREATE INDEX retest_manual_summary ON retest_tasks(requested_by,batch,created_at,status,result,assigned_user)
WHERE issue_id='' AND batch IS NOT NULL;
"""))

CORE.append((48, """
CREATE INDEX executions_ops_received ON executions(received_at,client_id) WHERE backend<>'cpu';
CREATE INDEX executions_ops_client ON executions(client_id,created_at,case_id) WHERE backend<>'cpu';
CREATE INDEX executions_ops_time ON executions(created_at,client_id,user_id,case_id,run_kind,function_status) WHERE backend<>'cpu';
"""))

from autofusex.server.result_categories import category_sql, DISCOVERY_DEFAULT_PREDICATE
CORE.append((49, f"""
CREATE INDEX executions_result_filter ON executions(({category_sql().replace('e.', '')}),backend,exec_id,npu_arch,case_id,function_status,fail_stage,accuracy_status,user_id);
CREATE INDEX execution_heads_exec ON execution_heads(exec_id,case_id,backend,npu_arch);
"""))


# Narrow current-head read model, maintained in the same core transaction.
_head_category = category_sql().replace('e.', 'NEW.')
CORE.append((50, f"""
CREATE TABLE case_selection_revision(id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL);
INSERT INTO case_selection_revision VALUES(1,0);
CREATE TABLE head_filters(
 case_id INTEGER NOT NULL, backend TEXT NOT NULL, npu_arch TEXT NOT NULL,
 exec_id INTEGER NOT NULL, function_status TEXT NOT NULL, fail_stage TEXT,
 accuracy_status TEXT, user_id TEXT NOT NULL, result_category TEXT NOT NULL,
 PRIMARY KEY(case_id,backend,npu_arch)
) WITHOUT ROWID;
CREATE INDEX head_filters_result ON head_filters(result_category,backend,npu_arch,case_id);
CREATE INDEX head_filters_exec ON head_filters(exec_id);
CREATE INDEX head_filters_default ON head_filters(case_id) WHERE {DISCOVERY_DEFAULT_PREDICATE};
INSERT INTO head_filters
 SELECT h.case_id,h.backend,h.npu_arch,h.exec_id,e.function_status,e.fail_stage,
 e.accuracy_status,e.user_id,{category_sql()} FROM execution_heads h
 JOIN executions e INDEXED BY executions_filter ON e.exec_id=h.exec_id;
CREATE TRIGGER head_filters_insert AFTER INSERT ON execution_heads BEGIN
 INSERT INTO head_filters SELECT NEW.case_id,NEW.backend,NEW.npu_arch,NEW.exec_id,
 e.function_status,e.fail_stage,e.accuracy_status,e.user_id,{category_sql()}
 FROM executions e WHERE e.exec_id=NEW.exec_id;
END;
CREATE TRIGGER head_filters_delete AFTER DELETE ON execution_heads BEGIN
 DELETE FROM head_filters WHERE case_id=OLD.case_id AND backend=OLD.backend AND npu_arch=OLD.npu_arch;
END;
CREATE TRIGGER head_filters_update AFTER UPDATE ON execution_heads BEGIN
 DELETE FROM head_filters WHERE case_id=OLD.case_id AND backend=OLD.backend AND npu_arch=OLD.npu_arch;
 INSERT INTO head_filters SELECT NEW.case_id,NEW.backend,NEW.npu_arch,NEW.exec_id,
 e.function_status,e.fail_stage,e.accuracy_status,e.user_id,{category_sql()}
 FROM executions e WHERE e.exec_id=NEW.exec_id;
END;
CREATE TRIGGER head_filters_execution_delete AFTER DELETE ON executions BEGIN
 DELETE FROM head_filters WHERE exec_id=OLD.exec_id;
END;
CREATE TRIGGER head_filters_execution_update
 AFTER UPDATE OF function_status,fail_stage,accuracy_status,user_id ON executions
 WHEN OLD.function_status IS NOT NEW.function_status OR OLD.fail_stage IS NOT NEW.fail_stage
 OR OLD.accuracy_status IS NOT NEW.accuracy_status OR OLD.user_id IS NOT NEW.user_id BEGIN
 UPDATE head_filters SET function_status=NEW.function_status,fail_stage=NEW.fail_stage,
 accuracy_status=NEW.accuracy_status,user_id=NEW.user_id,result_category={_head_category}
 WHERE exec_id=NEW.exec_id;
END;
""" + ''.join(f"""
CREATE TRIGGER case_selection_revision_{table}_{event.lower()} AFTER {event} ON {table} BEGIN
 UPDATE case_selection_revision SET revision=revision+1 WHERE id=1;
END;
""" for table in ('head_filters','cases','case_features','feature_registry','feature_values')
    for event in ('INSERT','UPDATE','DELETE'))))


CORE.append((51, """
CREATE TABLE case_spec_history(
  case_id INTEGER NOT NULL REFERENCES cases(case_id),
  revision INTEGER NOT NULL,
  spec_content_id INTEGER NOT NULL,
  PRIMARY KEY(case_id,revision,spec_content_id)
) WITHOUT ROWID;
INSERT INTO case_spec_history(case_id,revision,spec_content_id)
SELECT case_id,case_revision,spec_content_id FROM cases WHERE spec_content_id IS NOT NULL;
CREATE TRIGGER preserve_case_spec_before_update BEFORE UPDATE OF spec_content_id,case_revision ON cases
WHEN OLD.spec_content_id IS NOT NULL BEGIN
 INSERT OR IGNORE INTO case_spec_history VALUES(OLD.case_id,OLD.case_revision,OLD.spec_content_id);
END;
"""))


CORE.append((52, """
CREATE INDEX executions_raw_upload_pending ON executions(exec_id)
WHERE raw_upload_content_id IS NOT NULL;
CREATE INDEX executions_success_detail_pending ON executions(exec_id)
WHERE function_status='pass' AND detail_content_id IS NOT NULL;
"""))


CORE.append((53, """
CREATE TABLE issue_case_evidence(
 issue_id TEXT NOT NULL, role TEXT NOT NULL, case_id INTEGER NOT NULL,
 backend TEXT NOT NULL, npu_arch TEXT NOT NULL, exec_id INTEGER NOT NULL,
 function_status TEXT, fail_stage TEXT, accuracy_status TEXT, user_id TEXT,
 PRIMARY KEY(issue_id,role,case_id,backend,npu_arch)
) WITHOUT ROWID;
CREATE INDEX issue_case_evidence_exec ON issue_case_evidence(exec_id);
INSERT INTO issue_case_evidence
SELECT ic.issue_id,ic.role,ic.case_id,ic.backend,ic.npu_arch,e.exec_id,
 e.function_status,e.fail_stage,e.accuracy_status,e.user_id
FROM issue_cases ic JOIN executions e ON e.exec_id=COALESCE(ic.first_exec_id,ic.last_exec_id);
CREATE TRIGGER issue_evidence_insert AFTER INSERT ON issue_cases BEGIN
 INSERT OR REPLACE INTO issue_case_evidence
 SELECT NEW.issue_id,NEW.role,NEW.case_id,NEW.backend,NEW.npu_arch,e.exec_id,
 e.function_status,e.fail_stage,e.accuracy_status,e.user_id FROM executions e
 WHERE e.exec_id=COALESCE(NEW.first_exec_id,NEW.last_exec_id);
END;
CREATE TRIGGER issue_evidence_delete AFTER DELETE ON issue_cases BEGIN
 DELETE FROM issue_case_evidence WHERE issue_id=OLD.issue_id AND role=OLD.role
 AND case_id=OLD.case_id AND backend=OLD.backend AND npu_arch=OLD.npu_arch;
END;
CREATE TRIGGER issue_evidence_update AFTER UPDATE ON issue_cases
WHEN OLD.issue_id<>NEW.issue_id OR OLD.role<>NEW.role OR OLD.case_id<>NEW.case_id
 OR OLD.backend<>NEW.backend OR OLD.npu_arch<>NEW.npu_arch
 OR COALESCE(OLD.first_exec_id,OLD.last_exec_id,-1)<>COALESCE(NEW.first_exec_id,NEW.last_exec_id,-1)
BEGIN
 DELETE FROM issue_case_evidence WHERE issue_id=OLD.issue_id AND role=OLD.role
 AND case_id=OLD.case_id AND backend=OLD.backend AND npu_arch=OLD.npu_arch;
 INSERT OR REPLACE INTO issue_case_evidence
 SELECT NEW.issue_id,NEW.role,NEW.case_id,NEW.backend,NEW.npu_arch,e.exec_id,
 e.function_status,e.fail_stage,e.accuracy_status,e.user_id FROM executions e
 WHERE e.exec_id=COALESCE(NEW.first_exec_id,NEW.last_exec_id);
END;
CREATE TRIGGER issue_evidence_classification AFTER UPDATE OF function_status,fail_stage,accuracy_status,user_id ON executions BEGIN
 UPDATE issue_case_evidence SET function_status=NEW.function_status,fail_stage=NEW.fail_stage,
 accuracy_status=NEW.accuracy_status,user_id=NEW.user_id WHERE exec_id=NEW.exec_id;
END;
CREATE TRIGGER issue_evidence_execution_delete AFTER DELETE ON executions BEGIN
 DELETE FROM issue_case_evidence WHERE exec_id=OLD.exec_id;
END;
"""))


CORE.append((54, """
ALTER TABLE issues ADD COLUMN issue_type TEXT NOT NULL DEFAULT 'F'
 CHECK(issue_type IN ('F','A','P','MF','MA','MP','HF','HA','HP'));
UPDATE issues SET issue_type=(CASE WHEN comparison_scope='mlir' THEN 'M' ELSE '' END) ||
 CASE dimension WHEN 'function' THEN 'F' WHEN 'accuracy' THEN 'A' ELSE 'P' END;
ALTER TABLE issues ADD COLUMN current_report_id INTEGER;
ALTER TABLE issues ADD COLUMN membership_status TEXT NOT NULL DEFAULT 'active'
 CHECK(membership_status IN ('active','empty','merged'));
UPDATE issues SET membership_status=CASE WHEN duplicate_of IS NOT NULL THEN 'merged'
 WHEN EXISTS(SELECT 1 FROM issue_current WHERE issue_current.issue_id=issues.issue_id) THEN 'active' ELSE 'empty' END;
CREATE INDEX issues_type_membership ON issues(issue_type,membership_status,status);
CREATE TABLE issue_manual_assignments(
 case_id INTEGER NOT NULL, backend TEXT NOT NULL, npu_arch TEXT NOT NULL,
 exec_id INTEGER NOT NULL, issue_id TEXT NOT NULL,
 PRIMARY KEY(case_id,backend,npu_arch)
) WITHOUT ROWID;
CREATE TABLE issue_operations(
 operation_id TEXT PRIMARY KEY, actor TEXT NOT NULL, kind TEXT NOT NULL,
 source_issue_id TEXT, target_issue_id TEXT, reason TEXT NOT NULL DEFAULT '', at INTEGER NOT NULL
);
CREATE INDEX issue_operations_source ON issue_operations(source_issue_id,at);
CREATE INDEX issue_operations_target ON issue_operations(target_issue_id,at);
CREATE TABLE issue_movements(
 movement_id INTEGER PRIMARY KEY, operation_id TEXT REFERENCES issue_operations(operation_id),
 case_id INTEGER NOT NULL, backend TEXT NOT NULL, npu_arch TEXT NOT NULL,
 from_issue_id TEXT, to_issue_id TEXT, exec_id INTEGER,
 actor TEXT NOT NULL, source TEXT NOT NULL, at INTEGER NOT NULL
);
CREATE INDEX issue_movements_case ON issue_movements(case_id,movement_id);
CREATE INDEX issue_movements_from ON issue_movements(from_issue_id,movement_id);
CREATE INDEX issue_movements_to ON issue_movements(to_issue_id,movement_id);
CREATE TABLE issue_report_versions(
 report_id INTEGER PRIMARY KEY, issue_id TEXT NOT NULL REFERENCES issues(issue_id),
 version INTEGER NOT NULL, content TEXT NOT NULL, source_report_ids TEXT NOT NULL DEFAULT '[]',
 operation_id TEXT REFERENCES issue_operations(operation_id), actor TEXT NOT NULL,
 at INTEGER NOT NULL, UNIQUE(issue_id,version)
);
"""))


CORE.append((55, """
CREATE INDEX executions_issue_classification ON executions(
 exec_id,function_status,fail_stage,accuracy_status,accuracy_ref,invalid_reason
);
"""))


CORE.append((56, None))
CORE.append((57, """
ALTER TABLE retest_tasks ADD COLUMN baseline_exec_id INTEGER;
ALTER TABLE retest_tasks ADD COLUMN baseline_pass INTEGER NOT NULL DEFAULT 0 CHECK(baseline_pass IN (0,1));
CREATE INDEX executions_passing_baseline ON executions(case_id,case_revision,backend,npu_arch,received_at,exec_id)
WHERE function_status='pass' AND accuracy_status='pass';
UPDATE retest_tasks SET baseline_exec_id=(SELECT e.exec_id FROM executions e INDEXED BY executions_passing_baseline
 WHERE e.case_id=retest_tasks.case_id AND e.case_revision=retest_tasks.case_revision
 AND e.backend=retest_tasks.required_backend AND e.npu_arch=retest_tasks.npu_arch
 AND e.function_status='pass' AND e.accuracy_status='pass' AND e.received_at<=retest_tasks.created_at
 AND NOT EXISTS(SELECT 1 FROM retest_task_execs x WHERE x.task_id=retest_tasks.task_id AND x.exec_id=e.exec_id)
 ORDER BY e.received_at DESC,e.exec_id DESC LIMIT 1);
UPDATE retest_tasks SET baseline_pass=1 WHERE baseline_exec_id IS NOT NULL;
CREATE TRIGGER retest_baseline_insert AFTER INSERT ON retest_tasks WHEN NEW.case_revision IS NOT NULL BEGIN
 UPDATE retest_tasks SET baseline_exec_id=(SELECT e.exec_id FROM executions e INDEXED BY executions_passing_baseline
 WHERE e.case_id=NEW.case_id AND e.case_revision=NEW.case_revision
 AND e.backend=NEW.required_backend AND e.npu_arch=NEW.npu_arch
 AND e.function_status='pass' AND e.accuracy_status='pass'
 ORDER BY e.received_at DESC,e.exec_id DESC LIMIT 1) WHERE task_id=NEW.task_id;
 UPDATE retest_tasks SET baseline_pass=(baseline_exec_id IS NOT NULL) WHERE task_id=NEW.task_id;
END;
CREATE TRIGGER retest_baseline_revision AFTER UPDATE OF case_revision ON retest_tasks
WHEN OLD.case_revision IS NULL AND NEW.case_revision IS NOT NULL BEGIN
 UPDATE retest_tasks SET baseline_exec_id=(SELECT e.exec_id FROM executions e INDEXED BY executions_passing_baseline
 WHERE e.case_id=NEW.case_id AND e.case_revision=NEW.case_revision
 AND e.backend=NEW.required_backend AND e.npu_arch=NEW.npu_arch
 AND e.function_status='pass' AND e.accuracy_status='pass'
 ORDER BY e.received_at DESC,e.exec_id DESC LIMIT 1) WHERE task_id=NEW.task_id;
 UPDATE retest_tasks SET baseline_pass=(baseline_exec_id IS NOT NULL) WHERE task_id=NEW.task_id;
END;
"""))
CORE.append((58, None))
CORE.append((59, """
CREATE INDEX retest_tasks_reuse ON retest_tasks(
 case_id,case_revision,npu_arch,required_backend,required_version,required_sha256,
 execution_environment_key,task_id DESC) WHERE status IN ('done','invalid');
"""))
CORE.append((60, """
ALTER TABLE clients ADD COLUMN execution_environment_key TEXT;
ALTER TABLE clients ADD COLUMN legacy_environment_key TEXT;
ALTER TABLE clients ADD COLUMN execution_environment TEXT;
"""))

CORE.append((61, """
CREATE TEMP TABLE chosen_owner AS
 SELECT case_id,npu_arch,backend FROM (
 SELECT c.*,row_number() OVER(PARTITION BY c.case_id,c.npu_arch ORDER BY
 m.issue_id IS NULL,c.backend<>'af-mlir',c.backend<>'af-legacy',c.backend) AS priority
 FROM issue_current c LEFT JOIN issue_manual_assignments m USING(case_id,npu_arch,backend,issue_id))
 WHERE priority=1;
INSERT INTO issue_movements(case_id,npu_arch,backend,from_issue_id,to_issue_id,exec_id,actor,source,at)
 SELECT c.case_id,c.npu_arch,c.backend,c.issue_id,w.issue_id,c.exec_id,'system','chip_migration',strftime('%s','now')*1000
 FROM issue_current c JOIN chosen_owner k USING(case_id,npu_arch)
 JOIN issue_current w ON w.case_id=k.case_id AND w.npu_arch=k.npu_arch AND w.backend=k.backend
 WHERE c.backend<>k.backend AND c.issue_id<>w.issue_id;
CREATE TABLE chip_owner(case_id INTEGER NOT NULL, backend TEXT NOT NULL, npu_arch TEXT NOT NULL,
 issue_id TEXT NOT NULL,exec_id INTEGER NOT NULL, PRIMARY KEY(case_id,npu_arch)) WITHOUT ROWID;
INSERT INTO chip_owner SELECT c.* FROM issue_current c JOIN chosen_owner USING(case_id,npu_arch,backend);
CREATE TABLE chip_manual(case_id INTEGER NOT NULL, backend TEXT NOT NULL,npu_arch TEXT NOT NULL,
 exec_id INTEGER NOT NULL,issue_id TEXT NOT NULL, PRIMARY KEY(case_id,npu_arch)) WITHOUT ROWID;
INSERT INTO chip_manual SELECT m.* FROM issue_manual_assignments m JOIN chip_owner USING(case_id,npu_arch,backend,issue_id);
DROP TABLE chosen_owner;
DROP TABLE issue_current;
DROP TABLE issue_manual_assignments;
ALTER TABLE chip_owner RENAME TO issue_current;
ALTER TABLE chip_manual RENAME TO issue_manual_assignments;
CREATE INDEX issue_current_issue ON issue_current(issue_id,case_id);
CREATE INDEX issue_current_exec ON issue_current(exec_id);
CREATE TRIGGER read_revision_issue_current_insert AFTER insert ON issue_current BEGIN
 UPDATE read_revision SET revision=revision+1 WHERE id=1; END;
CREATE TRIGGER read_revision_issue_current_update AFTER update ON issue_current BEGIN
 UPDATE read_revision SET revision=revision+1 WHERE id=1; END;
CREATE TRIGGER read_revision_issue_current_delete AFTER delete ON issue_current BEGIN
 UPDATE read_revision SET revision=revision+1 WHERE id=1; END;
UPDATE issues SET membership_status=CASE WHEN duplicate_of IS NOT NULL THEN 'merged'
 WHEN EXISTS(SELECT 1 FROM issue_current c WHERE c.issue_id=issues.issue_id) THEN 'active' ELSE 'empty' END;
CREATE TABLE round_transfers(task_id INTEGER PRIMARY KEY REFERENCES retest_tasks(task_id) ON DELETE CASCADE,
 target_issue_id TEXT NOT NULL, actor TEXT NOT NULL, original_result TEXT, original_detail TEXT);
"""))
CORE.append((62, """
ALTER TABLE retest_tasks ADD COLUMN update_latest_result INTEGER NOT NULL DEFAULT 0;
"""))


CORE.append((63, """
ALTER TABLE retest_tasks ADD COLUMN regression_exclusion TEXT;
CREATE INDEX retest_pending_assignments ON retest_tasks(case_id,npu_arch,case_revision)
 WHERE detail='pending_issue_assignment';
"""))

# Frozen membership is packed into bounded cursor pages. Only active tasks
# participate in refill and cancellation lookups.
CORE.append((64, """
CREATE TABLE retest_plans(plan_id TEXT PRIMARY KEY, owner TEXT NOT NULL, created_at INTEGER NOT NULL, cases INTEGER NOT NULL);
CREATE TABLE retest_plan_pages(plan_id TEXT NOT NULL REFERENCES retest_plans ON DELETE CASCADE, page INTEGER NOT NULL, ids BLOB NOT NULL, PRIMARY KEY(plan_id,page)) WITHOUT ROWID;
CREATE TABLE retest_producers(owner TEXT NOT NULL,batch TEXT NOT NULL,plan_id TEXT NOT NULL REFERENCES retest_plans,
 options TEXT NOT NULL,next_page INTEGER NOT NULL DEFAULT 0,processed INTEGER NOT NULL DEFAULT 0,skipped INTEGER NOT NULL DEFAULT 0,
 state TEXT NOT NULL DEFAULT 'active', PRIMARY KEY(owner,batch));
CREATE TABLE retest_exclusions(owner TEXT,batch TEXT,case_id INTEGER,PRIMARY KEY(owner,batch,case_id)) WITHOUT ROWID;
CREATE INDEX retest_producers_plan ON retest_producers(plan_id);
CREATE INDEX retest_plans_age ON retest_plans(created_at);
CREATE INDEX retest_active_producers ON retest_producers(owner,batch) WHERE state='active';
CREATE INDEX retest_batch_active ON retest_tasks(requested_by,batch,status) WHERE issue_id='' AND status IN ('pending','leased');
CREATE INDEX retest_batch_repetition ON retest_tasks(requested_by,batch,case_id,npu_arch,required_backend,task_id);
CREATE INDEX retest_batch_results ON retest_tasks(requested_by,batch,CASE WHEN result='skip' THEN 1 WHEN result IN ('fail','invalid') OR status='invalid' THEN 0 WHEN result='pass' THEN 3 ELSE 2 END,task_id);
CREATE INDEX retest_round_results ON retest_tasks(issue_id,round_no,CASE WHEN result='skip' THEN 1 WHEN result IN ('fail','invalid') OR status='invalid' THEN 0 WHEN result='pass' THEN 3 ELSE 2 END,task_id);
"""))

# Maintain batch totals on task transitions so opening a record costs one lookup.
_BATCH_METRICS = {
    'tasks': '1', 'running': "status IN ('pending','leased')", 'passed': "result='pass'",
    'failed': "result='fail'", 'unknown': "result='unknown'", 'skipped': "result='skip'",
    'invalid': "result='invalid' OR status='invalid'", 'cancelled': "status='cancelled'",
}


def _metric(expr, prefix=''):
    return 'COALESCE((' + expr.replace('status', prefix+'status').replace('result', prefix+'result') + '),0)'


CORE.append((65, """
CREATE TABLE retest_batch_totals(requested_by TEXT NOT NULL,batch TEXT NOT NULL,created_at INTEGER NOT NULL,
 first_task INTEGER NOT NULL,tasks INTEGER NOT NULL,running INTEGER NOT NULL,passed INTEGER NOT NULL,failed INTEGER NOT NULL,
 unknown INTEGER NOT NULL,skipped INTEGER NOT NULL,invalid INTEGER NOT NULL,cancelled INTEGER NOT NULL,PRIMARY KEY(requested_by,batch));
CREATE INDEX retest_batch_by_key ON retest_batch_totals(batch,requested_by);
CREATE INDEX retest_participants_by_batch ON retest_batch_users(batch,user_id);
CREATE INDEX retest_batch_recent ON retest_batch_totals(first_task DESC);
CREATE TABLE retest_assignee_counts(requested_by TEXT NOT NULL,batch TEXT NOT NULL,user_id TEXT NOT NULL,tasks INTEGER NOT NULL,
 PRIMARY KEY(requested_by,batch,user_id)) WITHOUT ROWID;
CREATE INDEX retest_assignments_by_batch ON retest_assignee_counts(batch,user_id);
INSERT INTO retest_batch_totals SELECT requested_by,batch,MIN(created_at),MIN(task_id),""" +
 ','.join('SUM('+_metric(expr)+')' for expr in _BATCH_METRICS.values()) + """
 FROM retest_tasks WHERE issue_id='' AND batch IS NOT NULL GROUP BY requested_by,batch;
INSERT INTO retest_assignee_counts SELECT requested_by,batch,COALESCE(assigned_user,''),COUNT(*) FROM retest_tasks
 WHERE issue_id='' AND batch IS NOT NULL GROUP BY requested_by,batch,assigned_user;
CREATE TRIGGER retest_batch_insert AFTER INSERT ON retest_tasks WHEN NEW.issue_id='' AND NEW.batch IS NOT NULL BEGIN
 INSERT INTO retest_batch_totals VALUES(NEW.requested_by,NEW.batch,NEW.created_at,NEW.task_id,""" +
 ','.join(_metric(expr,'NEW.') for expr in _BATCH_METRICS.values()) + ') ON CONFLICT(requested_by,batch) DO UPDATE SET ' +
 ','.join(k+'='+k+'+excluded.'+k for k in _BATCH_METRICS) + """;
 INSERT INTO retest_assignee_counts VALUES(NEW.requested_by,NEW.batch,COALESCE(NEW.assigned_user,''),1)
 ON CONFLICT DO UPDATE SET tasks=tasks+1;
END;
CREATE TRIGGER retest_batch_transition AFTER UPDATE OF result,status ON retest_tasks WHEN NEW.issue_id='' AND NEW.batch IS NOT NULL BEGIN
 UPDATE retest_batch_totals SET """ + ','.join(k+'='+k+'+'+_metric(v,'NEW.')+'-'+_metric(v,'OLD.') for k,v in _BATCH_METRICS.items() if k!='tasks') + """
 WHERE requested_by=NEW.requested_by AND batch=NEW.batch;
END;
CREATE TRIGGER retest_batch_assignment AFTER UPDATE OF assigned_user ON retest_tasks WHEN NEW.issue_id='' AND NEW.batch IS NOT NULL AND NEW.assigned_user IS NOT OLD.assigned_user BEGIN
 UPDATE retest_assignee_counts SET tasks=tasks-1 WHERE requested_by=OLD.requested_by AND batch=OLD.batch AND user_id=COALESCE(OLD.assigned_user,'');
 INSERT INTO retest_assignee_counts VALUES(NEW.requested_by,NEW.batch,COALESCE(NEW.assigned_user,''),1) ON CONFLICT DO UPDATE SET tasks=tasks+1;
END;
"""))

CORE.append((66, """
CREATE TABLE retest_records(record_id INTEGER PRIMARY KEY, owner TEXT NOT NULL, batch TEXT NOT NULL,
 issue_id TEXT NOT NULL,round_no INTEGER NOT NULL,UNIQUE(owner,batch,issue_id,round_no));
INSERT INTO retest_records(owner,batch,issue_id,round_no) SELECT owner,batch,issue_id,round_no FROM (
 SELECT requested_by AS owner,batch,'' AS issue_id,0 AS round_no,first_task FROM retest_batch_totals
 UNION ALL SELECT '','',issue_id,round_no,MIN(task_id) FROM retest_tasks WHERE issue_id<>'' GROUP BY issue_id,round_no
) ORDER BY first_task;
CREATE TRIGGER retest_record_manual AFTER INSERT ON retest_batch_totals BEGIN
 INSERT INTO retest_records(owner,batch,issue_id,round_no) VALUES(NEW.requested_by,NEW.batch,'',0);
END;
CREATE TRIGGER retest_record_round AFTER INSERT ON retest_tasks WHEN NEW.issue_id<>'' BEGIN
 INSERT OR IGNORE INTO retest_records(owner,batch,issue_id,round_no) VALUES('','',NEW.issue_id,NEW.round_no);
END;
CREATE TRIGGER retest_record_round_delete AFTER DELETE ON retest_tasks WHEN OLD.issue_id<>'' AND NOT EXISTS
 (SELECT 1 FROM retest_tasks WHERE issue_id=OLD.issue_id AND round_no=OLD.round_no) BEGIN
 DELETE FROM retest_records WHERE owner='' AND batch='' AND issue_id=OLD.issue_id AND round_no=OLD.round_no;
END;
"""))

CORE.append((67, """
CREATE TABLE retest_claim_demand(client_id INTEGER PRIMARY KEY REFERENCES clients ON DELETE CASCADE,
 claimed_at INTEGER NOT NULL,capacity INTEGER NOT NULL,backends TEXT NOT NULL,sources TEXT NOT NULL);
CREATE INDEX retest_recent_demand ON retest_claim_demand(claimed_at);
CREATE INDEX retest_ready_lane ON retest_tasks(requested_by,batch,npu_arch,required_backend,status,case_id)
 WHERE issue_id='' AND status='pending';
"""))

CORE.append((68, """
CREATE TABLE testdev_cases(
  case_id INTEGER PRIMARY KEY AUTOINCREMENT,
  path TEXT NOT NULL UNIQUE,
  suite TEXT NOT NULL,
  iter_name TEXT NOT NULL,
  feature_name TEXT NOT NULL,
  case_name TEXT NOT NULL,
  source_commit TEXT NOT NULL,
  content_sha256 TEXT NOT NULL,
  framework TEXT NOT NULL CHECK(framework IN ('TF','PyTorch','UNKNOWN')),
  evidence TEXT NOT NULL,
  classified_by TEXT NOT NULL DEFAULT 'auto',
  updated_at INTEGER NOT NULL
);
CREATE INDEX testdev_cases_framework ON testdev_cases(framework);
CREATE TABLE testdev_runs(
  run_id INTEGER PRIMARY KEY AUTOINCREMENT,
  status TEXT NOT NULL DEFAULT 'pending',
  created_by TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  finished_at INTEGER
);
CREATE TABLE testdev_tasks(
  task_id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id INTEGER NOT NULL REFERENCES testdev_runs(run_id) ON DELETE CASCADE,
  case_id INTEGER NOT NULL REFERENCES testdev_cases(case_id),
  case_path TEXT NOT NULL,
  source_commit TEXT NOT NULL,
  framework TEXT NOT NULL CHECK(framework IN ('TF','PyTorch')),
  status TEXT NOT NULL DEFAULT 'pending',
  claimed_by TEXT,
  lease_expires_at INTEGER,
  result TEXT,
  log TEXT,
  created_at INTEGER NOT NULL,
  finished_at INTEGER
);
CREATE INDEX testdev_tasks_pending ON testdev_tasks(status, task_id);
CREATE INDEX testdev_tasks_run ON testdev_tasks(run_id, task_id);
"""))

CORE.append((69, """
ALTER TABLE testdev_cases ADD COLUMN content_id INTEGER;
ALTER TABLE testdev_cases ADD COLUMN base_content_id INTEGER;
ALTER TABLE testdev_cases ADD COLUMN revision INTEGER NOT NULL DEFAULT 1;
ALTER TABLE testdev_cases ADD COLUMN source_type TEXT NOT NULL DEFAULT 'testdev';
ALTER TABLE testdev_runs ADD COLUMN label TEXT;
CREATE TABLE testdev_history(
  history_id INTEGER PRIMARY KEY AUTOINCREMENT,
  case_id INTEGER NOT NULL REFERENCES testdev_cases(case_id) ON DELETE CASCADE,
  action TEXT NOT NULL,
  actor TEXT NOT NULL,
  before TEXT,
  after TEXT,
  at INTEGER NOT NULL
);
CREATE INDEX testdev_history_case ON testdev_history(case_id, history_id);
"""))

CORE.append((70, """
ALTER TABLE testdev_runs ADD COLUMN environments TEXT;
"""))

CONTENT = [
    (1, """
CREATE TABLE contents(
  content_id INTEGER PRIMARY KEY,
  sha256 BLOB NOT NULL UNIQUE,
  codec TEXT NOT NULL,
  raw_size INTEGER NOT NULL,
  data BLOB NOT NULL,
  created_at INTEGER NOT NULL
);
"""),
]

CONTENT.append((2, """
CREATE TABLE read_revision(id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL);
INSERT INTO read_revision VALUES(1,0);
CREATE TRIGGER content.read_revision_insert AFTER INSERT ON contents BEGIN
 UPDATE read_revision SET revision=revision+1 WHERE id=1;
END;
CREATE TRIGGER content.read_revision_update AFTER UPDATE ON contents BEGIN
 UPDATE read_revision SET revision=revision+1 WHERE id=1;
END;
CREATE TRIGGER content.read_revision_delete AFTER DELETE ON contents BEGIN
 UPDATE read_revision SET revision=revision+1 WHERE id=1;
END;
"""))

STATS = [
    (1, """
CREATE TABLE stat_buckets(
  backend TEXT NOT NULL,
  npu_arch TEXT NOT NULL,
  dim TEXT NOT NULL,
  dim_value TEXT NOT NULL,
  function_status TEXT NOT NULL,
  fail_stage TEXT NOT NULL,
  accuracy_status TEXT NOT NULL,
  count INTEGER NOT NULL,
  PRIMARY KEY(backend, npu_arch, dim, dim_value, function_status, fail_stage, accuracy_status)
) WITHOUT ROWID;
CREATE TABLE perf_pair_buckets(
  backend_x TEXT NOT NULL,
  backend_y TEXT NOT NULL,
  npu_arch TEXT NOT NULL,
  dim TEXT NOT NULL,
  dim_value TEXT NOT NULL,
  verdict TEXT NOT NULL,
  ratio_bin INTEGER NOT NULL,
  count INTEGER NOT NULL,
  sum_log REAL NOT NULL,
  PRIMARY KEY(backend_x, backend_y, npu_arch, dim, dim_value, verdict, ratio_bin)
) WITHOUT ROWID;
CREATE TABLE stats_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT INTO stats_meta(key, value) VALUES('applied_seq', '0');
"""),
]


CORE.append((71, """
CREATE TABLE retest_batch_clients(
 requested_by TEXT NOT NULL,
 batch TEXT NOT NULL,
 client_id INTEGER NOT NULL,
 PRIMARY KEY(requested_by,batch,client_id)
);
"""))


CORE.append((72, """
ALTER TABLE testdev_tasks ADD COLUMN env_versions TEXT;
ALTER TABLE testdev_tasks ADD COLUMN env_afx_version TEXT;
ALTER TABLE testdev_tasks ADD COLUMN env_npu_arch TEXT;
"""))


CORE.append((73, """
ALTER TABLE testdev_runs ADD COLUMN run_kind TEXT NOT NULL DEFAULT 'batch';
ALTER TABLE testdev_runs ADD COLUMN source_run_ids TEXT;
"""))


CORE.append((74, """
UPDATE testdev_runs SET run_kind='retest'
WHERE run_kind='batch' AND (label LIKE 'baize_复测_%' OR label LIKE 'baize_全量回归_%');
"""))


CORE.append((75, """
CREATE TABLE testdev_environment_versions(
 machine_id TEXT PRIMARY KEY,
 versions TEXT NOT NULL,
 updated_at INTEGER NOT NULL
);
"""))


CORE.append((76, """
DROP TABLE IF EXISTS testdev_environment_versions;
"""))


CORE.append((77, """
ALTER TABLE users ADD COLUMN password_hash TEXT;
ALTER TABLE users ADD COLUMN password_updated_at INTEGER;
CREATE TABLE user_sessions(
 session_id INTEGER PRIMARY KEY AUTOINCREMENT,
 user_id TEXT NOT NULL,
 token_hash BLOB NOT NULL UNIQUE,
 created_at INTEGER NOT NULL,
 expires_at INTEGER NOT NULL,
 last_used_at INTEGER,
 revoked_at INTEGER
);
CREATE INDEX user_sessions_user ON user_sessions(user_id, revoked_at);
"""))


CORE.append((78, """
CREATE TABLE feedback(
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 user_id TEXT NOT NULL,
 kind TEXT NOT NULL,
 content TEXT NOT NULL,
 created_at INTEGER NOT NULL,
 status TEXT NOT NULL DEFAULT 'open',
 handled_by TEXT,
 handled_at INTEGER
);
CREATE INDEX feedback_user ON feedback(user_id, created_at DESC);
"""))


CORE.append((79, """
UPDATE testdev_cases
SET framework = CASE WHEN instr(lower(path), '_torch') > 0 OR instr(lower(path), '_inductor') > 0
                     THEN 'PyTorch' ELSE 'TF' END,
    evidence = '{"rule":"filename"}',
    classified_by = 'auto'
WHERE source_type='testdev' AND classified_by<>'manual' AND content_id IS NOT NULL;
"""))


CORE.append((80, None))


CORE.append((81, """
ALTER TABLE clients ADD COLUMN component_targets TEXT;
"""))


CORE.append((82, """
ALTER TABLE issues ADD COLUMN mainline_status TEXT;
ALTER TABLE issues ADD COLUMN mainline_run_id INTEGER;
ALTER TABLE issues ADD COLUMN mainline_at INTEGER;
ALTER TABLE issues ADD COLUMN mainline_passed_cases INTEGER NOT NULL DEFAULT 0;
ALTER TABLE issues ADD COLUMN mainline_failed_cases INTEGER NOT NULL DEFAULT 0;
ALTER TABLE issues ADD COLUMN mainline_failure_reason TEXT;
CREATE TABLE mainline_runs(
 run_id INTEGER PRIMARY KEY AUTOINCREMENT,
 machine_id TEXT NOT NULL,
 client_id INTEGER,
 label TEXT,
 status TEXT NOT NULL DEFAULT 'pending_update',
 phase TEXT,
 message TEXT,
 error TEXT,
 update_packages INTEGER NOT NULL DEFAULT 1,
 issue_ids TEXT,
 testdev_run_id INTEGER,
 started_at INTEGER NOT NULL,
 updated_at INTEGER NOT NULL,
 finished_at INTEGER,
 total_issues INTEGER NOT NULL DEFAULT 0,
 passed_issues INTEGER NOT NULL DEFAULT 0,
 failed_issues INTEGER NOT NULL DEFAULT 0,
 total_cases INTEGER NOT NULL DEFAULT 0,
 passed_cases INTEGER NOT NULL DEFAULT 0,
 failed_cases INTEGER NOT NULL DEFAULT 0,
 log_tail TEXT
);
CREATE INDEX mainline_runs_machine ON mainline_runs(machine_id, status, run_id);
CREATE TABLE mainline_tasks(
 mainline_run_id INTEGER NOT NULL,
 testdev_task_id INTEGER NOT NULL,
 testdev_case_id INTEGER NOT NULL,
 case_key TEXT,
 result TEXT,
 failure_type TEXT,
 failure_reason TEXT,
 finished_at INTEGER,
 PRIMARY KEY(mainline_run_id, testdev_task_id)
);
CREATE INDEX mainline_tasks_task ON mainline_tasks(testdev_task_id);
CREATE TABLE mainline_issue_cases(
 mainline_run_id INTEGER NOT NULL,
 issue_id TEXT NOT NULL,
 testdev_case_id INTEGER NOT NULL,
 PRIMARY KEY(mainline_run_id, issue_id, testdev_case_id)
);
CREATE INDEX mainline_issue_cases_issue ON mainline_issue_cases(issue_id, mainline_run_id);
"""))

CORE.append((83, """
ALTER TABLE feedback ADD COLUMN handle_note TEXT;
"""))

CORE.append((84, """
ALTER TABLE registration_requests ADD COLUMN initial_password TEXT;
"""))

CORE.append((85, """
ALTER TABLE clients ADD COLUMN agent_capability TEXT;
ALTER TABLE clients ADD COLUMN agent_capability_at INTEGER;
CREATE TABLE agent_analysis_tasks(
  task_id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id INTEGER NOT NULL REFERENCES testdev_runs(run_id) ON DELETE CASCADE,
  testdev_task_id INTEGER NOT NULL UNIQUE REFERENCES testdev_tasks(task_id) ON DELETE CASCADE,
  case_id INTEGER NOT NULL REFERENCES testdev_cases(case_id),
  exec_uuid TEXT NOT NULL,
  dimension TEXT NOT NULL CHECK(dimension IN ('function','accuracy','performance')),
  status TEXT NOT NULL CHECK(status IN ('pending','claimed','succeeded','failed','timeout','insufficient_evidence')),
  claimed_by TEXT,
  lease_id TEXT,
  lease_expires_at INTEGER,
  attempt INTEGER NOT NULL DEFAULT 0,
  skill_name TEXT NOT NULL,
  skill_version TEXT NOT NULL,
  skill_sha256 TEXT NOT NULL,
  finding_id TEXT,
  error TEXT,
  created_at INTEGER NOT NULL,
  started_at INTEGER,
  finished_at INTEGER,
  updated_at INTEGER NOT NULL
);
CREATE INDEX agent_analysis_pending ON agent_analysis_tasks(status,task_id);
CREATE INDEX agent_analysis_run ON agent_analysis_tasks(run_id,task_id);
CREATE TABLE agent_findings(
  finding_id TEXT PRIMARY KEY,
  task_id INTEGER NOT NULL UNIQUE REFERENCES agent_analysis_tasks(task_id) ON DELETE CASCADE,
  run_id INTEGER NOT NULL REFERENCES testdev_runs(run_id) ON DELETE CASCADE,
  case_id INTEGER NOT NULL,
  exec_uuid TEXT NOT NULL,
  provider TEXT,
  model TEXT,
  skill_name TEXT NOT NULL,
  skill_version TEXT NOT NULL,
  skill_sha256 TEXT NOT NULL,
  finding_json TEXT NOT NULL,
  created_at INTEGER NOT NULL
);
CREATE INDEX agent_findings_run ON agent_findings(run_id,task_id);
CREATE TABLE agent_cluster_tasks(
  task_id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id INTEGER NOT NULL REFERENCES testdev_runs(run_id) ON DELETE CASCADE,
  analysis_revision INTEGER NOT NULL DEFAULT 1,
  status TEXT NOT NULL CHECK(status IN ('pending','claimed','succeeded','failed')),
  claimed_by TEXT,
  lease_id TEXT,
  lease_expires_at INTEGER,
  attempt INTEGER NOT NULL DEFAULT 0,
  skill_name TEXT NOT NULL,
  skill_version TEXT NOT NULL,
  skill_sha256 TEXT NOT NULL,
  base_cluster_revision INTEGER,
  operations_json TEXT,
  error TEXT,
  created_at INTEGER NOT NULL,
  started_at INTEGER,
  finished_at INTEGER,
  updated_at INTEGER NOT NULL,
  UNIQUE(run_id,analysis_revision)
);
CREATE INDEX agent_cluster_pending ON agent_cluster_tasks(status,task_id);
CREATE TABLE agent_cluster_state(id INTEGER PRIMARY KEY CHECK(id=1),revision INTEGER NOT NULL);
INSERT INTO agent_cluster_state VALUES(1,0);
CREATE TABLE agent_clusters(
  cluster_id TEXT PRIMARY KEY,
  dimension TEXT NOT NULL CHECK(dimension IN ('function','accuracy','performance')),
  title TEXT NOT NULL,
  summary TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('active','needs_review','merged','split')),
  confidence REAL NOT NULL DEFAULT 0,
  issue_id TEXT,
  merged_into TEXT,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE INDEX agent_clusters_status ON agent_clusters(status,updated_at);
CREATE TABLE agent_cluster_cases(
  cluster_id TEXT NOT NULL REFERENCES agent_clusters(cluster_id) ON DELETE CASCADE,
  analysis_task_id INTEGER NOT NULL REFERENCES agent_analysis_tasks(task_id) ON DELETE CASCADE,
  case_key TEXT NOT NULL,
  reason TEXT,
  confidence REAL,
  created_at INTEGER NOT NULL,
  PRIMARY KEY(cluster_id,analysis_task_id)
);
CREATE UNIQUE INDEX agent_cluster_case_owner ON agent_cluster_cases(analysis_task_id);
CREATE INDEX agent_cluster_cases_key ON agent_cluster_cases(case_key,cluster_id);
CREATE TABLE agent_analysis_requests(
  machine_id TEXT NOT NULL,
  request_key TEXT NOT NULL,
  body_hash BLOB NOT NULL,
  response TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  PRIMARY KEY(machine_id,request_key)
);
CREATE TABLE agent_task_events(
  event_id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_kind TEXT NOT NULL CHECK(task_kind IN ('analysis','cluster')),
  task_id INTEGER NOT NULL,
  at INTEGER NOT NULL,
  phase TEXT NOT NULL,
  message TEXT
);
CREATE INDEX agent_task_events_task ON agent_task_events(task_kind,task_id,event_id);
"""))


CORE.append((86, None))

CORE.append((87, """
ALTER TABLE issues ADD COLUMN previous_owner TEXT;
"""))

CORE.append((88, """
ALTER TABLE agent_cluster_tasks ADD COLUMN finding_ids_json TEXT;
"""))

CORE.append((89, """
ALTER TABLE agent_analysis_tasks ADD COLUMN cancelled_at INTEGER;
"""))

CORE.append((90, """
ALTER TABLE testdev_tasks ADD COLUMN started_at INTEGER;
CREATE INDEX testdev_tasks_run_status ON testdev_tasks(run_id,status,task_id);
CREATE INDEX testdev_tasks_run_finished ON testdev_tasks(run_id,finished_at);
CREATE INDEX testdev_tasks_run_started ON testdev_tasks(run_id,started_at);
CREATE INDEX agent_cluster_tasks_run_status ON agent_cluster_tasks(run_id,status);
CREATE INDEX agent_analysis_tasks_run_cancelled ON agent_analysis_tasks(run_id,cancelled_at);
"""))

CORE.append((91, """
CREATE INDEX testdev_runs_created_by ON testdev_runs(created_by,created_at);
CREATE INDEX testdev_tasks_claim_lease ON testdev_tasks(status,lease_expires_at);
CREATE INDEX testdev_tasks_claim_machine ON testdev_tasks(status,claimed_by,lease_expires_at);
"""))

CORE.append((92, """
ALTER TABLE testdev_tasks ADD COLUMN exclusive_run INTEGER NOT NULL DEFAULT 0;
ALTER TABLE testdev_tasks ADD COLUMN exclusive_machine TEXT;
ALTER TABLE testdev_tasks ADD COLUMN oom_retry_count INTEGER NOT NULL DEFAULT 0;
CREATE INDEX testdev_tasks_exclusive_pending ON testdev_tasks(status, exclusive_run, task_id);
"""))

CORE.append((93, """
CREATE TABLE testdev_plog_requests(
  request_id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER NOT NULL,
  run_id INTEGER,
  requested_by TEXT,
  status TEXT NOT NULL DEFAULT 'pending',
  claimed_by TEXT,
  lease_expires_at INTEGER,
  error TEXT,
  size INTEGER,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE INDEX testdev_plog_requests_pending ON testdev_plog_requests(status, request_id);
"""))

CORE.append((94, """
ALTER TABLE agent_clusters ADD COLUMN root_cause_family TEXT;
CREATE INDEX agent_clusters_family ON agent_clusters(status, dimension, root_cause_family);
"""))

CORE.append((95, """
CREATE INDEX IF NOT EXISTS testdev_tasks_time_desc ON testdev_tasks(
  (COALESCE(started_at, finished_at) IS NULL),
  COALESCE(started_at, finished_at) DESC,
  task_id DESC
);
CREATE INDEX IF NOT EXISTS testdev_tasks_time_asc ON testdev_tasks(
  (COALESCE(started_at, finished_at) IS NULL),
  COALESCE(started_at, finished_at) ASC,
  task_id ASC
);
"""))

CORE.append((96, """
CREATE TABLE testdev_run_stats(
  run_id INTEGER PRIMARY KEY REFERENCES testdev_runs(run_id) ON DELETE CASCADE,
  task_total INTEGER NOT NULL DEFAULT 0,
  passed INTEGER NOT NULL DEFAULT 0,
  failed INTEGER NOT NULL DEFAULT 0,
  function_failed INTEGER NOT NULL DEFAULT 0,
  performance_failed INTEGER NOT NULL DEFAULT 0,
  accuracy_failed INTEGER NOT NULL DEFAULT 0,
  case_issue_failed INTEGER NOT NULL DEFAULT 0,
  oom_failed INTEGER NOT NULL DEFAULT 0,
  pending INTEGER NOT NULL DEFAULT 0
);
INSERT INTO testdev_run_stats
SELECT run_id, COUNT(*),
  COALESCE(SUM(CASE WHEN status='done' AND result='pass' THEN 1 ELSE 0 END),0),
  COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' THEN 1 ELSE 0 END),0),
  COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='function' THEN 1 ELSE 0 END),0),
  COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='performance' THEN 1 ELSE 0 END),0),
  COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='accuracy' THEN 1 ELSE 0 END),0),
  COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='case_issue' THEN 1 ELSE 0 END),0),
  COALESCE(SUM(CASE WHEN status='done' AND result<>'pass' AND failure_type='oom' THEN 1 ELSE 0 END),0),
  COALESCE(SUM(CASE WHEN status<>'done' THEN 1 ELSE 0 END),0)
FROM testdev_tasks GROUP BY run_id;
CREATE TRIGGER testdev_task_stats_insert AFTER INSERT ON testdev_tasks BEGIN
  INSERT INTO testdev_run_stats(run_id,task_total,passed,failed,function_failed,performance_failed,accuracy_failed,case_issue_failed,oom_failed,pending)
  VALUES(NEW.run_id,1,
    CASE WHEN NEW.status='done' AND NEW.result='pass' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status='done' AND NEW.result<>'pass' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status='done' AND NEW.result<>'pass' AND NEW.failure_type='function' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status='done' AND NEW.result<>'pass' AND NEW.failure_type='performance' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status='done' AND NEW.result<>'pass' AND NEW.failure_type='accuracy' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status='done' AND NEW.result<>'pass' AND NEW.failure_type='case_issue' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status='done' AND NEW.result<>'pass' AND NEW.failure_type='oom' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status<>'done' THEN 1 ELSE 0 END)
  ON CONFLICT(run_id) DO UPDATE SET
    task_total=task_total+excluded.task_total,
    passed=passed+excluded.passed,
    failed=failed+excluded.failed,
    function_failed=function_failed+excluded.function_failed,
    performance_failed=performance_failed+excluded.performance_failed,
    accuracy_failed=accuracy_failed+excluded.accuracy_failed,
    case_issue_failed=case_issue_failed+excluded.case_issue_failed,
    oom_failed=oom_failed+excluded.oom_failed,
    pending=pending+excluded.pending;
END;
CREATE TRIGGER testdev_task_stats_delete AFTER DELETE ON testdev_tasks BEGIN
  UPDATE testdev_run_stats SET
    task_total=task_total-1,
    passed=passed-(CASE WHEN OLD.status='done' AND OLD.result='pass' THEN 1 ELSE 0 END),
    failed=failed-(CASE WHEN OLD.status='done' AND OLD.result<>'pass' THEN 1 ELSE 0 END),
    function_failed=function_failed-(CASE WHEN OLD.status='done' AND OLD.result<>'pass' AND OLD.failure_type='function' THEN 1 ELSE 0 END),
    performance_failed=performance_failed-(CASE WHEN OLD.status='done' AND OLD.result<>'pass' AND OLD.failure_type='performance' THEN 1 ELSE 0 END),
    accuracy_failed=accuracy_failed-(CASE WHEN OLD.status='done' AND OLD.result<>'pass' AND OLD.failure_type='accuracy' THEN 1 ELSE 0 END),
    case_issue_failed=case_issue_failed-(CASE WHEN OLD.status='done' AND OLD.result<>'pass' AND OLD.failure_type='case_issue' THEN 1 ELSE 0 END),
    oom_failed=oom_failed-(CASE WHEN OLD.status='done' AND OLD.result<>'pass' AND OLD.failure_type='oom' THEN 1 ELSE 0 END),
    pending=pending-(CASE WHEN OLD.status<>'done' THEN 1 ELSE 0 END)
  WHERE run_id=OLD.run_id;
END;
CREATE TRIGGER testdev_task_stats_update AFTER UPDATE OF run_id,status,result,failure_type ON testdev_tasks BEGIN
  UPDATE testdev_run_stats SET
    task_total=task_total-1,
    passed=passed-(CASE WHEN OLD.status='done' AND OLD.result='pass' THEN 1 ELSE 0 END),
    failed=failed-(CASE WHEN OLD.status='done' AND OLD.result<>'pass' THEN 1 ELSE 0 END),
    function_failed=function_failed-(CASE WHEN OLD.status='done' AND OLD.result<>'pass' AND OLD.failure_type='function' THEN 1 ELSE 0 END),
    performance_failed=performance_failed-(CASE WHEN OLD.status='done' AND OLD.result<>'pass' AND OLD.failure_type='performance' THEN 1 ELSE 0 END),
    accuracy_failed=accuracy_failed-(CASE WHEN OLD.status='done' AND OLD.result<>'pass' AND OLD.failure_type='accuracy' THEN 1 ELSE 0 END),
    case_issue_failed=case_issue_failed-(CASE WHEN OLD.status='done' AND OLD.result<>'pass' AND OLD.failure_type='case_issue' THEN 1 ELSE 0 END),
    oom_failed=oom_failed-(CASE WHEN OLD.status='done' AND OLD.result<>'pass' AND OLD.failure_type='oom' THEN 1 ELSE 0 END),
    pending=pending-(CASE WHEN OLD.status<>'done' THEN 1 ELSE 0 END)
  WHERE run_id=OLD.run_id;
  INSERT INTO testdev_run_stats(run_id,task_total,passed,failed,function_failed,performance_failed,accuracy_failed,case_issue_failed,oom_failed,pending)
  VALUES(NEW.run_id,1,
    CASE WHEN NEW.status='done' AND NEW.result='pass' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status='done' AND NEW.result<>'pass' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status='done' AND NEW.result<>'pass' AND NEW.failure_type='function' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status='done' AND NEW.result<>'pass' AND NEW.failure_type='performance' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status='done' AND NEW.result<>'pass' AND NEW.failure_type='accuracy' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status='done' AND NEW.result<>'pass' AND NEW.failure_type='case_issue' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status='done' AND NEW.result<>'pass' AND NEW.failure_type='oom' THEN 1 ELSE 0 END,
    CASE WHEN NEW.status<>'done' THEN 1 ELSE 0 END)
  ON CONFLICT(run_id) DO UPDATE SET
    task_total=task_total+excluded.task_total,
    passed=passed+excluded.passed,
    failed=failed+excluded.failed,
    function_failed=function_failed+excluded.function_failed,
    performance_failed=performance_failed+excluded.performance_failed,
    accuracy_failed=accuracy_failed+excluded.accuracy_failed,
    case_issue_failed=case_issue_failed+excluded.case_issue_failed,
    oom_failed=oom_failed+excluded.oom_failed,
    pending=pending+excluded.pending;
END;
CREATE INDEX IF NOT EXISTS testdev_tasks_run_env_stats ON testdev_tasks(run_id,claimed_by,status,result,failure_type,case_id);
"""))

CORE.append((97, """
CREATE INDEX IF NOT EXISTS testdev_tasks_run_env_snapshot ON testdev_tasks(run_id,claimed_by,task_id DESC)
  WHERE (env_versions IS NOT NULL OR env_afx_version IS NOT NULL OR env_npu_arch IS NOT NULL);
CREATE INDEX IF NOT EXISTS testdev_tasks_run_result ON testdev_tasks(run_id,status,result);
"""))

CORE.append((98, """
ALTER TABLE issues ADD COLUMN pr_url TEXT;
"""))

CORE.append((99, """
ALTER TABLE clients ADD COLUMN gitcode_configured INTEGER NOT NULL DEFAULT 0;
"""))

CORE.append((100, """
ALTER TABLE issues ADD COLUMN pr_verification TEXT;
"""))

CORE.append((101, """
CREATE TABLE issue_repair_progress(
  issue_id TEXT NOT NULL,
  case_id INTEGER NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('pending','running','passed','failed','performance_failed','unresolvable','skipped')),
  reason TEXT,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY(issue_id, case_id)
);
CREATE INDEX issue_repair_progress_status ON issue_repair_progress(issue_id, status);
"""))


def _migrate_86(conn: sqlite3.Connection) -> None:
    """Allow case_issue in issues and agent_clusters without dropping child rows."""
    def objects(table):
        return [row[2] for row in conn.execute(
            "SELECT type,name,sql FROM sqlite_master WHERE tbl_name=? AND type IN ('index','trigger') AND sql IS NOT NULL",
            (table,)).fetchall()]

    issue_columns = (
        "issue_no,issue_id,dimension,backend,signature,category,title,log_summary,status,priority,case_count,"
        "owner_user,agent_id,lease_id,lease_expires_at,fix_version,fix_sha256,fix_ref,knowledge_id,caused_by,"
        "duplicate_of,close_reason,round_no,first_seen_at,last_seen_at,claimed_at,resolved_at,updated_at,attrs,"
        "treatment,primary_category,cluster_generation,similar_to,canonical_signature,frozen_at,comparison_scope,"
        "pair_no,issue_type,current_report_id,membership_status,mainline_status,mainline_run_id,mainline_at,"
        "mainline_passed_cases,mainline_failed_cases,mainline_failure_reason")
    issue_objects = objects("issues")
    conn.execute("""CREATE TABLE issues_new(
  issue_no INTEGER PRIMARY KEY,
  issue_id TEXT NOT NULL UNIQUE,
  dimension TEXT NOT NULL CHECK(dimension IN ('function','accuracy','performance','case_issue')),
  backend TEXT NOT NULL,
  signature BLOB NOT NULL,
  category TEXT NOT NULL,
  title TEXT NOT NULL,
  log_summary TEXT,
  status TEXT NOT NULL CHECK(status IN ('open','claimed','verifying','regressing','summarizing','resolved','closed')),
  priority INTEGER NOT NULL DEFAULT 0,
  case_count INTEGER NOT NULL DEFAULT 0,
  owner_user TEXT,
  agent_id TEXT,
  lease_id TEXT,
  lease_expires_at INTEGER,
  fix_version TEXT,
  fix_sha256 TEXT,
  fix_ref TEXT,
  knowledge_id TEXT,
  caused_by TEXT,
  duplicate_of TEXT,
  close_reason TEXT,
  round_no INTEGER NOT NULL DEFAULT 0,
  first_seen_at INTEGER NOT NULL,
  last_seen_at INTEGER NOT NULL,
  claimed_at INTEGER,
  resolved_at INTEGER,
  updated_at INTEGER NOT NULL,
  attrs TEXT,
  treatment TEXT NOT NULL DEFAULT 'normal' CHECK(treatment IN ('ignore','low','normal','high')),
  primary_category TEXT NOT NULL DEFAULT 'Unknown',
  cluster_generation INTEGER NOT NULL DEFAULT 1,
  similar_to TEXT,
  canonical_signature BLOB,
  frozen_at INTEGER,
  comparison_scope TEXT NOT NULL DEFAULT 'general',
  pair_no INTEGER,
  issue_type TEXT NOT NULL DEFAULT 'F'
   CHECK(issue_type IN ('F','A','P','C','MF','MA','MP','HF','HA','HP')),
  current_report_id INTEGER,
  membership_status TEXT NOT NULL DEFAULT 'active'
   CHECK(membership_status IN ('active','empty','merged')),
  mainline_status TEXT,
  mainline_run_id INTEGER,
  mainline_at INTEGER,
  mainline_passed_cases INTEGER NOT NULL DEFAULT 0,
  mainline_failed_cases INTEGER NOT NULL DEFAULT 0,
  mainline_failure_reason TEXT,
  UNIQUE(dimension, backend, signature)
)""")
    conn.execute(f"INSERT INTO issues_new({issue_columns}) SELECT {issue_columns} FROM issues")
    conn.execute("DROP TABLE issues")
    conn.execute("ALTER TABLE issues_new RENAME TO issues")
    for sql in issue_objects:
        conn.execute(sql)

    cluster_columns = "cluster_id,dimension,title,summary,status,confidence,issue_id,merged_into,created_at,updated_at"
    cluster_objects = objects("agent_clusters")
    conn.execute("""CREATE TABLE agent_clusters_new(
  cluster_id TEXT PRIMARY KEY,
  dimension TEXT NOT NULL CHECK(dimension IN ('function','accuracy','performance','case_issue')),
  title TEXT NOT NULL,
  summary TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('active','needs_review','merged','split')),
  confidence REAL NOT NULL DEFAULT 0,
  issue_id TEXT,
  merged_into TEXT,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
)""")
    conn.execute(f"INSERT INTO agent_clusters_new({cluster_columns}) SELECT {cluster_columns} FROM agent_clusters")
    conn.execute("DROP TABLE agent_clusters")
    conn.execute("ALTER TABLE agent_clusters_new RENAME TO agent_clusters")
    for sql in cluster_objects:
        conn.execute(sql)


def apply(conn: sqlite3.Connection, schema: str, migrations) -> None:
    """Apply pending migrations for one attached schema ('main', 'content', 'stats')."""
    conn.execute(f"CREATE TABLE IF NOT EXISTS {schema}.schema_migrations("
                 "version INTEGER PRIMARY KEY, applied_at INTEGER NOT NULL)")
    done = {row[0] for row in conn.execute(f"SELECT version FROM {schema}.schema_migrations")}
    for version, sql in migrations:
        if version in done:
            continue
        disable_fk = sql is None and schema == "main" and version == 86
        if disable_fk:
            conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("BEGIN IMMEDIATE")
        try:
            if sql is None and schema == "main" and version == 11:
                columns = {row[1] for row in conn.execute("PRAGMA table_info(executions)")}
                for name, kind in (("classifier_version", "INTEGER"), ("failure_owner", "TEXT")):
                    if name not in columns:
                        conn.execute(f"ALTER TABLE executions ADD COLUMN {name} {kind}")
            elif sql is None and schema == "main" and version == 46:
                from autofusex.server.retests import repair_coverage_rounds
                conn.execute("CREATE INDEX IF NOT EXISTS executions_case_latest ON executions("
                             "case_id,case_revision,backend,npu_arch,created_at DESC,exec_id DESC)")
                previous_factory = conn.row_factory
                try:
                    conn.row_factory = sqlite3.Row
                    repair_coverage_rounds(conn)
                finally:
                    conn.row_factory = previous_factory
            elif sql is None and schema == "main" and version == 58:
                from autofusex.server.retests import repair_baseline_regressions
                previous_factory = conn.row_factory
                try:
                    conn.row_factory = sqlite3.Row
                    repair_baseline_regressions(conn)
                finally:
                    conn.row_factory = previous_factory
            elif sql is None and schema == "main" and version == 56:
                from autofusex.server.coverage_results import backfill
                previous_factory = conn.row_factory
                try:
                    conn.row_factory = sqlite3.Row
                    backfill(conn)
                finally:
                    conn.row_factory = previous_factory
            elif sql is None and schema == "main" and version == 86:
                _migrate_86(conn)
            elif sql is None and schema == "main" and version == 80:
                columns = {row[1] for row in conn.execute("PRAGMA table_info(testdev_tasks)")}
                if "failure_type" not in columns:
                    conn.execute("ALTER TABLE testdev_tasks ADD COLUMN failure_type TEXT")
                if "failure_reason" not in columns:
                    conn.execute("ALTER TABLE testdev_tasks ADD COLUMN failure_reason TEXT")
                from autofusex.server.testdev import classify_task_failure
                for task_id, result, log in conn.execute(
                        "SELECT task_id, result, log FROM testdev_tasks WHERE status='done' AND result IS NOT NULL AND result<>'pass'"):
                    failure_type, failure_reason = classify_task_failure(result, log)
                    conn.execute("UPDATE testdev_tasks SET failure_type=?, failure_reason=? WHERE task_id=?",
                                 (failure_type, failure_reason, task_id))
            else:
                for statement in _statements(sql):
                    conn.execute(_qualify(statement, schema))
            conn.execute(f"INSERT INTO {schema}.schema_migrations VALUES(?, ?)",
                         (version, int(time.time())))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            if disable_fk:
                conn.execute("PRAGMA foreign_keys=ON")


def _statements(sql: str):
    pending = ""
    for chunk in sql.split(";"):
        pending += chunk + ";"
        if sqlite3.complete_statement(pending):
            if pending.strip().strip(";"):
                yield pending.strip()
            pending = ""


def _qualify(statement: str, schema: str) -> str:
    """Prefix CREATE TABLE/INDEX and INSERT targets with the attached schema name."""
    if schema == "main":
        return statement
    for keyword in ("CREATE TABLE ", "CREATE INDEX ", "CREATE UNIQUE INDEX ", "INSERT INTO "):
        if statement.startswith(keyword):
            rest = statement[len(keyword):]
            return f"{keyword}{schema}.{rest}"
    return statement
