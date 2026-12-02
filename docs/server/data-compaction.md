# Content compaction operations

The migration is resumable by execution ID. It never deletes content as part
of updating an execution. Keep a verified off-host backup before applying.

Run a bounded preview with:

    afx server --data DATA compact-data --detach-uploads --after 0 --limit 200

Add --apply to detach eligible raw uploads. Save next_after from each successful
response and pass it to the next invocation. A scanned value of zero ends the
scan. Changed and eligible count executions, not unique content blobs.

An upload is eligible only when its declared state can be preserved and its
summary, log, detail and case spec survive in their existing stores. A replaced
historical spec, conflicting reported state, or mismatching evidence keeps the
original upload. The migration does not change classifications, issue membership,
case identities, task state, or execution hashes.

Without --detach-uploads the command compacts success details. This alone does
not reclaim disk: raw-upload references may retain the original detail. The
raw_bytes/compact_bytes counters describe JSON, not compressed SQLite pages.

## Physical collection

Stop all service database writers and backup jobs before collection. Client
execution need not be cancelled, but uploads must retry during the maintenance
window. Record task counts/status and service settings before maintenance.

content_gc.audit traverses every core column named content_id or ending in
_content_id, including summary cache references, and follows upload-refs-v1
manifests. Missing children or unknown codecs fail the audit. Never delete using
only executions references. Only IDs returned by a fresh offline audit are
eligible for deletion. Preserve explicit content IDs while compacting files.

After deletion, SQLite free pages remain allocated. Check disk headroom for the
replacement database, temporary space, WAL and incoming data before VACUUM.
Close all service connections before replacing a file. Validate SQLite integrity
and repeat the reachability audit before restarting; verify task state and HTTP
responses after restart. Do not delete WAL files from an open database.

Backups previously relied on append-only content. Backup and collection must
remain mutually exclusive for their full duration. Compare off-host archive
length and SHA-256 before deleting the local archive; verify archive member
hashes separately. Retain the off-host recovery point across the migration.

## Performance checks

Use bounded pages, a single SQLite writer and short transactions. On a 4-core,
4-GB host leave memory for the API, read workers and filesystem cache. Measure
list/detail/issue responses during migration and after maintenance, including
cold and warm requests. A handful of fast HTTP responses is not a regression
benchmark. Persist matching execution_error_summaries when changing detail IDs.

## Production validation, 2026-12-02

Deployment: branch codex/data-optimization, runtime commit 341f486. The deployment
retains the previously installed environment-history and retest execution-link
API changes. It uses three read processes on the 4-core / 4-GB server.
Function-pass / accuracy-fail details are retained in full. Local platform
validation passed 703 tests after combining these changes.

The maintenance report recorded 427,593 unreachable blobs collected. content.db
shrunk from 4,025,323,520 to 3,012,550,656 bytes after VACUUM. Both database
integrity checks passed, and a fresh reference audit found zero unreachable
blobs. The 615,105 executions, 147,389 cases and retest-task table hash were
unchanged across maintenance. Disk usage afterward was 18 GB of 40 GB, with
23 GB available (rounded filesystem figures).

The verified pre-migration archive is retained on Oracle4 at
/opt/afx/data-optimization-recovery/afx-platform-20261202T093045+0800.tar.
This hard link isolates the recovery point from routine backup retention without
copying its payload. Archive SHA-256:
e1249fc0397e9579024699a04506374b61b50c24b685ea2ad71a0b98f3e4dd58.

After deployment, retest API responses matched byte-for-byte. Environment
history/detail parity and retest round execution links passed live checks.
Read-only old/new-runtime comparisons against the same live database produced
identical response hashes for cases, issues, history, spec and execution detail.
Across 25 reads per operation, warm median times in milliseconds were:

| Operation | Previous runtime | New runtime |
| --- | ---: | ---: |
| Cases | 10.64 | 10.12 |
| Issues | 56.93 | 61.61 |
| History | 5.43 | 4.06 |
| Spec | 0.255 | 0.245 |
| Detail | 11.49 | 11.56 |

These are bounded live checks during backup, not isolated load-test results.
Cache state and background I/O were not controlled. They establish response
parity and a useful latency sample, not a universal no-regression guarantee.
The daily backup retry and broader cold/warm performance checks remain pending.

## Retention decisions

- Preserve seed and reproduction parameters. The original proposal incorrectly
  grouped seed with local row IDs; no blanket ID-removal rule is implemented.
- Preserve environment, evaluation configuration, execution configuration,
  comparison state, per-shape correctness and performance measurements.
- Preserve case specs and revision specs used by graph visualization. ASCIR
  source text is a separate artifact; successful records can omit that text.
- Preserve full function-failure and accuracy-failure diagnostics. In successful
  records, nested accuracy evidence is promoted only when top-level evidence is
  absent. Failure records may still contain both copies; deduplication must not
  discard conflicting evidence merely because field names match.
- Native worker error attribution is not a timestamp-only match. The client
  selects plog files by worker PID and filters timestamps to the attempt window
  with a one-second margin. The server requires one failed device stage and
  matches its worker PID again. PID reuse or adjacent attempts within that margin
  can remain ambiguous; the retained evidence supports investigation and is not
  a proof of unique execution ownership.
- Unknown upload extension fields have no proven replacement. Historical
  detachment now rejects them just like the new-upload path.

## Follow-up migration validation

A complete dry-run of the remaining success details examined 473,005 executions
and found 361,783 candidates. Their serialized JSON totaled 4,438,704,006 bytes
before and 1,665,176,602 after compaction; this is not a physical disk estimate.
The historical detail migration is running in resumable 200-row pages with
25-row writer transactions. It skips changes to displayed summaries or current
classifier results, and excludes accuracy failures. Full platform validation
with the classification guard passed 706 tests.

The post-raw-cleanup archive afx-platform-20261202T114912+0800.tar arrived on
Oracle4 with matching SHA-256:
efcd10fd9bcbb0e7afa3084720b3eafe146933dab1a07c58efef03d02a985f9f.
Restoring into an empty directory passed member hashes, both database integrity
checks and complete content reachability (898,973 live blobs, none missing or
unreferenced). An explicit rebuild-stats succeeded; the rebuilt database passed
integrity_check and its applied sequence matched core. Head count was 465,445.

The backup process returned 127 after successful transfer because its first
remote retention find command lacked a line continuation. The shell command was
fixed, tested against a temporary directory and deployed. A subsequent complete
backup run is still needed to verify the repaired production workflow.

Frequent content revision changes invalidate list response caches during the
migration. Live requests remained successful, but issue page samples rose to
roughly 150 ms. Final performance acceptance must be measured after migration
and physical collection finish; these in-progress samples are not acceptance.

The success-detail compactor now removes nested comparison evidence only when
it equals the top-level copy; distinct evidence is retained. An independent
scan of the restored pre-detail-migration database found zero conflicting
non-failure records. Full platform regression after this change passed 707
tests. Backup configuration now also includes the service deployment drop-in,
so future recovery archives preserve the effective runtime path.

## Historical detail migration completed

The migration finished successfully: 473,005 records scanned, 361,783 changed.
JSON bytes were 4,438,704,006 before and 1,665,176,602 afterward. Failure detail
and log reference hashes matched before/after. A separate full-data comparison
against the restored backup matched all rows and hashes for retest_tasks,
cases, case_spec_history, environments, execution_shapes, issue_cases, execution
columns other than detail_content_id, complete failure detail bytes, and all
details normalized under the retention policy. Execution count was 615,251.
Physical garbage collection and VACUUM were then started under the backup lock;
its final report and post-maintenance performance acceptance remain pending.

## Final physical collection

Final collection removed 361,667 unreachable blobs (1,146,622,455 stored bytes).
VACUUM completed; both database integrity checks passed and the fresh audit
reported zero unreachable blobs. Execution/case counts and task hashes matched
across maintenance. content.db is now 2,519,265,280 bytes versus the original
4,025,323,520 bytes (37.4% smaller). Filesystem usage after cleanup was 17 GB
used / 24 GB available, rounded. Platform and backup timer recovered normally.
The final runtime uses the wheel built from 0c6a274, including the evidence
conflict fix and migration indexes.

Thirty HTTP rounds after maintenance returned success for all eight endpoints.
Warm medians (previous / final, ms): cases 17.73 / 19.23, issues 16.09 / 17.86,
retests 578.33 / 550.09, health 14.93 / 14.21. The overview pipeline had one
1,099.54 ms first/cold sample; isolated cold-cache comparison remains pending.
Direct read medians for the sampled case: detail 11.49 / 0.54 ms, history
5.43 / 3.84 ms, spec 0.255 / 0.192 ms. These are samples, not a universal bound.
The repaired full backup workflow was restarted after these measurements.

## New upload growth control

Runtime 3863efc fixes the remaining raw-copy retention for compacted successful
uploads. Explicitly reported passes that remain passes, have no accuracy
failure, preserve the displayed summary and have no unknown top-level extension
fields no longer store the untrimmed raw copy. Exceptional uploads still retain
raw evidence. The original content hash and retry deduplication are unchanged.
A regression test confirms retained reproduction/environment fields and one
execution after retry. Full platform suite: 708 passed. The runtime was deployed
and live history/detail and retest-link checks passed.

Alternating old/new fresh processes against the same production database gave
identical pipeline/case/issue response hashes. Across three processes per
version, pipeline first requests were 284-356 ms old and 268-322 ms new; warm
medians were 203-219 ms old and 211-226 ms new. Background backup I/O was active;
this demonstrates no sustained large regression in this sample, not an isolated
filesystem-cold benchmark. Final archive transfer is still in progress.

## Final acceptance checks

The repaired full backup service completed successfully at 2026-12-02 13:06:49
Beijing time. Staging was empty afterward. Oracle4 archive
/opt/afx/afx-platform-20261202T125617+0800.tar matched the source SHA-256:
fed93eb2b7f7bc5124e10305681170d97fcce105a133faef093853a55b32cc66.
Final archive member/database verification is running separately on Oracle4.

After backup I/O stopped, old/new runtimes were alternated in six fresh processes
(three each), with eleven reads per endpoint in each process. Response hashes
matched. Median of the three warm medians, old/new in ms: pipeline 224.21/208.46,
cases 11.06/10.34, issues 78.60/59.08. Combined with the before/after HTTP checks,
these tests found no sustained regression in the exercised workloads. OS page
cache was not flushed on the production host; no claim of isolated disk-cold
performance or an exhaustive workload guarantee is made.

The cloud ASCIR source panel was removed in 8d4d63f. Case DAG rendering and the
local ASCIR viewer remain. Existing failure evidence remains in storage.
Nine focused presentation/static-asset tests passed, JS syntax validation passed,
and the served page-case.js SHA-256 matched the local source after deployment.
The installed runtime upload smoke passed against a temporary database: raw
copy omitted, reproduction data retained, and retry remained idempotent.

Final archive verification completed successfully: every member hash and both
SQLite integrity checks passed, including the service drop-in in the manifest.
The recovery drill, preservation audits, physical collection and measured
performance acceptance are complete. Failed records intentionally retain full
evidence; removing the cloud ASCIR panel does not delete those records' logs.

## Removal of execution timing UI data

User-requested follow-up removes contexts.execution.telemetry, lifecycle,
end_to_end_ns and the admitted/ready/dispatched/started/finished timestamps in
stage_timeline. Non-timing worker/device/state evidence and kernel/e2e core
performance metrics remain. This is separate from hiding the frontend blocks.
The timing-only migration scans every execution status, compares classifier
results and displayed summaries, then updates detail references in short
transactions. It is resumable through compact-data --timing-only --after N.
Runtime e8fe571 applies the same policy to new uploads and omits raw copies when
only display timing changed and classification/summary parity is proven.
Full platform regression: 710 passed. The runtime was deployed and live
history/detail/retest-link checks passed. Historical migration is running as
systemd unit afx-timing-compaction with progress recorded in
/srv/afx-platform/private/timing-progress.json. Physical collection must wait
for migration completion and a fresh reference audit; no space recovery is
claimed yet for this follow-up. Exceptional raw uploads can retain timing until
their unique fields are proven safe to preserve independently.
