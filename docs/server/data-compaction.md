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
