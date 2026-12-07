"""Non-destructive, explicit upgrade of category-partitioned function issues."""
from collections import defaultdict

from autofusex.server import issues
from autofusex.server.store import now_ms


def migrate(store, *, apply=False):
    """Keep IDs and repair evidence; leave concurrent repair leases intact.

    Run with server writes stopped. Preview rolls back the entire transaction.
    Independent repairs and terminal evidence remain available under their IDs.
    """
    with store.write() as conn:
        conn.execute('SAVEPOINT function_signatures')
        groups = defaultdict(list)
        mixed_source = []
        sources_by_issue = defaultdict(set)
        for member in conn.execute(
                "SELECT DISTINCT ic.issue_id,c.case_source FROM issue_cases ic "
                "JOIN cases c USING(case_id) JOIN issues i USING(issue_id) "
                "WHERE ic.role='affected' AND i.dimension='function' AND i.cluster_generation=2"):
            sources_by_issue[member['issue_id']].add(member['case_source'])
        all_rows = list(conn.execute("SELECT * FROM issues WHERE dimension='function' AND cluster_generation=2"))
        report = dict(applied=apply, updated=0, title_updated=0, merged=[], deferred=[])
        # Titles are presentation metadata and may be corrected even after an
        # issue is claimed. Membership and signatures of claimed/frozen issues
        # remain untouched.
        for row in all_rows:
            if row['log_summary']:
                title = issues.function_title(row['backend'], row['category'],
                                              row['log_summary'], row['primary_category'])
                if title != row['title']:
                    conn.execute("UPDATE issues SET title=? WHERE issue_id=?",
                                 (title[:300], row['issue_id']))
                    report['title_updated'] += 1
        # Only open, unfrozen automatic issues are eligible for reclustering.
        # Claimed, verifying, terminal, manually merged, and frozen issues are
        # retained under their existing IDs and signatures.
        for row in all_rows:
            if (row['status'] != 'open' or row['frozen_at'] is not None
                    or row['duplicate_of']):
                report['deferred'].append(dict(issue_id=row['issue_id'],
                                               reason='claimed or frozen issue; title refreshed only'))
                continue
            sources = sources_by_issue[row['issue_id']]
            # A legacy issue may contain both sources. It cannot be assigned a
            # single upgraded key without moving evidence, so leave it for an
            # explicit current-state refresh rather than collapsing partitions.
            if len(sources) > 1:
                mixed_source.append(row['issue_id'])
                continue
            if not sources:
                mixed_source.append(row['issue_id'])
                continue
            source = next(iter(sources))
            from autofusex.server.issue_pairs import scoped_signature
            signature = issues._source_digest(source, 'function', row['category'],
                                       issues.normalize(row['log_summary']) or 'No diagnostic evidence')
            signature = scoped_signature(signature, row['comparison_scope'])
            groups[signature].append(row)
        if mixed_source:
            report['deferred'].append(dict(issues=mixed_source,
                                           reason='mixed or missing case sources; current-state refresh required'))
        # Keep an existing canonical signature stable; on the first upgrade prefer
        # the most advanced repair, then the oldest issue.
        ranks = {'summarizing': 0, 'regressing': 1, 'verifying': 2, 'claimed': 3,
                 'open': 4, 'resolved': 5, 'closed': 6}
        migrated = []
        for signature, rows in groups.items():
            if any(r['status'] == 'verifying' or r['frozen_at'] is not None or r['similar_to'] for r in rows):
                report['deferred'].append(dict(issues=[r['issue_id'] for r in rows],
                                               reason='frozen verification group'))
                continue
            candidates = [r for r in rows if not r['duplicate_of']]
            if not candidates:
                continue
            target = min(candidates, key=lambda r: (r['signature'] != signature,
                         ranks[r['status']], r['issue_no']))
            target_id = target['issue_id']
            # Preserve an intentional administrative merge out of this group.
            aliases = {r[0] for r in conn.execute(
                "SELECT issue_id FROM issue_signature_alias WHERE dimension='function' AND backend='' "
                "AND signature IN (%s)" % ','.join('?' for _ in rows),
                [r['signature'] for r in rows])}
            external = aliases - {r['issue_id'] for r in rows}
            if external:
                report['deferred'].append(dict(issues=[r['issue_id'] for r in rows],
                                               reason='existing external merge'))
                continue
            migrated.append((signature, rows))
            conn.execute("INSERT OR REPLACE INTO issue_signature_alias VALUES('function','',?,?)",
                         (signature, target_id))
            for row in rows:
                if row['issue_id'] == target_id:
                    continue
                if row['duplicate_of']:
                    continue
                if row['status'] in issues.ACTIVE or row['status'] in issues.TERMINAL:
                    report['deferred'].append(dict(issue_id=row['issue_id'], into=target_id,
                                                   reason='existing repair or terminal evidence'))
                    continue
                # Copy every evidence column, including pass/skip and round numbers.
                columns = [r[1] for r in conn.execute('PRAGMA table_info(issue_cases)')]
                others = [c for c in columns if c != 'issue_id']
                names = ','.join(others)
                conn.execute(f"INSERT OR IGNORE INTO issue_cases(issue_id,{names}) "
                             f"SELECT ?,{names} FROM issue_cases WHERE issue_id=? AND role='affected'",
                             (target_id, row['issue_id']))
                conn.execute("UPDATE issue_current SET issue_id=? WHERE issue_id=?",
                             (target_id, row['issue_id']))
                conn.execute("INSERT OR REPLACE INTO issue_signature_alias VALUES('function','',?,?)",
                             (row['signature'], target_id))
                conn.execute("UPDATE issue_signature_alias SET issue_id=? WHERE issue_id=?",
                             (target_id, row['issue_id']))
                issues._cancel_tasks(conn, row['issue_id'])
                issues._set_status(conn, row, 'closed', 'system', 'merged', target_id,
                                   duplicate_of=target_id, close_reason=f'merged into {target_id}',
                                   owner_user=None, agent_id=None, lease_id=None, lease_expires_at=None)
                issues.event(conn, target_id, 'system', 'merged_from', None, None,
                             f"{row['issue_id']} (function signature no longer includes primary category)")
                report['merged'].append(dict(issue_id=row['issue_id'], into=target_id))
            if target['signature'] != signature:
                conn.execute("INSERT OR REPLACE INTO issue_signature_alias VALUES('function','',?,?)",
                             (target['signature'], target_id))
                conn.execute("UPDATE issues SET signature=? WHERE issue_id=?", (signature, target_id))
                report['updated'] += 1
            conn.execute("UPDATE issues SET case_count=(SELECT COUNT(DISTINCT case_id) FROM issue_cases "
                         "WHERE issue_id=? AND role='affected') WHERE issue_id=?", (target_id, target_id))
        # Signatures are derived metadata. Historical execution/log contents remain intact.
        for signature, rows in migrated:
            for row in rows:
                if row['signature'] != signature:
                    # Legacy signatures did not contain source and can be
                    # shared by Baize and NNSmith. Restrict the rewrite to
                    # this issue's affected cases to avoid cross-partition
                    # metadata corruption.
                    conn.execute(
                        'UPDATE executions SET issue_signature=? WHERE issue_signature=? '
                        'AND case_id IN (SELECT case_id FROM issue_cases '
                        "WHERE issue_id=? AND role='affected')",
                        (signature, row['signature'], row['issue_id']))
        if apply:
            conn.execute('INSERT INTO audit_log(at,actor,action,detail) VALUES(?,?,?,?)',
                         (now_ms(), 'offline', 'issues.function_signatures',
                          str({k: len(v) if isinstance(v, list) else v for k, v in report.items()})))
        else:
            conn.execute('ROLLBACK TO function_signatures')
        conn.execute('RELEASE function_signatures')
        return report
