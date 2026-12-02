"""Bounded removal of obsolete delivery copies, including on idle installations."""
import sqlite3


def sweep(store, report):
    from autofusex.client.cleanup import access, retest_access
    from autofusex.execution.storage.stage_facts import retire_raw_fact_outbox
    candidates = [store.home / 'retest' / 'shared' / 'results.sqlite',
                  store.home / 'results' / 'results.sqlite']
    with store.connect() as db:
        candidates.extend(store.home / 'runs' / row[0] / 'results.sqlite'
                          for row in db.execute('SELECT id FROM runs'))
    offset = int(store.get('legacy_fact_cleanup_cursor', 0)) % len(candidates)
    selected = (candidates[offset:] + candidates[:offset])[:64]
    store.put('legacy_fact_cleanup_cursor', (offset + len(selected)) % len(candidates))
    if len(candidates) > 64:
        report['migration_pending'] = True
    try:
        with access(store.home), retest_access(store.home):
            for path in selected:
                if not path.exists() or any(p.is_symlink() for p in (path, *path.parents)):
                    continue
                try:
                    # A bounded write batch, never a recursive filesystem walk.
                    removed = retire_raw_fact_outbox(path, batch_size=4096)
                    report['legacy_fact_copies_removed'] = report.get('legacy_fact_copies_removed', 0) + removed
                    if removed == 4096:
                        report['migration_pending'] = True
                except (OSError, ValueError, sqlite3.Error):
                    report['legacy_fact_databases_skipped'] = report.get('legacy_fact_databases_skipped', 0) + 1
    except BlockingIOError:
        report['lock_busy'] = report.get('lock_busy', 0) + 1
