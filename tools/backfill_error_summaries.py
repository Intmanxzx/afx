"""Populate summaries for functional failures only; original uploads remain intact."""
import argparse
import json
import time
from autofusex.server.store import Store, get_content
from autofusex.server.error_logs import summary
from autofusex.server.plog_summary import EXTRACTOR_VERSION, persist


def backfill(store, *, batch_size=100, pause=.1):
    cursor = 0
    total = 0
    while True:
        with store.connect() as conn:
            rows = conn.execute(
                'SELECT e.exec_id,e.detail_content_id,e.log_content_id,e.log_summary '
                'FROM executions e LEFT JOIN execution_error_summaries s ON s.exec_id=e.exec_id '
                'WHERE e.exec_id>? AND e.function_status IN '
                "('gen_fail','ascgraph_fail','compile_fail','runtime_fail','build_fail','timeout') "
                'AND (s.exec_id IS NULL OR s.extractor_version!=? '
                'OR s.detail_content_id IS NOT e.detail_content_id '
                'OR s.log_content_id IS NOT e.log_content_id OR s.fallback IS NOT e.log_summary) '
                'ORDER BY e.exec_id LIMIT ?', (cursor, EXTRACTOR_VERSION, batch_size)).fetchall()
            if not rows:
                return total
            values = []
            for row in rows:
                eid, did, lid, fallback = row
                cursor = eid
                detail = get_content(conn, did) if did is not None else None
                log = get_content(conn, lid) if lid is not None else None
                if (did is not None and detail is None) or (lid is not None and log is None):
                    continue
                value = summary(json.loads(detail) if detail else None,
                                log.decode(errors='replace') if log else None, fallback)
                values.append((eid, did, lid, fallback, value))
        with store.write() as conn:
            for eid, did, lid, fallback, value in values:
                current = conn.execute("SELECT detail_content_id,log_content_id,log_summary FROM executions WHERE exec_id=? AND function_status IN ('gen_fail','ascgraph_fail','compile_fail','runtime_fail','build_fail','timeout')", (eid,)).fetchone()
                if current is not None and tuple(current) == (did, lid, fallback):
                    persist(conn, eid, did, lid, fallback, value)
                    total += 1
        if total % 1000 < batch_size:
            print('processed', cursor, 'persisted', total, flush=True)
        time.sleep(pause)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data')
    args = parser.parse_args()
    print('completed', backfill(Store(args.data)), flush=True)
