"""One case cohort for counts, cursor/page navigation and bulk selection.

Plans retain source and comparison index paths. Head predicates must match the
same execution; joining arbitrary historical executions changes that meaning.
"""
from dataclasses import dataclass
import re

from autofusex.server import db, search


@dataclass(frozen=True)
class CaseSelection:
    sql: str
    args: tuple = ()
    materialize: bool = False
    cache_ids: bool = False

    def count(self, conn):
        return db.scalar(conn, 'cases.count', f'SELECT COUNT(*) FROM ({self.sql})', self.args)

    def keys(self, conn):
        return [r[0] for r in db.fetch_all(conn, 'cases.selection',
            f'SELECT case_key FROM cases WHERE case_id IN ({self.sql}) ORDER BY case_id DESC', self.args)]

    def after(self, conn, cursor, limit):
        return [r[0] for r in db.fetch_all(conn, 'cases.cursor',
            f'SELECT case_id FROM ({self.sql}) WHERE case_id<? ORDER BY case_id DESC LIMIT ?',
            (*self.args, cursor, limit))]

    def page(self, conn, page, limit, *, count_cache=None, selection_cache=None):
        # Selective tag queries benefit from materializing the cohort once.
        # Broad selectors stream by case ID to avoid sorting all matching heads.
        with db.snapshot(conn):
            if self.cache_ids and selection_cache is not None:
                revision = db.scalar(conn, 'cases.selection_revision',
                                     'SELECT revision FROM case_selection_revision WHERE id=1')
                ids = selection_cache.get((revision, self.sql, self.args), lambda: tuple(
                    r[0] for r in db.fetch_all(conn, 'cases.matched_ids',
                                              f'{self.sql} ORDER BY 1 DESC', self.args)))
                total = len(ids)
                page = min(page, max(1, (total + limit - 1) // limit))
                ids = list(ids[(page - 1) * limit:page * limit])
            elif self.materialize:
                rows = db.fetch_all(conn, 'cases.page_materialized',
                    f'WITH matched AS MATERIALIZED ({self.sql}), '
                    'totals AS (SELECT COUNT(*) AS total FROM matched), '
                    'selected AS (SELECT case_id FROM matched ORDER BY case_id DESC LIMIT ? '
                    'OFFSET (SELECT (MIN(?, MAX(1, (total+?-1)/?))-1)*? FROM totals)) '
                    'SELECT total, case_id FROM totals LEFT JOIN selected ON 1 ORDER BY case_id DESC',
                    (*self.args, limit, page, limit, limit, limit))
                total = rows[0][0]
                ids = [r[1] for r in rows if r[1] is not None]
            else:
                if count_cache is None:
                    total = self.count(conn)
                else:
                    revision = db.scalar(conn, 'cases.count_revision',
                                         'SELECT revision FROM read_revision WHERE id=1')
                    total = count_cache.get((revision, self.sql, self.args), lambda: self.count(conn))
                page = min(page, max(1, (total + limit - 1) // limit))
                ids = [r[0] for r in db.fetch_all(conn, 'cases.page',
                    f'{self.sql} ORDER BY 1 DESC LIMIT ? OFFSET ?',
                    (*self.args, limit, (page - 1) * limit))]
        total_pages = (total + limit - 1) // limit
        return ids, total, min(page, max(1, total_pages)), total_pages


def selection(query=None, *, case_id=None, case_key=None):
    if case_id is not None:
        return CaseSelection('SELECT case_id FROM cases WHERE case_id=?', (case_id,))
    if case_key is not None:
        return CaseSelection('SELECT case_id FROM cases WHERE case_key=?', (case_key,))
    if query is None:
        return CaseSelection('SELECT case_id FROM cases')
    case_sql, case_args = query.case_sql()
    if not query.needs_heads:
        return CaseSelection(f'SELECT c.case_id FROM cases c WHERE {case_sql}', tuple(case_args))
    from autofusex.server.result_categories import DISCOVERY_DEFAULT_PREDICATE
    default_results = {'ascgraph_fail', 'schedule', 'legacy_codegen', 'mlir', 'triton_ascend',
                       'af_common', 'fused_kernel', 'pass', 'accuracy_fail'}
    if (not query.case and len(query.head) == 3 and query.visual_results is not None
            and set(query.visual_results) == default_results
            and query.head[0][0] == 'e.backend IN (?,?,?)'
            and set(query.head[0][1]) == {'af-legacy', 'af-mlir', 'triton-npu'}
            and query.head[1] == ('(lower(e.npu_arch) LIKE ?)', ['%910%'])):
        return CaseSelection('SELECT DISTINCT case_id FROM head_filters INDEXED BY head_filters_default '
                             'WHERE ' + DISCOVERY_DEFAULT_PREDICATE, cache_ids=True)
    source_selector = search.source_case_selector(query)
    if source_selector:
        sql, args = source_selector
        head_sql, _ = query.head_sql()
        columns = set(re.findall(r'\be\.([a-z_]+)', head_sql))
        cache_ids = columns <= {'backend', 'npu_arch', 'function_status', 'fail_stage', 'accuracy_status', 'user_id'} and 'SELECT' not in head_sql
        return CaseSelection(sql, tuple(args), cache_ids=cache_ids)
    # Plain result/backend/chip/user/stage filters need only the current head's
    # narrow read model. Complex log/comparison predicates retain their SQL path.
    head_sql, head_args = query.head_sql()
    columns = set(re.findall(r'\be\.([a-z_]+)', head_sql))
    if (columns <= {'backend', 'npu_arch', 'function_status', 'fail_stage', 'accuracy_status', 'user_id'}
            and not columns <= {'backend', 'npu_arch'} and 'SELECT' not in head_sql):
        if query.visual_results is not None:
            parts = query.head[:-1]
            head_sql, head_args = search._join(parts)
            values = query.visual_results
            head_sql += (' AND e.result_category IN (' + ','.join('?' for _ in values) + ')') if values else ' AND 0'
            head_args.extend(values)
        case_join = 'JOIN cases c ON c.case_id=e.case_id ' if query.case else ''
        return CaseSelection(f'SELECT DISTINCT e.case_id FROM head_filters e {case_join}'
                             f'WHERE {head_sql} AND {case_sql}', tuple([*head_args, *case_args]),
                             cache_ids=True)
    comparison = search.comparison_join(query)
    if comparison:
        source, predicate, args = comparison
        return CaseSelection(f'SELECT DISTINCT h.case_id FROM {source} WHERE {predicate}', tuple(args), True)
    head_sql, head_args = query.head_sql()
    columns = set(re.findall(r'\be\.([a-z_]+)', head_sql))
    # Chip/backend-only queries need no execution row, for every consumer.
    if not query.case and columns <= {'backend', 'npu_arch'}:
        return CaseSelection('SELECT DISTINCT h.case_id FROM execution_heads h WHERE '
                             + head_sql.replace('e.', 'h.'), tuple(head_args), cache_ids=True)
    source = search.execution_source(head_sql)
    head_sql = head_sql.replace('e.backend', 'h.backend').replace('e.npu_arch', 'h.npu_arch')
    case_join = 'JOIN cases c ON c.case_id=h.case_id ' if query.case else ''
    if query.case and all(sql.startswith('c.case_id IN (SELECT cc.case_id FROM case_comparisons cc ')
                          for sql, _ in query.case):
        case_sql = case_sql.replace('c.case_id IN (', 'h.case_id IN (')
        case_join = ''
    heads = ('execution_heads h INDEXED BY sqlite_autoindex_execution_heads_1 CROSS JOIN '
             if not query.case else 'execution_heads h JOIN ')
    return CaseSelection(f'SELECT DISTINCT h.case_id FROM {heads}{source} ON e.exec_id=h.exec_id '
                         f'{case_join}WHERE {head_sql} AND {case_sql}', tuple([*head_args, *case_args]))
