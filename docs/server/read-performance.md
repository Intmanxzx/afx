# 页面读取性能工作流

## 2026-12-01 问题发现分页修复

默认筛选在约 46 万个执行头上关联执行状态、去重和精确计数，线上曾多次超过两秒查询预算。原有计数缓存依赖全站 read_revision，问题领取等不改变筛选集合的写入也会触发重算；深分页还需重复扫描 OFFSET 之前的匹配项。对照近期 PR #193、#194、#196–#198，未发现它们新增这条默认全量扫描路径。

迁移 50 增加 head_filters 窄投影及默认筛选部分索引。执行头变化、状态重分类和删除通过同一事务中的触发器维护；case_selection_revision 覆盖投影、用例和特征数据的变化。常见筛选复用 Store 的 ReadCache 缓存有序匹配 ID，总数取集合长度，分页直接切片。缓存最多 32 项、估算 32 MiB；回滚不改变版本，用户显示名和问题状态更新不使集合失效。展示响应仍沿用原有完整依赖版本。

同一生产一致快照上，默认、后续页、深分页、空结果、精度、来源和用户筛选共八个完整 JSON 响应与旧实现一致；默认命中 126999 个用例。本地平台测试 694 passed；npussh mlir 相关测试 25 passed，使用支持项目既有 trigram tokenizer 的 SQLite 3.50。该远端环境的全套测试仍受旧 Node 语法支持及原始 SQLite 功能限制，不能称为全套通过。

已部署到 afx 的 platform-discovery-performance-20261201，systemd ExecStart 和 launcher 均指向新环境，服务 active、NRestarts=0。回环首轮默认第一页 1207ms、第二页 190ms、第 4000 页 107ms（此前约 1594ms）；重复请求约 7–16ms。首次默认请求仍需构建约 12.7 万个 ID，相关写入使缓存失效后也有重建成本。

四个场景轮转、4 请求/秒、并发上限 4、持续 20 秒：回环 80 次零错误，p50/p95/p99 为 20/34/45ms；公网另 80 次零错误，为 928/992/1251ms。此前公网两路并发小样本为 83–164ms，说明公网延迟有明显波动，不能将回环耗时作为用户端延迟承诺。浏览器默认列表和第二页正常，总数 126999、4234 页，未见 console error。这些是短时验收，不是长期容量结论。部署后的日志另有一次总览仅芯片条件 cases.count 超时，本次不据此宣称全站查询超时已消除。

生产一致备份、身份文件和原服务单元保存在 /srv/afx-platform/private/discovery-performance-20261201，旧部署 platform-issue-fastpath-20261201 保留。部署 wheel SHA-256 为 b6393eb8b5b9ff7552a195dc6767bb7a8c5a7057ec151e91cf27bf048c77fd5b，六个修改的服务端 Python 文件与 wheel 内容一致。原始测量保存在 work/discovery-perf-20261201。

所有页面统一采用测量、定位、改造、验收流程。业务 SQL 保留在所属模块，只抽取已存在重复且语义相同的机制，避免为每个页面新增缓存、线程池或分页框架。

## 1. 固定基线

从浏览器记录真实请求参数、请求依赖和渲染耗时。场景包括默认筛选、空结果、多后端、深分页、详情和不同权限。默认筛选变化时同步更新基准场景。已有 tools/platform/bench_platform.py 是合成数据容量测试，会初始化数据库，不能直接用于生产只读诊断；且未覆盖当前页面全部默认筛选，不能代替页面基线。

比较浏览器加载、公开 HTTP、服务器回环 HTTP、查询函数和 SQL 耗时。记录首次与后续请求、p50/p95、响应大小、并发批次耗时、内存和写入延迟。首次请求不等于冷缓存；小样本 p95 仅作初筛。HTTP 新连接测量需注明 TLS 开销，不代表浏览器复用连接后的耗时。

## 2. 定位与优化顺序

统一 HTTP 测量入口是 tools/platform/bench_reads.py。场景文件是名称到 GET 路径的 JSON 映射，例如 {"health":"/healthz"}，实际测量填入页面真实筛选参数。命令：

    python tools/platform/bench_reads.py --base-url http://127.0.0.1:8100 --scenarios scenarios.json --runs 10

并发对比追加 --concurrency 4。身份从环境变量 AFX_BENCH_TOKEN 读取，报告不输出凭据或正文，禁止重定向。失败请求单独记录并返回非零退出码。首次和后续样本分别报告，每次使用新连接；工具不测浏览器渲染，也不代替结果一致性验证。

定速混合负载使用 --rate 50 --duration 60 --concurrency 12，按场景轮转发起请求。延迟从计划发送时刻计算，包含客户端排队，报告实际完成速率和错误数，避免把发起速率当作吞吐。分别验证预热、不重复筛选和持续写入导致失效的场景；短时结果不能替代长时间容量测试。

公共列表响应复用 ReadCache，通过 main/content 的 read_revision 触发器与查询快照绑定。相关表的写入事务同时更新版本，回滚不会失效；心跳和 token 使用时间不触发失效。此机制仅用于身份无关的用例与问题列表。修改输出依赖时同时检查触发器覆盖，不能套用于权限或随时间自动变化的响应。

使用 Store.open_readonly 读取现有库，不进行迁移。查看 EXPLAIN QUERY PLAN，检查扫描范围、关联次数、临时排序、重复总数计算和逐条补查。trace 回调间隔包含 Python 开销，仅作分段采样；精确 SQL 计时需包含 execute 和完整 fetch。重放与压力测试优先使用一致数据副本。

先减少扫描、无用 JOIN 和重复查询，再检查索引是否匹配实际筛选及排序。列表先选本页 ID，再批量加载展示字段；大日志仅在详情加载。精确总数和页 ID 使用一致快照；排序包含稳定唯一的末级键。不能以更改统计口径换取速度。

## 3. 公共机制的边界

沿用现有职责：Store 管理连接和只读访问，search/result_categories 管理筛选语义，ReadCache 管理缓存容量和并发合并，overview 管理总览只读计算。HTTP 层负责鉴权、参数和响应，不堆业务 SQL。只有明确的重复机制才抽取公共实现。现有代码不全部满足这些目标，逐步迁移并验证。

缓存应复用基础组件，但失效条件按数据依赖确定：

| 数据 | 必须考虑的变化 |
|---|---|
| 总览、执行列表 | 上传、head 更新、重分类、统计重建、筛选条件 |
| 问题列表与详情 | 上述变化，以及领取、续租、关闭、合并、处理标签、验证状态 |
| 知识库 | 发布、编辑、撤回、查询者权限 |
| 运维与配置 | 心跳、时间推进、配置变更、用户身份和可见范围 |
| 能力画像 | 执行数据、特征、比较参数、抽样规则 |

不能将所有接口统一套 ingest_seq。缓存引入前需说明每条相关写路径如何使其失效；状态页没有可靠版本机制时保持实时查询。权限相关响应不能跨用户共享。多进程仅用于已测出的并发 CPU 瓶颈，不能替代 SQL 优化。

## 4. 各页面的基准覆盖

| 页面 | 必测请求 |
|---|---|
| 总览 | totals、pipeline、matrix、perf；默认和组合筛选 |
| 问题发现 | 默认第一页、后续页、深分页、空结果、详情与历史 |
| 修复闭环 | 三个维度、当前/历史关联、状态筛选、详情及轮次 |
| 能力画像 | axes、points、patterns；真实后端与特征 |
| 知识库 | 搜索、分页、详情、不同发布状态和权限 |
| 运维 | summary、efficiency、配置及任务；不同身份与节点规模 |

## 5. 验收与发布

新旧实现读取同一一致快照，以相同参数和身份对照完整 JSON、排序、总数、分页边界、错误行为及权限。缓存需验证写入后立即可见、并发失效和容量。生产数据持续变化时，响应差异不能直接判为回归。

记录单请求与并发的前后指标和执行计划，不能只给热缓存成绩。普通列表可先以代表数据集上回环 p95 小于 200ms 为目标；这是优化目标，不是当前性能承诺。复杂分析请求单独设预算。

按仓库约定在 npussh mlir 加载环境和项目运行时完成相关测试，检查两张 NPU 占用并保留已有任务；仅服务端改动不启动 NPU 工作负载。部署前确认当前实际主机，遵循安装与备份流程，保留回退版本与数据身份。发布后复查回环 HTTP、公开 HTTP、实际页面和写入功能。

每次优化提交说明瓶颈、查询及公共机制变更、结果一致性证据、性能前后对比、缓存失效依据和剩余限制。

## 统一查询入口与用例集合

服务端读取逐步迁移到 db.fetch_one / fetch_all / scalar。调用方传入 Store 提供的连接、稳定的业务查询名称、SQL 模板与绑定参数；入口覆盖 execute 和完整 fetch，关闭游标，记录耗时、返回行数与结果状态。超过 250ms 或失败的查询记录 WARNING，其余记录 DEBUG；日志保留 SQL 模板，不记录绑定参数。新 SQL 必须继续使用参数绑定，名称不能来自用户输入。

默认每条查询预算为 2 秒，超时沿用 HTTP 408 / query_timeout。预算通过 SQLite progress handler 执行，嵌套读取继承更早的截止时间，退出后恢复外层期限。它限制 SQLite 执行，不是 HTTP 请求的总期限，也不能中断阻塞的 Python 自定义函数或代替锁等待预算。连接上的 progress handler 由 db 管理。

db.snapshot 复用已有事务，否则建立并在退出时释放读取快照；读取入口不提交业务写事务。Store 仍负责连接、只读约束、写锁和写事务。公共响应缓存继续由 read_queries / ReadCache 管理，不因这次抽取改变失效规则或权限范围。

当前已接入 queries.py 与 search.py 的显式 SQL 读取，包括用例列表、详情、历史、总览聚合、搜索选项。问题列表、详情、关联用例与复现数据已集中到 issue_queries.py；复测轮次任务、失败全选、批次摘要、批次任务页和复用配置已集中到 retest_queries.py，两者均通过 db 读取。原业务模块保留调用入口与生命周期写操作。日志内容读取、配置读取、知识库等仍有原有 SQL；本次尚未迁移全库查询。

问题详情和复测的多条查询复用同一快照；详情在领取等写事务内调用时，继续使用调用方事务，不自行提交或回滚。复测配置继续检查写权限和发起人，公开批次继续按发起人加批次标识区分。新层不增加缓存，避免缓存过期的租约或任务状态。

case_queries.selection 将搜索条件编译为一个 CaseSelection，供总数、游标分页、页码分页和全选复用。来源走 cases_source 索引与 EXISTS；标签保留比较索引与一次物化的分页策略；仅后端/芯片条件直接读取 execution_heads。分页总数与页 ID 使用同一快照。总览的执行数量继续查询统计聚合表，其用例总数复用 CaseSelection，不能把执行条数当作用例数。

2026-12-01 本地合成数据对照：基于 master 641692a，50,001 个用例、150,001 条执行头，15 个完整分页响应、5 个全选响应、5 个总数全部一致。交替执行 5 次，第一页中位耗时如下（毫秒）：

| 场景 | master | 本分支 |
|---|---:|---:|
| NNSmith + 芯片/后端/结果 | 23.66 | 23.93 |
| Baize + 芯片 | 3.92 | 4.07 |
| 芯片 + 后端 | 16.91 | 9.50 |
| 两种来源 + 芯片 | 26.45 | 26.13 |
| 空结果 | 1.26 | 1.27 |

这是本地合成数据的预热单请求对照，不代表现网耗时、冷缓存或并发容量。来源筛选的差异在本次小样本波动范围内；仅后端/芯片条件减少了执行表访问。

问题/复测迁移对照覆盖当前和历史关联、分页边界、详情及复现、同名不同发起人批次、复用配置和失败全选，共 23 个完整响应与迁移前一致。80 个用例、160 个复测任务的本地预热测试中，整组请求中位耗时由 2.34ms 变为 2.45ms（5 次交替执行）；此数据仅用于检查本次抽取的开销，不代表大规模生产性能。另有测试在批次摘要查询后并发更新任务，验证本次任务页仍使用原快照，下次请求能读取新状态。


### Remaining API reads

Profile, regression selection, knowledge, fleet/efficiency, source jobs, Baize imports,
classification status/rules, account/authentication, task configuration, settings and
content reads now use the named db fetch functions. Reads inside mutations retain
the caller's connection and transaction. Profile computations, regression previews,
knowledge details and overview cache checks use shared snapshots. Knowledge export
reads 200 records at a time in one snapshot; the HTTP response still buffers JSONL.

This does not apply the interactive two-second policy to schema migrations,
background classification scans, ingestion/statistics rebuilds, or lifecycle writes.
Those operations retain their existing job and transaction ownership. SQL remains
in domain modules; db owns execution policy rather than all business SQL.

Master PR 192 is included: issue case reads preserve latest results for the current
case revision, and historical no-coverage round corrections remain in lifecycle code.


### Read boundary enforcement

All business SELECTs (including ingest, issue transitions and retest lease checks)
use db on the caller's connection. db.scan provides context-managed fetchmany
batches (500 rows by default), a 30-second DB-work budget per fetch and optional
cancellation between batches. Application processing is outside each fetch budget;
an outer time_limit can enforce an overall deadline. Early exit closes the cursor.
Offline schema/data migrations, backup consistency and aggregate rebuild functions
are the explicit exceptions in test_query_boundary.py. New direct or dynamic SQL
outside those functions fails the boundary test. Writes and transaction controls
remain with their existing owners.

### 2026-12-01 production validation

Completed business read migration and boundary checks; platform suite 671 passed,
then the final query/index checks and issue tests 128 passed. Production snapshot
comparison preserved seven full response payloads. The source+chip overview timed
out on the old code; removing its unnecessary executions join made it succeed.

The first production trial exposed issue-page and retest-summary timeouts under
live uploads, so the service was rolled back immediately. The final revision limits
issues before calculating member counts and adds migration 47's covering partial
retest_manual_summary index. Existing ordering and response values are preserved.

Final deployment: afx, platform-unified-db-20261201, with the existing three read
processes and dependencies pinned to the prior deployment. 40 staging requests,
64 production loopback requests and 24 public HTTPS requests passed. The production
observation covered eight rounds spaced ten seconds apart under continuing uploads;
no query timeouts, database-lock errors or automatic restarts were observed. This
is a short smoke/soak check, not a long-term capacity guarantee.

Loopback median/max milliseconds: source case list 29.98/119.48, source+chip
pipeline 38.35/581.00, issue list 34.30/1211.45, retest list 564.46/1121.14.
51 installed server Python files matched the deployment wheel; wheel SHA-256:
061d7a39391573ad003a48fb3ab2cb0642101092cffd8fdc8900375ceeac1772.

Evidence and pre-change service unit are stored at
/srv/afx-platform/private/unified-db-20261201. The prior deployment remains
platform-issue-round-latest-20261201. Rollback restores afx-platform.service.before,
runs systemctl daemon-reload and restarts afx-platform; migration 47 only adds an
index and is compatible with the prior application.

### Operations dashboard follow-up

The operations page was not covered by the earlier eight-endpoint production probe.
Its received-at upload counts scanned the execution table; latest-per-client and
shape efficiency reads also lacked suitable time/client indexes. Migration 48 adds
three non-CPU partial indexes. Upload counts explicitly use executions_ops_received
because SQLite otherwise preferred a full client-index scan to avoid grouping sort.
On the same snapshot this SQL changed from 1.17s to 21ms; complete summary and
efficiency responses remained identical at a fixed clock and took about 0.36s each.
The UI starts both requests together, retaining the existing presentation and errors.

Deployed as platform-ops-query-20261201. Full platform tests: 672 passed; final
operations tests: 38 passed. Six two-request rounds on loopback and six on public
HTTPS succeeded; recent loopback rounds were 0.47–0.79s with no automatic restart.
Rollback unit: /srv/afx-platform/private/unified-db-20261201/ops.service.before.

Operations historical aggregates now share a bounded Store-local ReadCache using
30-second buckets. Concurrent misses share one calculation; failed reads are not
cached. Keys retain client/filter scope. SQL uses the first request's exact rolling
window, rather than rounding its cutoff. Online state, runtime, daemon controls,
queue counts and diagnostic windows are read on every request; response dictionaries
are rebuilt so cached rows cannot be changed by response assembly. The cache is
128 entries / 8 MiB and is separate from data-version-invalidated page caches.

Validated expiration, concurrent miss sharing, Store isolation and live client
state updates. Platform suite: 674 passed. Deployed platform-ops-cache-20261201;
six loopback and six public rounds of the two ops APIs passed. A calculation round
was 561/621ms and subsequent cached rounds 38–59ms. No automatic restart.
Rollback unit: /srv/afx-platform/private/unified-db-20261201/cache.service.before.

### Default discovery and repair filters

Actual UI defaults reproduced additional slow reads missed by unfiltered probes:
repair count/page repeatedly probed membership; discovery counted all matching
heads for each page. Migration 49 indexes the shared result-category expression.
Repair materializes matching issue counts per query. Common discovery result
filters use equivalent direct predicates (exhaustively checked over status/stage/
accuracy combinations); page totals are cached by exact read revision and filter,
so navigation reuses totals and uploads invalidate them immediately.

Full platform suite: 676 passed. Default repair/discovery response payloads match
the prior version on the production snapshot. Deployed platform-default-query-20261201.
Three rounds of two pages for each endpoint passed on loopback and public HTTPS.
Observed first loopback pages: repair 1310ms, discovery 1502ms; second pages 592ms
and 96ms. Warm responses: 12–25ms. Cold first loads still have measurable latency;
these measurements do not establish browser rendering performance. No automatic
restart. Evidence: private/unified-db-20261201/pages-production.jsonl; rollback unit
pages.service.before in the same directory.
