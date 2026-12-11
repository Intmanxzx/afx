# 修复闭环：聚类、筛选与处置 API

所有维度的聚类签名均包含用例来源（`nnsmith` / `baize_torch` 等），不同来源即使
错误相同也分别创建 issue，Legacy/MLIR 配对和后继问题也沿用该来源分区。
功能签名还包含首错误日志标准化结果 + function_status/fail_stage；主算子类别不参与
功能签名，同一个来源的同一错误不会因整张图包含 Reduce、View 或 Transpose 而拆分。
精度签名包含主算子类别及已提取的数值异常、严重程度、错误比例和分布；性能签名包含
主算子类别。当前 issue.backends 配置仍决定哪些后端进入问题池。

来源直接使用 case_traits 已读取的 case_source，普通上传不增加 SQL 查询；摘要仍为
16 字节，继续使用现有签名索引。NNSmith 保持原来的签名字节，其他来源加入
case-source 和具体来源名作为摘要命名空间。因此现有 NNSmith issue 无需迁移或
重新聚类，其 ID、状态、领取、租约、用例关联、验证、回归及总结记录都保持原样。
Baize 后续上传相同错误时创建独立 issue，不作为已有 NNSmith issue 的后继。
旧签名专用迁移也按来源分组，遇到混合来源会报告 deferred；本次不执行存量刷新或重建。

2026-12-01 来源分区验证：本地平台测试 687 项、MLIR 机器相关服务端测试 139 项通过；
现网快照的 11,419 个 NNSmith issue 新旧签名全部一致。200 条执行一批的本地合成
上传对照中，旧版两轮中位耗时 80.4/84.9ms，新版 79.5/80.9ms；单条重复上传
均为 94 条 SQL、其中 31 条 SELECT。这是小规模本地对照，不代表生产吞吐上限。
部署于 afx 的 platform-issue-source-20261201，未运行数据迁移；切换前后 issues、
issue_cases、issue_current、issue_events、issue_rounds、retest_tasks、issue_round_users、
users、user_tokens 的逐表哈希一致。回环和公网默认问题页、来源筛选及健康检查通过。
备份、回退服务配置、哈希和验证记录保存在服务端私有目录
/srv/afx-platform/private/issue-source-20261201。

主类别优先级：Reduce > Transpose > Concat > Split > Gather > Scatter > View >
Reshape > Broadcast > Elementwise。大小写兼容旧数据，缺少有效类别时为 Unknown。

首日志保留 ERROR、op 名称、dtype、错误码、shape 和错误值。只标准化时间、PID、
源码行号、地址及 graph 标识等动态信息；原始执行日志不修改。无 ERROR 时读取具体
Python 异常、dtype 校验、环境/原生崩溃证据；超时使用稳定超时描述。缺证据使用
No diagnostic evidence，不用生成代码或弃用警告作为错误。issue.log_summary 保存
完整选中行；title 仅作为截断的展示标题。

## 查询

### Legacy / MLIR 对比与成对 issue

当前对比状态按 case、构图版本和精确芯片计算，记录 Legacy、MLIR 与性能基准的
执行 ID。两条 AF 记录齐全时各生成一个 F/A/P 标记；缺少任一侧记录时为 Unknown。
每组后缀为 LegacyPassMlirFail、LegacyFailMlirPass、BothFail、BothPass。
Fail 表示非 Pass：功能要求 function_status=pass，精度另要求 accuracy_status=pass，
性能另要求两侧精度通过、有有效 kernel 时间且低于既定慢速阈值。
缺少测量数据属于未通过；Unknown 仅表示缺少后端执行记录。

搜索支持 tag:ALegacyPassMlirFail、tag:Unknown，可与芯片、算子等条件组合。
用例 API 返回 comparisons 和对照执行 ID，页面标记可点击筛选。

Legacy 明确精度通过时，MLIR 功能、精度、性能问题分别进入 MF、MA、MP；
其余失败进入 F、A、P。同一对共用 pair_no，独立领取和验证；默认优先级分别为
normal 和 low。验证或回归中的同类新问题建立 high 优先级后继并通过 similar_to 关联。
详情提供 paired_issue_id；配对关系与后继关系互不替代。

当前执行头变化统一进入 issues.refresh_case_state，更新对比和所有相关后端归属。
历史乱序上传不改变当前结果；构图替换清理旧对照。验证回执沿用固定任务与源 issue
范围；缺少明确精度通过不能作为修复成功。历史成员与轮次继续保留审计。

存量刷新须在私有备份副本预演，再停止服务写入执行：

    PYTHONPATH=. python tools/issue_comparison_refresh.py DATA --offline
    PYTHONPATH=. python tools/issue_comparison_refresh.py DATA --offline --apply

默认事务回滚预览（Store 初始化仍会迁移 schema）。重复执行不会重复创建 issue。
tools/comparison_refresh_audit.py 用于隔离副本，检查原始执行、身份、任务和轮次哈希，
并检查第二次刷新无新增 issue、无成员迁移。不能用破坏性的 issue_rebuild 代替该流程。

GET /api/issues（公开读取，标准 data envelope）：

| 参数 | 说明 |
|---|---|
| dimension | function / accuracy / performance |
| selected_backends | 逗号分隔后端；backend 为单后端兼容参数 |
| chips | 与总览共用：a2a3 / a5 / 精确芯片值，多选逗号分隔 |
| results | 与总览共用结果分类码；none 表示空选择。精度/性能页不发送此项 |
| categories | 主算子类别，可多选 |
| treatment | ignore / low / normal / high，可多选 |
| status | open / claimed / verifying / regressing / summarizing / resolved / closed，可多选 |
| scope | current：当前失败关联；all：包含历史关联，默认 all |
| comparison_scope | general：普通类，mlir：M 类；逗号分隔多选，none 表示空选择 |
| q | issue ID、标题或日志文本搜索，最多 128 字符 |
| case_q | 复用 case 搜索表达式，例如 category:Reduce |
| page, limit | 页码从 1 开始，每页 1–200，默认 50 |
| after | 不透明分页游标，不能与 page 同用 |

后端、芯片、结果及 case_q 必须在同一条关联执行上满足。筛选完成后返回去重 issue。
返回 issues、page、page_size、total、total_pages、next_cursor。
每个 issue 增加 backends（完整历史影响后端）、primary_category、treatment、
matched_case_count（筛选命中的唯一 case 数）、current_case_count（当前关联唯一 case 数）。
case_count 保留累计唯一 case 数；列表与详情统一展示当前数 / 累计数，均按唯一 case 去重。
列表单元格悬停提示保留筛选匹配数；关联信息加载完成前当前数显示“加载中…”，不以匹配数代替。旧 backend 字段仅为兼容的
首次后端，不能用于判断完整影响范围。

修复页默认 scope=all、treatment=low,normal,high；不继承总览隐藏错误的默认值。
结果与阶段按首次失败证据筛选，避免通过后的 issue 被原失败阶段筛选排除。
首次失败的筛选字段保存在 issue_case_evidence 派生表，由关联和执行分类触发器同步，
列表计数与分页不再逐条回查执行历史大表。查询沿用 2 秒时限。
默认状态仍排除 resolved/closed，需查看时手动勾选“已关闭”。
页面默认不限制 membership_status；当前关联为空或已合并的问题仍可按原编号、流程状态和历史失败证据查询。
“全部 issue”清除条件，使用 scope=all，可找到已解决、忽略和已无当前失败的 issue。
侧边面板复用总览组件；后端、芯片、结果与阶段顺序一致，随后为主算子类别、处理标签、
修复状态。不展示具体 Op、dtype、独立精度结果。

GET /api/issues/{id}/cases 支持 scope=current|history|all，默认 all 保持兼容。
未领取（open）且从未领取、无修复或验证历史的 issue，只要当前关联用例清空就自动关闭。
复测或普通执行通过、转移到其他问题、无 AF 融合、手动移动和构图替换均适用；
累计历史关联及其结果不阻止关闭。关闭只表示该 issue 无当前待处理用例，不表示所有历史用例验证通过。
自动关闭保留 issue、关联和事件，并写入 close_reason；已领取过的 issue 继续原流程。
存量空关联问题可先在私有备份副本预演，再停服务执行补齐：

    PYTHONPATH=. python tools/close_empty_issues.py DATA --offline
    PYTHONPATH=. python tools/close_empty_issues.py DATA --offline --apply

默认回滚预演；关闭记录使用 auto_closed_empty，原有自动复测关闭事件保持不变。

current 只返回 issue_current 指向的普通执行头；history 返回已不属于本 issue 的历史关联；
all 返回累计关联证据。历史行的 function_status 等字段属于 last_exec_id 证据，
run_kind 标明是否来自候选包验证；head_* 字段和 current_issue_id 表示当前执行结果和归属。
候选包 verify/regress 不推进普通执行头，其通过结果不代表当前运行版本已经通过。
分页支持 after 和 limit（1–200），游标以返回值为准。
同一 case 在不同后端或芯片的关联分别返回，不可用 case_id 单独去重任务。
GET /api/issues/{id} 返回 backends、主类别、处理标签、current_case_count 及已有事件和轮次信息。
classifications 只来自当前关联；没有当前关联时返回空数组，不再用历史验证证据补齐。
详情分别展示当前关联、历史关联与验证回归轮次，累计 case_count 保留原义。
用例表优先展示“最新执行结果”，历史关联和回归证据将当前问题链接放在结果下方。
证据来源、证据执行结果和当时对本问题的结论放入默认收起的“查看历史”，
结论统一使用通过、失败、跳过、无效标签；历史失败不表示最新执行仍失败。

旧执行头缺少当前关联时，在停止服务写入并备份后可显式补齐：

    PYTHONPATH=. python tools/issue_memberships.py DATA --offline
    PYTHONPATH=. python tools/issue_memberships.py DATA --offline --apply

默认预览会回滚。工具只补齐当前同版本功能/精度失败头的缺失关联，按现行签名归类；
保留旧 issue、last_exec_id、验证结论与轮次，已有当前关联不覆盖。
验证、回归、汇总状态 issue 的全部成员及同错误组跳过，并在报告中计数。

## 管理员设置处理标签

POST /api/admin/issues/{id}/treatment，需要管理员 Bearer token。

请求示例：{"request_key":"unique-operation-id","treatment":"high","reason":"优先修复公共模块"}

四个取值：ignore（忽略）、low（低优先级）、normal（普通优先级，默认）、high（高优先级）。
reason 可省略，最多 500 字符。返回 issue_id、treatment。相同 request_key 与相同请求
重试幂等；改用同 key 提交不同请求返回 409。非管理员返回 403，不存在返回 404，非法输入 400。

忽略不代表已解决。忽略中的 issue 不允许自动或指定领取；改回 high/normal/low 后，
原来 open 的 issue 可重新领取。标签本身不会重开 resolved/closed 的流程状态。
忽略正在处理的 issue 会取消待执行/已领取的复测任务，将未完成轮次标为 invalid，释放
issue 租约并返回 open，旧 worker 结果被拒绝。已完成结果保留。每次操作记录旧/新标签、
操作者、时间和原因。领取按 high、normal、low，再按影响 case 数排序。

验证与回归仍走既有 claim/verify/complete/knowledge API。验证任务按 case + backend +
芯片生成，候选制品的版本和 SHA 必须满足各后端任务；不会只验证首次出现的后端。

## 主动归还已领取的问题

`POST /api/issues/{issue_id}/release`，使用领取者自己的 Bearer token，
`Content-Type: application/json`。请求中的 `lease_id` 取自 claim 响应；
每次新操作使用新的 `request_key`，同一次请求重试保持请求体和 key 一致。

```json
{
  "request_key": "release-F123-001",
  "lease_id": "领取响应中的 lease_id"
}
```

成功返回标准 envelope：

```json
{
  "schema_version": 1,
  "ok": true,
  "data": {"issue_id": "F123", "status": "open"}
}
```

归还会清空领取人、agent 与租约，并记录 `released` 事件。`claimed` 状态退回
`open`，可再次自动或指定领取，原 agent 也可领取其他问题。若已进入验证、回归或
总结阶段，保留阶段、轮次和复测任务；后续领取者可按 issue ID 接手。

未登录返回 401，只读身份返回 403，缺少必填字段返回 400，不存在的问题返回 404。
租约过期、已归还、已被接手或属于其他用户时返回 409 `lease_lost`；
复用同一个 `request_key` 提交不同请求返回 409 `conflict`。
完全相同的请求重试返回首次结果，不重复生成事件，也不影响之后的新领取。

## 归因变更与性能

issue_current 是当前 case/backend/芯片到 issue 的派生关联，独立于验证轮次证据。
上传新执行头及历史归因 apply/rollback 在同一事务内更新受影响关联；不是等下一次上传。
旧 issue 保留历史和人工标签，新签名进入对应 issue；空的旧 issue 不计入 current 列表。
冻结的验证/回归任务不被后台归因变更覆盖。

按执行头、case/backend/芯片、issue/case 建索引。仅处理变化的当前执行；标杆性能结果
变化时更新该 case 同芯片下的目标后端。累计 case 数增量维护，不逐条扫描整个 issue。
生产规模耗时需用一致快照验证。

### Ascend kernel build 尝试身份

torch_npu 的 `Failed to build ascend kernel` 异常会携带本次生成的 `asc_kernel.py` 命令，
其中 runtime 目录、host id、graph hash 和临时路径每次执行都不同。功能签名会将这些尝试
身份归一化为 `RuntimeError: Failed to build ascend kernel`，只保留失败类型。若日志中已有
具体编译诊断（例如 `error: redefinition ...`），该诊断仍优先参与聚类，不会与仅有外层包装
的记录合并。

## 显式重建存量

功能签名移除主类别后，使用保留历史的专用迁移，不能用下方的清空重建替代：

    PYTHONPATH=. python tools/issue_signatures.py DATA --offline
    PYTHONPATH=. python tools/issue_signatures.py DATA --offline --apply

停止服务写入并备份后执行。迁移保留 ID、日志、事件及修复轮次，优先选择已有修复进度的
issue 为合并目标，将未处理副本关闭并记录 duplicate_of，旧签名作为别名继续路由。
含 verifying、regressing 或 summarizing 状态的同错误组整组跳过，不改签名、
用例关联、验证任务或历史执行签名；报告中标记 frozen verification group。
有独立修复进度、终态证据或跨组人工合并的记录列为 deferred，保留其证据与租约；
后续上传使用不含主类别的新签名。迁移支持预览和重复运行。精度、性能签名不受影响。

升级 schema 不自动清理 issue。停止服务写入并创建包含 core/content/stats/secret 的
私有一致备份，在隔离副本执行：

    PYTHONPATH=. python tools/issue_rebuild.py DATA --offline
    PYTHONPATH=. python tools/issue_rebuild.py DATA --offline --apply

默认预览在事务保存点内演练并回滚 issue 变化（Store 初始化仍可能升级 schema）。
apply 全量清理 issues、issue_cases、issue_current、签名别名、事件、轮次、issue 专属
复测任务及其执行关联、issue 范围回归 pin、knowledge_links 的 issue 链接，然后按当前
execution_heads 重建。知识正文及证据、手工复测、全局/feature pin、用户身份、case、
原始执行和日志均保留。知识中的旧 issue ID 属于历史证据。

新 ID 不复用旧 ID，防止旧请求或客户端误操作新问题。重建重置人工标签；不是日常刷新工具。
离线应用失败事务回滚；应用后的完整恢复使用匹配备份，不能覆盖恢复点之后的新上传。

## 开发验证记录

本机合成数据：50,000 条失败执行、2,000 个 issue，20 次首页查询平均约 26 ms；
增加后端和结果条件约 36 ms。数据写入约 9.5 s。这些数字不是线上 SLA，尚未使用
生产完整日志副本验证重建耗时。已有功能、HTTP/OpenAPI、分类刷新/回滚、跨后端验证、
权限和幂等测试；浏览器已验证共享筛选面板和算子类别过滤。

### 问题发现批量复测

总览与问题发现的“数据筛选 → 后端对比”提供“Legacy 精度通过 / MLIR 未通过”
快捷按钮，搜索框也可输入 `tag:ALegacyPassMlirFail`。
条件作用于同一用例、同一构图版本、同一精确芯片型号的当前 execution_heads：
Legacy 的功能与精度均须明确为 pass；MLIR 为未精度通过。
包含所有失败、unsupported、invalid 和精度未知；缺少任一后端记录则为 Unknown。
旧记录曾经通过不作为依据，缺少同芯片 Legacy 精度通过证据时不纳入。

快捷按钮保留其他搜索条件与芯片选择，切换展示后端为 af-mlir，并选中全部结果类别，
避免默认隐藏的失败类别漏选。手动输入搜索条件时仍与当前结果、后端和芯片条件取交集。
关闭按钮仅移除对比搜索条件；后端和结果选择可通过“恢复默认”重置。
过滤结果支持分页、选择全部与批量复测。此筛选用于优先分析 MLIR 失败，
不会将未命中的用例自动归因为公共流程问题，也不会修改 issue 状态。

“选择全部”选择当前搜索及结果、后端、芯片筛选命中的所有用例，包括其他页；
选择结果是点击时的固定用例列表，翻页保留，改变筛选或清空选择后重置。
复测和加入回归集均可使用同一服务端计划。全选只传筛选条件，跨页取消勾选的用例作为排除项提交。

所有可写用户的复测侧栏都支持多选复跑用户及全选，默认选择自己；批次提交人也可以继续添加参与用户。服务端根据参与用户客户端的芯片、后端能力和最近领取量补充队列。requested_by 保留提交人，assigned_user
保存领取用户，不绑定客户端 ID。新客户端使用同一用户身份且匹配后端、芯片时
可领取待执行任务；旧客户端未完成的任务在租约过期后回到同一用户队列。
普通用户可以把任务放入任一活跃管理员或开发者的领取范围；旧批次迁移时自动归属原提交人。
无匹配客户端的任务继续等待，不自动转交其他用户。

结果失败仍完成本次任务，不重新入队。沿用现有租约及有限重领机制。
“我提交的复测”按提交人查询，展示分配用户及数量；批次和轮次详情每页展示 20 项。进度分别统计已处理用例数、已生成任务数和执行结果。

复测目标可选全部四个 NPU 后端：MLIR、Legacy、TritonNPU、EagerNPU，
默认勾选所展示记录中已有的后端。新后端没有历史记录时，沿用该用例已有
NPU 执行记录中的芯片；显式指定芯片优先。CPU 作为参考后端由执行流程处理。

### 无 Autofuse 覆盖的持久化

no_autofuse_coverage 表示真实调度正常返回，但运行探针没有观察到 Autofuse 候选；
已经进入 Autofuse 后发生的异常仍按失败处理。服务器将这类已验证租约的终态回执
记为 done / skip，详情保留 no_autofuse_coverage；验证与回归均采用此规则。
相同环境下复用无覆盖观测也记为 skip。升级将已有的无覆盖 invalid 任务迁移为 skip。

创建复测时默认跳过相同版本、后端、芯片的已知无覆盖目标，并报告跳过数量。
侧栏可勾选强制复测；后续有效复测结果会清除该目标的排除记录。复测记录始终上传并保留在
用例历史中，“是否更新相关用例最新结果”默认选择不更新，此时不刷新当前结果；选择更新后，
复测结果（含无覆盖观测）才替换对应用例、后端和芯片的当前结果。用例详情页显示
这些观测。环境中断等其他 terminal_reason 不建立覆盖排除。

覆盖观测保存在 coverage_observations，包含用例版本、后端、芯片、完整环境、
软件包、探针证据、来源任务和观测时间。覆盖回执为已有用例新增一条
unsupported / no_autofuse_coverage 执行记录，不改写历史失败，不计为功能或精度通过。
提交复测时勾选“更新”的无覆盖结果才更新当前执行头与统计，撤下旧失败的当前问题归属；
验证和回归仍按 skip 结束对应任务。更晚的结果与已更新的用例版本不会被旧回执覆盖。
升级自动补齐历史无覆盖回执的执行记录和当前状态，无需逐个处理问题。
fuzz 新生成的无覆盖用例继续在客户端跳过，不上报新增用例；
只有复测已有用例才提交终态回执。

批次列表单独统计和显示“跳过”，不计入失败或无效。问题验证和回归中的对应用例
结果同步为 skip，轮次沿用现有跳过规则。验证与回归轮次结论显示
“版本 … 通过 N · 失败 N · 无效 N · 无AF融合 N”，其中“无AF融合 N”标红；
该计数仅包含原因是 no_autofuse_coverage 的 Skip，不包含转至其他问题的 Skip。

### 验证完成后的封存与相似问题

问题首次进入回归中、总结中或已关闭（包括 resolved）后，保留封存时间。重新分类和后续执行不再向该问题追加涉及用例，也不改写历史用例的结果、失效标记或计数；当前失败归属仍随执行头更新。验证与回归任务可以回写自身结果。即使回归失败退回领取状态，再次验证和回归也沿用原有集合。

同一错误再次出现时，创建新的问题，记录 similar_to 并设置高级处理标签；后续同类用例聚合到尚未封存的新问题。列表和详情提供原问题跳转，列表优先展示高级问题。新问题保留原问题的候选版本、摘要与代码链接，可领取后直接提交已有候选包验证。原问题不再自动重开。

提交总结完成修复或管理员关闭后，保留领取人、agent 和领取时间，只撤销租约；该 agent 可以继续领取其他问题。升级会依据未被归还、过期或撤回的最后一次领取事件补回历史已完成问题的领取信息，并记录 owner_restored 事件。

修复状态统一展示为：未领取、领取中、验证中、回归中、总结中、已关闭。“已关闭”过滤同时包含 resolved 和 closed。

### 封存后的补充验证 API

继续使用 POST /api/issues/{issue_id}/verify，不增加新路由或详情页按钮。
当前租约持有人携带 lease_id，管理员可省略 lease_id。request_key 必填；重复请求幂等。
验证执行全量当前关联用例，历史关联不参与；不受 verify.max_cases 截断。新轮次保留全量目标，客户端确认候选包版本、SHA、用例版本、后端、芯片及包指纹一致后，服务端在领取数量限制之前批量复用最近的通过结果和已转交其他问题的跳过结果；只将异常或缺少可复用证据的目标交给客户端执行。显式选择异常任务补跑仍实际执行。回归执行全量回归证据用例，保留 case/backend/芯片，每个目标独立检查证据，仅当 pyautofuse.so SHA、用例版本、后端、芯片和执行环境一致且最近结果为 Pass 时复用；其余目标实际执行。
fix_version 与 fix_sha256 每次必须显式提供，补验相同候选包也不例外。换包后未提供 fix_ref 时清空旧引用，避免把旧代码链接归到新包。
客户端仍须上报匹配的版本及 SHA 才能领取和完成任务；仅版本号相同、SHA 不同视为换包。
已有验证或回归正在运行时返回 409。
补充验证通过后仍覆盖全量回归证据集合，可按目标复用符合上述条件的 Pass。失败或无效结果仍退回修复。

### 管理员状态调整

详情页管理员可通过 POST /api/admin/issues/{issue_id}/status 调整状态，必须提供 request_key、expected_status 和 reason。状态已改变时返回 409，防止覆盖其他操作者的进展。

- 未领取：取消未完成任务、将未完成轮次标记为无效、释放领取人和租约。
- 领取中：取消未完成任务和旧租约，保留原领取人；无领取人时归当前管理员。agent 需重新领取获得租约。
- 验证中：使用已有候选包并实际创建验证任务；候选包不存在时拒绝，补验规则与 verify API 一致。
- 回归中：要求最近验证在当前候选包上通过，实际创建回归任务；已有封存回归集合按 case/backend/芯片原样复用。
- 总结中：要求最近轮次通过，已有回归集合须通过回归，或补验已复用通过的回归；不得把运行中或失败轮次手动标为通过。
- 已关闭：取消未完成任务和轮次、撤销租约并封存，保留领取人和 agent，记录关闭原因。

所有调整保留历史轮次、涉及用例、回归用例和已有封存标记；重新打开也不允许自动追加涉及用例。已合并问题不可重新打开，应操作合并目标。开始验证或回归前需恢复被忽略的问题。运行中的验证/回归必须先退回领取中或未领取以显式取消，然后重新开始。

换包后待领取任务不会自动改写目标包。若旧轮次因包不匹配而一直 pending，管理员先将状态退回 claimed 或 open 取消旧轮次，再使用当前客户端上报的版本和 SHA 提交 verify，创建新轮次。旧轮次及结果保留。
客户端在执行前和提交结果前重新读取 graph-autofusion 版本与 pyautofuse.so SHA，并与任务 required 比较（含重启后恢复的领取记录）。检测到变化时报告 environment_changed；服务端终止同轮剩余 pending/leased 任务、撤销租约，并要求重新提交验证。该指纹不覆盖完整 CANN、驱动和固件；运行期间仍须停止换包，避免动态库混用以及两次检测之间的瞬时替换。


### 按环境保存 AF 覆盖观测

无 AF 的复测回执保存为独立覆盖观测，保留任务、环境和探针证据，不修改原始执行状态、精度结果或历史统计。用例详情同时展示历史执行和覆盖观测。

手动复测创建时不按芯片全局排除。客户端领取任务时，仅对同一用例版本、后端、芯片及包指纹复用无 AF 观测；强制复测始终实际执行。问题验证可复用通过和已转交其他问题的结果，不能仅凭无 AF 覆盖观测复用。包指纹包含 CANN 包版本、AF 二进制 SHA256、实际加载的 libaihac_codegen.so SHA256、torch-npu 版本及可选 triton-ascend 版本。只有执行端证据确认 scheduler 完成、零 AF candidate 且环境匹配时才复用；旧客户端或历史观测缺少证据时不排除新任务。

跳过记录在本地落盘后才回执，携带探针事件与编译日志。回执被永久保存，跳过不计为 AF 执行通过。环境变化后自动允许重新复测，相同环境后续有效结果也会使旧跳过观测失效。


验证和回归统一按目标复用历史通过证据，不受 issue 归属或原轮次为验证/回归的限制；匹配用例版本、后端、芯片、候选版本/SHA 和包指纹，并以同条件下最近的终态任务为准，不能越过较新失败复用旧 Pass。复用保留原执行记录关联。转交其他问题的 skip 仅在原 issue 内复用，显式异常补跑仍实际执行。性能问题的验证仍须满足自身的性能比较要求，不跨 issue 复用普通通过结果。

验证结果复用、异常补跑及无 AF 覆盖观测的包指纹统一只包含：CANN 包版本（当前 cann 字段）、pyautofuse.so 与实际加载的 libaihac_codegen.so 完整 SHA256、torch-npu 版本和可选 triton-ascend 版本。Python、Torch 版本、源码/动态库摘要、编译变量、架构及安装实例仅作诊断，不参与包指纹。用例版本、目标后端与芯片仍用于匹配具体任务。


### 等待原环境与取消排队任务

补跑任务固定 retry_environment_key，只有当前环境指纹相同的客户端才能领取。客户端升级（例如
torch_npu 变化）后，领取查询会静默过滤这些任务。平台现在会显示这一状态：

- 客户端每次领取时把当前 execution key、legacy key 和环境写入 clients；在线判定沿用心跳时间，
  没有心跳时退回 last_seen_at。
- GET /api/issues/{id}/rounds/{n}/tasks 对这类任务返回 waiting_environment、environment_clients
  （执行用户的在线客户端及其指纹）和 environment_diff（原观察环境与当前客户端环境的字段差异，
  仅在存在无 AF 融合观察记录时提供）。issue 详情的 rounds 返回 waiting_environment 计数，
  轮次标题显示“等待原环境 N”，任务状态不再显示“待执行”。
- GET /api/issues/{id}/rounds/{n}/tasks 默认保留原有数组响应；传 page（默认 1）和 limit（1–200，
  页面使用 20）时返回 tasks、page、page_size、total 和 total_pages。issue 详情抽屉使用该分页参数，
  避免一次渲染整轮任务。rounds[] 同时返回 task_count；同一 case 覆盖多个后端或芯片时会拆成多个任务。
- GET /api/retests 除手动批次外，还按 issue 轮次返回记录（kind=issue，含 issue_id、round_no、
  round_kind、责任人、执行用户和 waiting_environment）；复测记录页同样显示“等待原环境 N”。
- 平台运维页客户端行显示“环境已变化，N 个任务无法领取”。

POST /api/issues/{issue_id}/rounds/{round_no}/cancel：request_key、round_no、task_ids。仅问题责任人
或管理员可调用，只能取消当前未完成轮次中 pending/leased 的任务。补跑产生的任务会恢复补跑前的
状态、结论、执行关联和执行用户（reverted）；从未执行的任务记为 cancelled。被取消的任务不算通过：
轮次已有失败则结算为 failed，否则结算为 invalid，不会进入总结。操作记录 cancel_tasks 事件，
同一 request_key 重试幂等。复测记录页展开轮次后勾选任务点击“取消选中任务”即可。

### 异常任务补跑权限

所有可执行任务的登录用户均可在当前验证/回归轮次选择异常任务，点击“补跑选中异常（原环境）”。普通用户点击后只由自己的客户端领取选中任务，管理员可指定一个或多个执行用户。分配仅影响选中的异常任务，不改变问题责任人及同轮其他任务的执行用户。保留原候选包、包指纹及具体后端/芯片约束；已通过任务、历史轮次及已关闭/总结中的问题不能补跑。

Agent 可以使用用户自己的 Bearer token 直接调用同一 API：

- GET /api/issues/{issue_id}：读取当前 round_no 和状态。
- GET /api/issues/{issue_id}/rounds/{round_no}/tasks：读取 task_id、status、result、exec_uuid。exec_uuid 为任务关联的目标后端最新执行 UUID，与同条记录的 function_status、fail_stage 等执行状态对应；尚无关联执行时为 null。
- POST /api/issues/{issue_id}/verify：提交选中的异常终态任务 task_ids。

普通用户请求示例（task_ids 是任务 ID，不是 case ID）：

```json
{
  "request_key": "retry-unique-request-id",
  "round_no": 3,
  "task_ids": [12345, 12346]
}
```

管理员指定执行用户时，在同一请求中增加 `"user_ids": ["alice", "bob"]`。省略时分配给调用者；普通用户不能指定其他用户。返回值包含 issue_id、round_no、task_ids、user_ids 和 state=pending。同一用户使用相同 request_key 与请求内容重试会返回原响应。客户端仍需运行并连接平台，且包指纹、后端与芯片匹配，API 接受请求不等于任务已开始执行。

## 疑难问题与手动归属

类型字段 issue_type 是唯一类型依据：F/A/P、MF/MA/MP、HF/HA/HP。H 表示疑难，
没有独立 is_difficult 字段。已有 F/M 配对编号保留；手动创建使用事务内 issue_no 分配编号。

所有登录用户可以使用以下统一 API，页面调用同一接口；旧管理员合并路径兼容转发到相同业务实现。

- GET /api/cases/{case_id}/issue-assignment：issue_ids 为当前关联；没有当前关联时返回
  assignable、dimensions（可标记的 F/A/P 维度）和 reason。最新结果全部通过的 case 不可标记。
- POST /api/cases/{case_id}/issue-assignment：request_key、target_issue_id 或新建参数
  issue_type/title/report，以及可选 reason、expected_issue_ids。疑难新建必须有报告。
  case_id 是内部整数 ID。移动该 case 当前的全部后端/芯片关联，保留执行证据与历史。
  没有当前关联但存在未通过结果的 case 同样允许标记：按后端/芯片取当前未通过的执行头，
  其次取验证/回归轮次中结论为失败的证据；人工归属固定到该后端/芯片的当前执行头，
  同一执行头的刷新不撤销；新执行头若自动归类无法放置（unsupported、invalid 或未全部通过且
  无法判定性能），保留人工归属并跟随到新执行头；新执行头能独立归类（失败聚类出新 issue）
  或全部通过时才释放并自动归类。此时 expected_issue_ids 传空数组。
- POST /api/issues/{id}/merge：request_key、into、可选 reason。仅完整 issue_type 相同可合并。
- GET /api/issues/{id}/report：当前报告 ID 和报告版本，支持 before/limit。
- PUT /api/issues/{id}/report：request_key、content、可选 expected_report_id；新增版本。
- GET /api/cases/{case_id}/issue-history 和 /api/issues/{id}/membership-history：移动记录。
- GET /api/issues/{id}/operations：合并、移动、报告编辑的操作记录，包括空 issue 的合并。

人工归属对对应执行保持有效，同一执行的比较刷新不撤销人工决定；新执行到来时，无 AF 覆盖
（unsupported）等无法自动归类的结果保留人工决定并把关联更新到新执行头（issue 事件记录
manual_membership_kept）；能自动归类的失败或全部通过的执行按现有规则自动归类，并记录
system/automatic 归属变更。操作与逐关联移动记录在同一事务内保存。
补充验证仍执行全量当前关联用例。对同一用例版本、后端和芯片，重新执行后仍失败时沿用该 issue 的人工标记，轮次结果记为跳过，并保留本轮执行证据。已通过的用例记录为通过，环境和基础设施异常照常处理。可在用例行的待转目标旁或轮次任务中修改。关闭源 issue 时应用最终转移决定。

归属单位保留为 case + 后端 + 芯片；自动聚类允许同一 case 在不同环境对应不同 issue。
人工移动将该 case 的全部当前关联统一归入一个目标；后续新执行继续按环境自动归类。
空 issue 保留编号、报告与历史，membership_status=empty；合并源为 merged 并保留 duplicate_of。

合并时无报告则保持空，只有源报告则复制内容为目标新版本，只有目标报告则保留当前版本；
两份报告按目标、来源顺序保留原文，生成新版本并记录 source_report_ids，历史版本不删除。

列表支持 issue_type（逗号分隔）、membership_status=active|empty|merged。
view=full 为兼容默认响应；view=rows 返回本页和 has_next，总数为空；view=count 仅计算总数。
HTTP rows/count 响应携带 data_version，界面只把相同版本的总数绑定到本页。

列表可传 associations=false，先返回主体，再调用
GET /api/issues/associations?ids=F1,HF2 批量获取分类、涉及后端和当前用例数量。
默认 associations=true 保持旧调用方结果不变；批量接口最多接收 100 个 issue ID，
共用同一查询实现、数据版本与有容量上限的响应缓存。
case history 可传 view=rows 跳过完整环境详情解压，默认 full 保持兼容。
issue 详情 view=related 返回关联信息但跳过事件历史；默认 full 保持兼容。
GET /api/issues/{id}/events?limit=20&before={event_id} 用于按需分页查看事件。

人工移动和同类型合并可显式修改封存 issue 的当前关联；封存限制仍用于自动归类。
合并撤销源 issue 的领取租约、取消其未完成任务，保留历史；目标状态、领取和已有任务不变。
目标原有验证/回归轮次仍表示当时选定的用例范围，不代表新增用例已通过验证。

### 2026-12-04 验证与回归跨问题复用

移除历史通过证据的同 issue 限制，验证和回归使用同一目标匹配规则，并复制原执行记录关联。新增目标匹配索引（schema 59）。本地平台全量 854 项通过，随后新增的较新跨问题失败阻断和性能验证边界用例亦通过；复用与异常补跑定向测试 61 项通过。MLIR 加载项目环境，在隔离源码与 SQLite 3.50.4 下运行相关测试：初轮 200 项通过、8 项因缺少 tools/httpx 失败，补齐隔离测试依赖后该 8 项重跑通过；最终复用测试单独 39 项通过。此次为服务端调度逻辑调整，未新增 NPU kernel 执行。

已部署到 afx 当前服务环境，保留 systemd override，schema 59 与目标匹配索引确认生效，healthz 正常、页面 HTTP 200。旧代码与服务配置保存在服务端私有目录 /srv/afx-platform/private/cross-issue-reuse-20261204；修改前生成的一致完整备份归档为 afx-platform-20261204T152724+0800.tar，按现有备份服务传送至 oracle4。未改动用户、token、客户端准入或已有任务记录。

部署后在 afx 私有隔离测试目录直接导入服务正在使用的已安装代码，复用、异常补跑和历史通过基线联合测试 90 项通过；公网 healthz 与首页检查正常。完整备份已由备份服务确认成功传送到 oracle4。
