# test-dev 失败用例自动 Agent 分析与聚类

本文描述当前本地实现：test-dev 批跑失败后自动使用 CLI Agent + Skill 逐例分析，整批分析结束后由聚类 Agent 直接生成聚类操作，平台保存聚类并由独立模块生成 Issue。

> 当前仅覆盖 test-dev 的批跑/复跑。fuzz 等持续工作负载仍使用原执行与聚类路径。功能是否已在生产环境启用以实际部署版本为准。

## 1. 调用链

```text
test-dev 失败结果入库
  → 同事务创建 agent_analysis_tasks
  → daemon 启动并监护 agent_worker
  → Worker 上报 Agent/模型/Skill 能力
  → Worker claim 单用例分析任务
  → CLI 适配器通过 Popen 启动独立 Agent 子进程
  → Worker 上传 finding
  → 原批跑及全部失败用例分析到达终态
  → 平台创建批级 agent_cluster_tasks
  → Worker 通过 CLI 启动聚类 Agent
  → 平台校验并保存 create/assign/merge/split/needs_review 操作
  → Issue 生成模块按 cluster_id 幂等创建或关联 Issue
```

test-dev 的执行事实会立即写入 `executions`，但不会在此时调用旧问题聚类。只有 Agent 聚类结果提交成功后才生成 Issue。问题认领、修复、verify、回归和总结仍由独立问题处理流程负责。

## 2. 配置 CLI Agent

Agent Worker 与 CLI 安装在同一台客户端机器上。默认配置文件为 `~/.local/share/autofusex/agent.json`：

```json
{
  "provider": "cannbot",
  "command": ["cannbot"],
  "model": "实际模型名称",
  "timeout_seconds": 300,
  "probe_interval_seconds": 300,
  "probe_retry_seconds": 60,
  "probe_timeout_seconds": 60
}
```

- `provider` 支持 `cannbot`、`codex` 和 `opencode`。
- `command` 是 argv 前缀；可写绝对路径，也可带固定参数。
- 也可使用 `AUTOFUSEX_AGENT_CLI`、`AUTOFUSEX_AGENT_COMMAND`、`AUTOFUSEX_AGENT_MODEL`、`AUTOFUSEX_AGENT_TIMEOUT`、`AUTOFUSEX_AGENT_PROBE_INTERVAL`、`AUTOFUSEX_AGENT_PROBE_RETRY` 和 `AUTOFUSEX_AGENT_PROBE_TIMEOUT`。
- 模型登录态或凭证只从本机 CLI 配置和安全环境读取，不上传平台。
- Worker 启动时立即探测模型，之后在后台按 `probe_interval_seconds`（默认 300 秒）定时探测；失败后按 `probe_retry_seconds`（默认 60 秒）重试。单次探测使用独立超时（默认 60 秒），不阻塞任务轮询。
- 探测成功后刷新 `model.checked_at`；失败会立即把 `model.available` 置为 false 并上报，暂停领取新任务。平台按探测周期的两倍加宽限判断过期，避免旧能力快照被无限使用。
- 环境管理“Agent 状态”悬浮详情显示上次探测时间、探测周期、模型、Agent 版本和 Skill 列表。

配置完成后重启客户端：

```bash
afx restart
afx status
```

daemon 会启动并监护 `autofusex.client.agent_worker`。环境管理页面显示 Agent、模型和 Skill 能力；没有 CLI 或模型不可用时不会派发分析任务。

## 3. Skill 与任务目录

wheel 内置两个版本化 Skill：

- `afx-failure-analysis`：分析一个失败 case，输出 finding；问题维度支持 `function / accuracy / performance / case_issue`。
- `afx-failure-clustering`：读取本批可聚类 finding 和已有聚类卡片，输出聚类操作。

平台不校验 Agent 版本、Skill 版本、SHA-256 或维度列表；只要客户端已上报 Agent 已安装且就绪、模型可用且探测未过期即可领取任务。任务中仍记录创建时的 Skill 元数据用于追踪。每个 attempt 使用独立目录：

```text
~/.local/share/autofusex/agent-runs/
  analysis-<task-id>/attempt-<n>/
    agent.log
    run.json
    finding.json
  cluster-<task-id>/attempt-<n>/
    agent.log
    run.json
    cluster.json
```

CLI 使用 argv 数组和独立进程组启动。环境变量采用白名单，默认禁止 bash、编辑、写文件、联网和外部目录访问。取消、租约失效或超时不会得到伪造结果；失败任务按 `retryable` 和 attempt 最多重试三次。

## 4. 平台回执

主要客户端接口：

| 接口 | 用途 |
|---|---|
| `POST /api/client/agent-analysis/tasks/claim` | 能力校验并领取单用例分析任务 |
| `POST /api/client/agent-analysis/tasks/{task_id}/events` | 上报进度并续租 |
| `POST /api/client/agent-analysis/tasks/{task_id}/complete` | 提交 finding、证据不足或失败结果 |
| `POST /api/client/agent-cluster/tasks/claim` | 整批分析结束后领取聚类任务 |
| `POST /api/client/agent-cluster/tasks/{task_id}/events` | 聚类进度与续租 |
| `POST /api/client/agent-cluster/tasks/{task_id}/complete` | 提交聚类操作和 base_cluster_revision |

完成请求携带 `lease_id + attempt + request_key`。平台验证任务所有权、case/exec 身份、Schema、证据引用和聚类版本；相同请求重试返回原回执，旧租约或旧聚类版本返回冲突。

分析 Agent 的证据明确指向用例自身时可将 finding 的 `dimension` 判定为 `case_issue`；平台回写失败类型为“用例问题”，同步运行统计、环境统计和主线记录。`case_issue` 与功能、精度、性能一样进入聚类和自动 Issue 生成，问题编号前缀为 `C`，并在问题处理列表中展示和筛选，便于后续交给测试修改用例。

## 5. 聚类与 Issue 边界

聚类 Agent 根据共同根因机制直接决定：

- `create_new`：新建聚类。
- `assign_existing`：归入已有聚类。
- `merge`：合并同根因聚类。
- `split`：拆分包含不同根因的聚类。
- `needs_review`：证据不足或结论冲突时保留待复核结果，不自动生成正式 Issue。

平台不使用旧失败签名重新分组。一次成功聚类必须覆盖本批全部有效 finding，遗漏或重复归属会整体拒绝。

聚类保存后，Issue 生成模块为有效聚类创建或关联 Issue，并写入现有 `issues`、`issue_cases` 和 `issue_current`。同一 cluster 不重复创建 Issue；后续问题处理只消费该结果。

## 6. 页面与验证

批跑详情展示分析状态、有效 finding 数、聚类数和 Issue ID；“查看 Agent 分析”抽屉展示 finding、聚类成员和聚类理由。

相关测试：

```bash
python -m pytest -q \
  tests/test_agent_worker.py \
  tests/platform/test_agent_analysis.py \
  tests/platform/test_testdev.py
```

测试覆盖真实 CLI 子进程启动/超时、能力拒绝、逐例回传、批级聚类触发、Issue 生成、幂等回执、失败重试和旧租约拒绝。
