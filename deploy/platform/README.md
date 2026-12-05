# 平台服务端备份

备份放在另一台机器上；本机只在系统盘上临时生成归档，上传后立即删除；失败退出也清理本次临时目录。脚本通过 flock 避免并发运行。

| 内容 | 是否备份 | 说明 |
|---|---|---|
| core.db | 每天北京时间 06:00 | 用户、用例、执行记录、问题、知识，最重要 |
| content.db | 每天 | 日志与用例构图描述，只追加 |
| client-access.json、显式指定的部署配置 | 每次 | 准入策略、服务单元和备份配置 |
| secret.key | 每次 | token 校验密钥，丢失后所有 token 失效 |
| stats.db | 不备份 | 启动时自动从 core.db 重建 |

快照使用 SQLite 在线备份接口，服务运行中也能得到一致副本；core 先于 content 快照，保证 core 引用的内容都在。归档文件名和 manifest 的 created_at 使用北京时间并带 `+0800`。归档完成后直接通过 scp 上传到 oracle4:/opt/afx，不再解压或执行 integrity_check。创建归档时保留流式 SHA-256，供手动恢复时使用。仅备份 core/content 数据库、密钥和配置；不备份 stats.db、缓存、日志目录、安装包与部署环境。默认使用 gzip level 1 的快速压缩，适合 4C4G 服务器；在 `/etc/afx-platform/backup.env` 设置 `BACKUP_COMPRESSION_LEVEL=6` 可换取更小归档，但会增加 CPU 时间。

## 安装

1. 远端机器建目录（如 `/opt/afx`），为本机生成专用 SSH 密钥并加入远端 `authorized_keys`。
2. 复制 `backup.sh` 到 `/opt/afx-platform/deploy/`，按 `backup.env.example` 写 `/etc/afx-platform/backup.env`（0600）。
   创建 `/var/tmp/afx-platform-backup` 并赋予服务用户写权限。脚本需要 `flock`、`ssh`、`scp`。`BACKUP_CONFIG_FILES` 用冒号分隔配置路径，文件名必须唯一；客户端准入配置自动包含。
3. 安装 `afx-platform-backup@.service` 和每日完整备份 timer，`User=` 改为运行服务端的用户：

```bash
sudo systemctl disable --now afx-platform-backup-core.timer  # 如曾启用旧定时器
sudo systemctl enable --now afx-platform-backup-full.timer
```

4. 手动跑一次确认：

```bash
sudo systemctl start afx-platform-backup@full.service && journalctl -u afx-platform-backup@full.service -n 20
```

默认只启用每日完整备份，显式指定 Asia/Shanghai 时区，无随机延迟。远端保留：手动 core 归档 7 天、完整归档 2 天（`BACKUP_KEEP_*` 可调）。按 300 万执行记录估算，完整归档约 2～3 GB，远端预留 50 GB 左右即可。

当前生产部署（2026-12-01）：服务主机 `afx`，数据目录 `/srv/afx-platform/data`，独立备份工具在 `/srv/afx-platform/backup-tool`，配置在 `/etc/afx-platform/backup.env`。每日 timer 上传到 `oracle4:/opt/afx`，临时目录为 `/var/tmp/afx-platform-backup`。

## 恢复

恢复后将额外配置文件（service、timer、backup.env）放回对应的 systemd 与配置目录。

只能恢复到空目录，恢复前先停服务：

```bash
afx server --data /data/afx-platform.new restore afx-platform-20261117T113000+0800.tar
```

用较新的 core 归档恢复时，用最近一次完整归档补 content：

```bash
afx server --data /data/afx-platform.new restore afx-platform-20261117T153000+0800-core.tar --content-from afx-platform-20261117T113000+0800.tar
```

两次快照之间新增的日志无法找回，执行详情会标记 `log_missing`，不会伪造内容。stats.db 在服务启动时自动重建。

## 可选手动验证

如需单独检查，可手动执行（定时备份不执行）：

```bash
afx server --data /tmp/unused verify-backup /opt/afx/afx-platform-最新.tar
```

## 服务端安装与升级

```bash
bash deploy/platform/install_server.sh --wheel autofusex-0.2.0-py3-none-any.whl --root /home/ubuntu/afx-platform --port 8100
```

- 每个 wheel 安装到独立 venv（`ROOT/deployments/platform-<摘要>`）。脚本先用新代码打开（并迁移）数据目录做启动检查，再写 systemd 单元 `afx-platform`（只读系统、仅 `ROOT/data` 可写、内存上限 600M），重启服务，检查 `/healthz`，并核对 systemd 实际生效的 `ExecStart` 指向本次 venv、`/healthz` 返回的版本等于 wheel 版本。核对失败会恢复部署前的单元文件并退出 1；通过后把版本、wheel 哈希、venv 和时间写入 `ROOT/CURRENT`。
- 服务单元不允许有 systemd drop-in。drop-in 可以覆盖脚本写入的 `ExecStart`，让服务在“部署成功”后继续运行旧版本，所以脚本发现 drop-in 会拒绝部署并列出它们。内存上限和只读进程数用 `--memory-max`、`--read-processes` 传入，不要用 drop-in 调整。生产主机 `afx` 的固定参数：`--memory-max 3200M --read-processes 3`。
- `ROOT/bin/afx` 指向当前版本。用户与 token 离线发放：

```bash
ROOT/bin/afx server --data ROOT/data user add alice --role developer
ROOT/bin/afx server --data ROOT/data token issue alice   # one token per user; reissuing revokes the old one
ROOT/bin/afx server --data ROOT/data token list
ROOT/bin/afx server --data ROOT/data token revoke afx_XXXXXXXX
```

- Caddy 等 TLS 代理把站点反代到 `127.0.0.1:8100`。服务会在响应前读完请求体，以防代理复用连接时残留的请求体污染下一个请求。

## 客户端（NPU 机器）

普通客户端在已加载 NPU 运行环境的 shell 中执行：

```bash
python -m pip install 'autofusex[execution]'
afx init --token YOUR_TOKEN
afx start
afx status
```

默认连接 `https://autofuse.online`，可在初始化时用 `--endpoint URL` 修改。daemon 自动同步配置、发送心跳并上传启用上传的任务结果。日常配置、设备选择和版本更新见[客户端配置与重放](../../docs/client/configuration.md)。

### 独立上传进程

以下流程仅用于 `afx fuzz` 直接调试并单独上传结果的场景。

客户端只读取 `afx fuzz run --save` / `afx fuzz replay --save` 写出的本地结果库，上传进度保存在旁边独立的 `platform-sync.sqlite` 中，不与旧版同步状态共用。

```bash
afx fuzz run --save --backend af-mlir --backend af-legacy --device npu:0 --device npu:1   # 不带 --count 即为持续运行
afx retest run --endpoint https://autofuse.online --token-file client.token \
  --results $AUTOFUSEX_HOME/results/results.sqlite --device npu:1
```

- `run`：持续上传，每 60 秒发送一次心跳（携带计数），使用 `afx retest run` 时还会领取复测任务（问题验证、回归和手动复测），通过 `afx fuzz replay` 执行后上传并回执结果。
- `once`：上传一次并发送心跳；`status`：查看上传游标，以及可用于验证的已安装包（graph-autofusion Version 与 `pyautofuse.so` 的 SHA256）。
- 管理员在“平台运维”页点击一键更新后，客户端在下一次心跳时 `pip install autofusex==版本` 并重启自身进程；正在进行的 fuzz 任务需另行重启。
- 已知限制：当前执行引擎不支持严格的 NPU kernel 计时（replay `--perf` 会报 `strict NPU measurement requires a device lease; not implemented yet`），因此 Kernel 对比与能力画像暂时只能使用其他来源的 kernel 数据。

## 4 核 4G 服务端配置

安装服务时可指定 --read-processes 3 --memory-max 2G。API 主进程仍独占写入协调、鉴权和限流，三个子进程仅执行总览缓存未命中的只读查询，不创建或迁移数据库，也不读取 token 密钥。CLI 对应 afx server --data DIR serve --read-processes 3；默认 0，维持单进程运行方式。

总览使用进程内 32MiB / 128 条 LRU 缓存，缓存已经编码的响应；相同版本、相同查询的并发请求共享一次计算。缓存键包含 ingest_seq、统计 applied_seq、性能阈值 revision 和完整筛选条件。子进程若观察到较新的快照，当前请求改用自身原始快照计算，避免版本与内容错配。

用例列表和历史页的错误摘要按原始 detail/log 内容 ID 和 fallback 文本缓存，最多 8192 条 / 8MiB；缺失的备份日志不会缓存，补齐后可重新读取。缓存不修改原始上传，不缓存鉴权或问题状态。重启后首次请求仍需实际计算。

2026-11-25 在 afx 的一致数据副本上，新旧接口 JSON 对照一致。两条 AF 总览热请求中位值 98.45ms → 6.26ms，50 用例列表 167.12ms → 25.56ms；4 并发分别从 821.52ms → 14.38ms、847.96ms → 184.29ms。三个只读进程处理 6 个不同冷总览请求的总耗时 345ms → 148ms。扩大 SQLite cache 或开启 mmap 的收益不稳定，保持 32MiB 连接缓存和 mmap=0。结果为本机回环的小规模对照，不含公网与浏览器渲染耗时。

本次已部署到 afx，命令参数 --read-processes 3，systemd MemoryMax=2G，保留原 v12 部署和配置便于回退。平台测试 342 passed；生产回环总览热请求 8–10ms、列表 20–23ms，4 并发总览 12–16ms。公开详情与优化前一致，总览计数及对当前数据库的精确查询校验通过，身份密钥和客户端准入配置保持一致。完整备份、最终停写快照、对照结果与三库 quick_check 报告保存在服务端 /srv/afx-platform/private/read-performance-20261125。
