# 客户端配置与重放

## 快速开始

在 NPU 机器的当前 shell 中加载匹配的 PyTorch、torch_npu、CANN 和 Autofuse 环境，然后执行：

```bash
python -m pip install 'autofusex[execution]'
afx init
afx start
```

`init` 只需一次；`start` 自动启动 daemon 并登记当前 Python 环境，无需手工编写 trust 或 environment 文件。初始化不会安装 Torch/CANN，也不代表已通过完整 NPU 执行验证。默认持续生成、使用全部可见 NPU、自动计算资源并保存结果，性能测量关闭。

日常控制：

    afx status
    afx stop
    afx start

更换运行环境或安装包后，加载相应环境并执行 `afx restart`，同时重启 daemon 与执行进程。

## 接入平台与设备选择

带 token 初始化使用平台配置：

    afx init --token YOUR_TOKEN --endpoint https://autofuse.online
    afx start

token 由管理员发放，`--endpoint` 默认就是上述地址，可以省略。带 token 时 daemon 自动发送心跳、同步配置，并按 `results.upload` 上传结果，无需另起上传进程。平台默认任务启用保存与上传，个人或管理员配置可覆盖这些选项。

分阶段执行以同一次 Case 为上传就绪边界：所有目标后端、追加的参考后端及调度事实保存完成后才上传。不同 Case 独立就绪，仍使用批量上传；未就绪 Case 留待后续补传并计入待上传量，不阻塞已就绪 Case，也不作为已交付数据清理。

托管模式的设备和其他任务参数以平台拉取的配置为准。修改个人配置后，从页面触发 restart，客户端会停止旧任务，再按新配置启动；无需另行 stop/start。本地模式可以在首次初始化时使用 `--device npu:0`，多卡可重复指定，后续通过 `afx config edit` 修改任务配置。以上初始化方式按需选一个；已初始化的目录再次 `init` 会报错，不会覆盖身份或切换模式。

不带 token 的客户端不进行心跳、配置同步或结果上传。配置和结果位于客户端数据目录。测试请始终指定独立的 --data-dir；此选项不会修改全局默认目录指针。

## 配置与数据目录

```bash
afx config show
afx config edit task.yaml
```

`config edit` 读取已有 JSON/YAML 任务文件，不会打开编辑器。任务规格见[进阶命令](advanced.md)。本地模式写入本机配置，须设置 `results.upload: false`；带 token 时保存平台个人配置。

平台配置接口：GET/POST /api/config/me；管理员默认配置 GET/POST /api/config/default。POST 的 config 为 null 表示恢复继承。个人配置为完整快照；没有个人配置时继承管理员默认配置。配置页面位于客户端管理页面。保存配置在下次 start 生效，运行中任务继续使用原快照。带 token 时 `afx config reset` 清除个人配置；本地 `reset` 恢复默认任务配置并关闭上传。

数据目录可用 `AUTOFUSEX_HOME` 或命令末尾的 `--data-dir DIR` 指定，以 `init` 返回的 `home` 为准。指定独立目录时，每条命令都需保持一致，例如 `afx init --data-dir /path/to/afx-client`、`afx start --data-dir /path/to/afx-client`。托管任务结果分别保存在 `runs/RUN_ID/results.sqlite`，可用 `afx task list`、`afx task results RUN_ID` 查询。

自动资源策略由客户端根据设备数量、有效 CPU 和内存计算：优先以每张 NPU 4 个 workers 为目标，CPU 或内存不足时下调；再为每个 worker 分配编译线程（上限 8），总编译线程数不超过有效 CPU 数。例如两张卡、32 个有效 CPU 且内存预算充足时，选择 8 workers × 4 threads。auto 模式下，停止、升级后启动新运行会重新计算；恢复已有运行则沿用该运行冻结的预算。手动策略使用任务配置中的 workers、compile_threads 和 memory_budget。普通任务与复测不创建或校验 trust.json，也不受旧设备、资源授权限制；运行时仍检查资源可用性并使用设备锁。本地模式关闭上传，带 token 时以上述平台配置为准。

## Replay

    afx replay SEED [SEED ...]

只复测显式指定的一个或多个 E/F seed，不扫描本地历史，不要求本地已有结果。默认使用 client 当前配置，可重复指定 --backend 选择多个后端。

整批 seed × 后端一次进入 <client-home>/retest/shared/tasks.sqlite，类别为 retest，按客户端复测优先级调度（默认 50）。由 client 的复测执行器和共享 worker 池统一管理，不依赖活动 fuzz run。daemon 未运行时自动启动。

~~~sh
afx replay SEED1 SEED2 --backend af-mlir --backend af-legacy --wait
afx replay SEED1 SEED2 --database /absolute/diagnostic/results.sqlite --no-upload --dump
afx replay --request-id REQUEST_ID --wait
~~~

返回 request_id、task_ids、attempt_ids、任务状态、结果库和 dump 目录。--wait 等待整批调度结束，--timeout 指定等待秒数（默认 120）；超时不取消任务。completed 表示调度完成，实际通过与否须查看结果。

结果始终保存为新的 attempt，默认写入共享复测结果库。--database 只改变结果位置；--no-upload 持久化禁止上传，不改变调度路径。本地模式始终不上传；托管模式按 results.upload 配置上传，由 client 负责同步。--dump 每次显式开启。旧 fuzz replay 子命令已移除。

## 更新

客户端从调用 `afx` 的 Python 环境启动。`afx update VERSION` 或管理员下发目标版本后，daemon 排空任务并缓存目标版与回退版 wheel，由 supervisor 在同一 Python 环境安装、重启和验证；失败则使用缓存回退。心跳、配置同步及任务管理由当前 daemon 执行，不依赖独立 platform agent 或活动版本指针。

更新保留身份、配置、结果与队列。完整流程、稳定 supervisor 边界及旧安装接入方式见[客户端安装与升级](upgrade.md)。

## 配置查看、校验与导出

所有 config 命令操作同一种任务配置，不再提供独立的 policy 命令。

- afx config（或 config show）：返回 config 和 source。本地读取任务配置，托管模式读取平台配置。
- afx config edit FILE：应用 JSON/YAML 任务配置，支持 - 从 stdin 读取。
- afx config validate FILE：按 edit 的规则校验，不提交修改。
- afx config reset：本地恢复默认并关闭上传；托管模式恢复平台继承配置。
- afx config export：stdout 输出纯任务 JSON，可保存后交给 edit 或 validate。

本机资源约束由客户端维护，任务执行和高级安装仍须通过资源准入。

## 固定用例与整网任务

导入只登记源码并计算版本，不执行脚本：

    afx case import ./case.py
    afx case import ./model-package --script model.py --entry create_case --workload model
    afx case list
    afx case inspect CASE_KEY
    afx case run CASE_KEY --device npu:0
    afx case run CASE_KEY --submit

CASE_KEY 使用导入输出的 I: 或 M: 标识。默认执行本地登记版本；--submit 提交已配置的中心，由客户端领取执行。--upload 将本地执行的结果同步到中心。已有任务占用时，中心任务排队等待，不抢占正在运行的任务。

脚本参数用 --script-arg 逐项传入；以短横线开头的参数可写为 --script-arg=--batch-size。--fullgraph、--dynamic、--with-cpu、--rtol 和 --atol 控制对应执行选项。工厂入口模型未指定 fullgraph/dynamic 时保留工厂定义。执行规格和结果保存在 runs/RUN_ID；中心“导入与整网”页面提供版本复测与报告下载。

本地包最大 256 MiB；中心可传输源码包当前限制为 512 KiB。报告上传支持不超过 1 MiB 的 HTML、JSON、TXT、CSV、SVG 文件，大型张量产物保留在执行机器。

## 手动开启编译调试 dump

Fuzz 默认关闭 Torch 编译诊断和 Autofuse 编译 debug dump。需要排查编译问题时，给本次启动或重放增加 --dump：

~~~sh
afx start --dump
afx restart --dump
afx replay SEED --dump
~~~

--dump 只覆盖本次任务，不会修改服务端或本地保存的配置。已有任务正在运行时，start 不会切换 dump 模式；使用 restart --dump 启动开启 dump 的新任务。恢复默认关闭可用 afx restart（任务配置未显式开启 dump 时）。已有保存的 campaign 通过 --continue 或升级恢复时沿用其记录的模式。

需要把开关保存在任务规格中，可通过 afx config edit FILE 设置 execution.dump: true；缺省为 false。服务端下发的任务配置和本地任务规格遵守同一字段，修改任务规格在下次启动生效。显式 --dump 优先开启，afx replay 每次须显式传入 --dump，不继承历史任务的 dump 开关。

调试文件保存在客户端数据目录 debug/autofuse_compile/worker-*，受自动清理策略管理。--dump 与 --save（保存结果数据库）独立，关闭 dump 仍保留正常任务日志和已启用保存的执行结果。继承环境中的 TORCH_COMPILE_DEBUG、编译 debug_dir/codegen_compile_debug 和图 dump 环境项由本次开关统一控制。

临时运行也支持 afx fuzz run --dump 和 afx replay SEED --dump；进阶命令列表见[进阶命令](advanced.md)。本开关用于 Fuzz 调试输出，模型分析命令生成报告所需的图和张量采集按模型分析流程执行。

## 自动清理客户端目录

服务端“测试任务配置 → 客户端自动清理”可分别设置 Debug 和 Runs 保留天数。个人配置覆盖管理员默认配置；没有个人配置时继承管理员默认值。两项默认均为 2 天，设为 0 仅关闭对应的常规清理，可选范围为 0～3650 天。本地结果另有不可关闭的七天硬过期策略，不受 runs_days=0 或更长常规保留期影响。任务配置对应字段为 cleanup.debug_days 和 cleanup.runs_days。 case 日志（cases/<seed>/<本轮 case ID>/）同样使用 cleanup.debug_days，默认保留 2 天；按目录内最近修改时间判断过期，正在写入的 case 通过文件锁保护，worker 退出后自动释放锁。

客户端 daemon 启动后在独立后台线程检查，此后每小时执行一次。服务端配置同步后最多约 10 秒触发一次新检查，无需重启测试任务；离线时沿用本地最近配置，本地缺省值也是 2 天。daemon 未运行时不会自动清理。

Debug 目录按 worker 隔离并持有使用锁，仍运行的 worker 即使其父进程退出也会受到保护。停止使用的 worker 目录内全部文件超过保留期后才删除。旧版没有使用锁的 dump 在客户端任务或独立调度器仍占用队列时保留。清理不跟随符号链接。

常规 Runs 清理只清理 completed、failed、stopped、cancelled 且结束时间超过保留期的目录；旧版本没有结束时间的任务从首次观察到已结束时开始计时。运行、暂停、待恢复、升级引用、未交付复测和未完成上传的任务均保留。上传游标尚未追上结果，或存在映射/服务端拒绝记录时跳过清理。环境不支持而被明确过滤的记录视为已处理。

清理删除 runs 下的结果数据库、日志和产物，保留 manager.sqlite 中的任务规格、结束摘要、结果条数及 cleanup 标记。清理后无法从该本地目录查看报告，定向 replay 不依赖该目录的历史结果；显式使用 task replay --from-run 仍可读取保留的任务规格；已上传的中心数据仍可查询。afx daemon status --json 可查看最近检查的时间、策略、删除数量、回收字节和错误类别，afx task list/inspect 可查询历史摘要。超过七天的本地结果即使尚未上传也会分批删除；这不代表服务端已接收数据。普通 results/results.sqlite 和 runs 内结果按 attempts.created_at 判断年龄，删除前保留 rowid 高水位，避免上传游标跳过后续新记录。rejected 和 sent_windows 的过期上传状态也分批清理，固定 progress 上传游标保留。

七天硬过期只访问客户端固定目录，不清理服务端数据、配置或安装身份。正常长跑任务不会因运行超过七天被停止。活跃 managed/queue 所有权锁会延后结果清理；释放锁后继续执行。整 run 目录还要求任务已结束超过七天、结果库已清空、其他输出未在七天内更新。缺失可靠时间、未知数据库扩展（包括当前未支持的物化报表缓存）或超出目录检查预算时保留并报告。批次未完成或锁冲突约 30 秒重试；这是安全约束下的分批过期，不保证第七天瞬间物理回收。SQLite 删除后复用空闲页，不自动 VACUUM。Debug 和 case 日志仍使用上述常规策略，本次没有把它们改为七天硬过期。

本功能需要支持 cleanup-v1 的新版客户端；0.3.0 客户端继续收到兼容的任务配置，不会自动执行清理。编译调试 dump 默认关闭，按上面的 --dump 说明手动开启。
## 平台执行开关

运维页面每个客户端的操作按钮分两列排列：左列上下是 `停fuzz / 启fuzz`、`停复测 / 启复测`，右列上下是 `升级`、`删除`（删除仅对离线客户端显示）。两个执行开关独立，停止 Fuzz 后仍可领取复测；没有复测用例时保持在线等待。按钮按已下发的目标切换文字，等待客户端回执时显示提示。停止复测会取消已领取任务的本地执行，停止 Fuzz 会让当前执行收尾。升级仍需先停止全部执行。

独立开关需要 0.7.10 或更新客户端；旧版客户端显示升级提示。复测使用已登记执行环境和平台配置中的设备，无运行中的 Fuzz 时建立有限复测队列，不启动随机生成。


### 启动时同步配置

托管客户端每次新建执行器（含停止后启动、升级恢复和复测执行器重新启动）先请求服务器最新配置。请求失败时本次启动失败，不使用本地旧配置继续启动。已运行时重复 start 不改变当前执行器。

自动资源在本次启动重新探测和规划。旧队列保存的 worker、编译线程和内存预算不能覆盖本次计划；worker 回收次数、设备选择和执行超时使用当前配置。队列资源文件是本次执行记录，不是下次托管启动的配置来源。已领取任务的用例、后端、评估条件、身份和完成记录保持不变。纯本地模式继续使用本地配置。
