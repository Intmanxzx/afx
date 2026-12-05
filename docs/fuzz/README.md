# Fuzz 工作负载

- [执行架构](architecture.md)：生成、调度、比较、存储及统计。
- [A/B 新版构图](ab-generator-development.md)：本地入口、seed 回放约定，以及 975 项逐 op 验证的范围和限制。
- [ATen 算子目录](aten_op_list.md)：全量 ATen overload、生成器支持状态及 dtype 参考。
- [ATen CSV 初筛](aten_op_list.csv)：可手动填写支持计划，附 Inductor/LLM/推荐模型范围建议；[筛选口径与统计](aten_op_screening.md)。

公共客户端配置、升级、服务端和运维文档见[平台文档索引](../README.md)。
# 复跑诊断产物

开启 `--dump` 后，staged replay 和复测的产物统一保存在：

```text
<client-home>/debug/<replay-id>-YYYYMMDD-HHmmss/
  manifest.json
  <seed>/
    inputs/<case-id>/
    cpu/attempt-<attempt-id>/
    af-mlir/attempt-<attempt-id>/
    af-legacy/attempt-<attempt-id>/
```

时间为北京时间（UTC+8），精确到秒，在入队时确定。相同批次的多个 seed 共用
一个目录，重试沿用批次目录并使用新的 attempt 子目录。`inputs` 保留共享输入
和参考输出；后端目录保存实际生成的编译 dump、阶段日志、`result.json` 和可用的
`outputs.npz`。`manifest.json` 记录 seed、task ID、attempt ID 和后端目录的关联。
不增加目录参数。未开启 `--dump` 时继续清理临时产物。

## 本地诊断结果

复跑进入 client 共享复测队列，即使指定独立结果数据库，也复用同一个设备调度器：

```bash
afx replay <seed> --database /absolute/diagnostic/results.sqlite --no-upload --dump
```

`--database` 指定独立结果库并始终保存结果，不需要再加 `--save`。结果、生命周期和 case 阶段记录
写入指定数据库；普通 fuzz 结果继续写入原来的数据库。`--no-upload` 随执行结果
持久化，自动同步和显式同步均跳过这些记录。返回队列、task／attempt ID 和结果库位置。

daemon 自动启动并执行复测，无需活动 fuzz run，不提供独立执行回退。
