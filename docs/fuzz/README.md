# Fuzz 工作负载

- [执行架构](architecture.md)：生成、调度、比较、存储及统计。
- [A/B 新版构图](ab-generator-development.md)：本地入口、seed 回放约定，以及 975 项逐 op 验证的范围和限制。
- [ATen 算子目录](aten_op_list.md)：全量 ATen overload、生成器支持状态及 dtype 参考。
- [ATen CSV 初筛](aten_op_list.csv)：可手动填写支持计划，附 Inductor/LLM/推荐模型范围建议；[筛选口径与统计](aten_op_screening.md)。

公共客户端配置、升级、服务端和运维文档见[平台文档索引](../README.md)。

## A/B：本地构图与 seed 回放

在两个仓库的 `codex/nnsmith-parameter-generators` 分支上运行，确保当前 Python 实际导入的是该分支的 nnsmith。旧 E/F 的生成和回放入口不变。下面只用本机 CPU，不提交平台任务。

```bash
seed=$(afx fuzz ab seed --dynamic --random-seed 7 --targets aten.sum.dim_IntList \
  --sampling '{"max_nodes":1,"dim_min":2,"dim_max":8,"max_elem_per_tensor":512}' \
  --distributions '{"axes_sign":{"kind":"categorical","weights":[0,1,0]},"keepdim":{"kind":"boundary_weighted","boundary_probability":0.8}}')
afx fuzz ab inspect "$seed"
afx fuzz ab replay "$seed"
```

这里 `axes_sign` 的三个候选依次是正轴、负轴和混合轴；示例固定使用负轴，具体轴仍由 seed 抽样。默认配置下，`--dynamic` 生成 `B` 加 26 位大写 Base36 的 27 字符 seed；去掉它生成对应的 `A` seed。不传 `--targets` 时从全部 975 个候选 overload 中抽样，不代表每个图将包含全部算子。传入 targets、sampling、distributions 或非默认 max-attempts 时，为了把配置完整保存在 seed 中，会使用 `A0…`/`B0…` 扩展格式。复现时保存完整 seed 即可，不需要另存输入张量或参数表；重建时应使用相同版本的生成器和运行时。

测试报告将通过、非有限结果、运行时不可用和其他失败分别统计。全目录逐 op 运行结果和随机多算子图结果是两种不同证据；CPU eager/Inductor 结果都不是 NPU/ASCIR 验证。

**动态输入和动态输出是两个不同的开关。** B seed 让同一张图使用多组输入 shape；即使输入 shape 固定，`nonzero`、`masked_select` 等的输出长度也可能取决于数据。若 CPU Inductor 在抓图阶段报告 `Dynamic shape operator`，可在不改 seed 的前提下做对照：

```bash
afx fuzz ab replay "$seed" --compile inductor
afx fuzz ab replay "$seed" --compile inductor --capture-dynamic-outputs
```

两次均使用 fullgraph。后者启用 Dynamo 的动态输出捕获，不回退 eager，也不保证所有动态输出都有 lowering。应分别记录两种设置的结果，不用第二次的通过覆盖第一次的失败。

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
