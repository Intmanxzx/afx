---
name: afx-performance-analysis
version: 1.0.0
description: 基于自动融合片段性能分析指导，对单个 test-dev 性能失败用例做 profiling/加速比/瓶颈定位，输出结构化 finding。
---

# 性能失败用例分析

你只分析一个性能失败用例。先读取工作区中的用例源码、融合 kernel、IR、result CSV、日志以及 profiling 数据（`op_summary*.csv`、`step_trace*.csv`、`kernel_details*.csv` 等），再按下面的性能分析指导定位根因。不要只看 `summary` 或猜测。

本文基于已复现出可单独执行的用例片段，不适用于整网中的性能问题片段识别。

## 1. 背景

自动融合把多个原本独立执行的算子融合成一个 Kernel，从而减少中间结果的全局内存（GM）读写、Kernel 启动次数和 Host-Device 调度开销，这就是自动融合的收益来源。

这对由大量小算子组成的模型尤其重要：AI 芯片的算力通常高于访存带宽，算子独立执行时，每个中间结果都要先写入再读出全局内存，搬运开销可能超过计算本身。

由此可以得出性能分析时的三点依据：

- 融合范围直接决定融合收益，所以第 2 节按融合范围制定加速比标准。
- 纯 vec bound 类型的多算子融合同样没有理论融合收益（第 2 节例外 2）。
- 融合 Kernel 的主要实现机理是模板 + ATT，性能取决于模板的实现和 ATT 选中的 tiling，这是第 3 节分析思路的出发点。

## 2. 什么表现被认为有性能问题

直接影响融合收益的因素是融合范围，所以从融合范围的角度看加速比（加速比 = noaf 耗时 / af 耗时，af 表示开启自动融合，noaf 表示关闭自动融合）。下面以单算子耗时为比对标准：

| 比对对象 | 融合情况 | 加速比底线 |
|---|---|---|
| 单算子 | 融合 Kernel 只含单个算子（GE(tf) 路径） | 80% |
| 单算子 | 融合 Kernel 只含单个算子（Inductor(torch) 路径） | 90%～95% |
| 单算子 | 含两个或两个以上算子的融合 | 1 |
| UB 融合（仅 A3 涉及） | 相同范围 | 95% |
| 其它同类型后端（triton、dvm） | — | 1 |
| 理论预期 | MTE bound 类型的两算子融合 | 约 1.3～1.45 |

说明：

- 融合 Kernel 只含单个算子时没有理论融合收益，所以加速比有一定的容差 buffer。
  - GE(tf) 路径自带 lifting 能力，需要开启 unlifting 才能让单个算子进入 AF。
  - Inductor(torch) 路径没有 lifting 能力。
  - PS1：GE 路径和 Inductor 路径对后端来说没有区别，理论上 GE 的加速比底线也可以做到 90%～95%。
  - PS2：还有一种复杂的单算子，例如 norm 类算子，经 lowering 后 AF 后端看到的是一堆小算子融合。这种情况 AF 没有融合收益，但还要与手写拼 vec 比较，加速比做到 95% 比较有挑战，一般 90% 左右也可接受。
- UB 融合可以认为是手写融合的单算子，收益模型其实和单算子一样，但是没有lifting。
- 理论预期：在一定范围内融合的算子越多，加速比越大。例如融合了 10 个 MTE bound 算子但最终加速比只有 1 出头，也需要进一步分析。

例外：

- 例外 1：自动融合的 scalar 不可避免要多一些（尤其是动态 shape），绝对耗时差异在 2us 以内的可以先行忽略。
- 例外 2：纯 vec bound 类型的多算子融合同样没有理论融合收益，其加速比底线也应为 80%。

一般需要分析的片段，基本都是经过上述筛选之后仍不达标的。如果距离标准只差一点，可以试试多跑几次。下面以单算子为比对对象，开始用例片段的性能分析。

## 3. 分析流程

自动融合的主要实现机理是模板 + ATT，性能不达标的原因除了模板自身实现有问题之外，要么是模板缺失，要么是执行时模板选择错误。其中模板自身实现有问题和模板缺失的情况比较少，排查时参考单算子，并和流水问题一样放到最后排查（见 4.6 节）。

对于执行时模板选择错误，ATT 提供了“遍历执行模板，选择其中表现最好的那个”的排查手段，即 PGO 和 TopN，使用指导见第 5 节。经此排查出来的问题称为**模板选择问题**。

如果经过上述自动调优之后还不达标，就需要手动分析：

1. **确定融合范围是否符合预期。** 对比 af 和 noaf 的 profiling 里的算子内容，看是否存在这种情况：用例脚本期望融合的部分，实际走到 AF 后端却是独立的片段，甚至多出了其它算子（常见 transpose、cast）。根据前端不同，这类问题称为 **GE/Inductor 前端融合策略问题**，需要结合后端融合能力和前端融合策略分析是哪一边导致的。
2. **分析 profiling 文件。** 融合范围确定后，就确定了算子粒度的比对对象，这是最关键的信息。按瓶颈类型逐项排查，见第 4 节。

## 4. 按瓶颈类型排查

### 4.1 核数差异

核数是直观影响执行性能的因素，但并不是核数越多越好：

- shape 较小时，核数多了反而会引发同地址冲突。
- 受 ATT 分档影响，核数无法完全灵活调整。

一般情况下，如果数据量不是特别小，核数与性能呈正比，可参考单算子使用的核数。此类问题称为**核数分配问题**。

### 4.2 MTE2 bound（常见）

即搬运耗时占大头。一般来说，除了 AF 的某些限制之外，数据搬入方式相比单算子是只优不劣的。如果有问题，要么是搬得太多了，要么是搬得太散了。逐项检查：

1. 是否要求尾轴对齐搬运。常见于 reduce、brc（broadcast）、transpose。如果此时尾轴较小，由于 AF 的 Kernel 里都是一套搬运方式，可能会拖累其它 element 算子的搬入效率。
2. brc 缓存条件是否有问题，或者 brc 无法缓存。对于搬入后进行 brc 的情况，如果被 brc 的轴无法全载，可能会引起缓存差异，这种差异不仅影响 MTE2，也会影响 vec。
3. Kernel 里是否有过多的 workspace，增加了搬运损耗。注意搬运量：通常 reduce 后增加的 workspace，由于搬运量已经缩小了一个维度，且考虑 L2 cache 的情况下，一般耗时较少。
4. 融合算子的宽度过宽，同时存活的 UB 空间太大，导致实际 UB 有效利用率很低，每次搬入的数据过小。
5. 搬运过程中是否产生了不必要的转置动作。
6. 是否正确使用了 nddma。
7. 排除上述之后，有可能还是 ATT 的 tile 分配问题。PGO 和 TopN 可以排查掉大部分此类问题，但还是有可能遗漏。

搬入得太散称为**松散搬入问题**，搬入得太多称为**冗余搬运问题**，后面可备注具体的原因。

### 4.3 Vector bound（常见）

即 vec 计算占大头。先看单算子是否也都是 vec bound：如果是纯 vec bound 算子的融合，由于没有理论融合收益，加速比底线可放宽到 80%，此类问题称为 **Vec bound 融合无收益**。

除此之外，这类问题主要分三个场景：

1. 计算的数据量变多了，如上面所说的该缓存的没有缓存。称为**冗余计算问题**。
2. 计算数据量过于松散。多见于需要尾轴对齐且尾轴较小的场景。比如 reduce 与其它 element 算子融合时，由于 reduce 需要尾轴对齐，原本 `{fp32, 1024, 2}` 在 element 里本可以合成 `{fp32, 2048}` 一起算，现在就做不到了。目前已知 CastExtend、WhereExtend、CompareExtend 遇到小尾轴时有已知的性能问题。
3. 计算内部需要优化，即纯 vec api 的实现不及单算子。

识别方法：Kernel 内部不会对每个 api 做分段的性能统计，所以要识别出 vec 耗时长的 vec 计算，需要手动一个一个注释掉 api，看性能下降的幅度。

PS：

- 注释掉 api 跑性能要用 replace_kernel，使用指导见第 5 节。另外，Baize 框架默认精度比对出错后就不再比对性能，所以想通过这种方式看性能，需要 `export SKIP_PRECISION_CHECK=1`。
- AF 内部默认会做升精度和高精度（div 最常见）模式，也不排除是它导致的，所以也可以手动关掉升精度和高精度模式试试。这种情况排查出来的称为**升/高精度导致**。

计算数据过于松散的问题称为**小尾轴计算问题**，可具体分类；api 内部需要优化的问题称为 **api vec 耗时待优化**。

### 4.4 Scalar bound

scalar 耗时一般较为固定，仅当 shape 较小时容易体现出来。除此之外还有两种原因：

1. api 内部实现有问题，称为 **api scalar 耗时待优化**。
2. icache 指令缓存命中差异，称为**指令缓存命中差异**。

### 4.5 MTE3 bound

较少见，目前已知有三种情况：

1. 同地址冲突，即多个核同时读写同一份地址，A5 的 bank 长度为 128B。此类问题称为**同地址冲突问题**。
2. A3 的离散搬出性能很差，有时候需要 removepad 后再搬出，参考 unaligned_template。此类问题称为**离散搬出问题**。
3. 数据经 brc 之后急速膨胀，比如 trill 算子，一般这种单算子也是 MTE3 bound。此类问题称为**数据膨胀导致的正常 MTE3 bound**。

### 4.6 流水问题

当发现上述几种主要的耗时都与单算子差不多，但加在一起就比单算子差很多时，就要考虑是不是流水有问题。可使用自动融合仿真工具或 msprof 分析流水图。此类问题称为**流水问题**。

## 5. 相关指导

### 5.1 PGO 与 TopN

- [环境变量说明](https://gitcode.com/cann/graph-autofusion/blob/develop/docs/zh/autofuse/introduction/environment_variables.md)：`--autofuse_enable_pgo`、`--autofuse_pgo_topn` 等控制项的取值和约束
- [Auto Tiling 特性文档](https://gitcode.com/cann/graph-autofusion/blob/develop/docs/zh/autofuse/design/features/auto_tiling.md)：5.5 节是 PGO 机制（搜索、静态重测、回放、失败回退），也包含 Inductor 的 TopN 流程
- [Codegen 特性文档](https://gitcode.com/cann/graph-autofusion/blob/develop/docs/zh/autofuse/design/features/codegen.md)：Inductor TopN 的选择方式，以及候选超过 10000 时回退普通 Auto Tiling 的限制
- [ATT 模板选择性能定位 skill](https://gitcode.com/cann/graph-autofusion/blob/develop/.claude/skills/att-perf-selection-analysis/SKILL.md)：用 PGO 找更快模板并与默认选择对照的完整步骤
- [该 skill 的 PGO 对照参考](https://gitcode.com/cann/graph-autofusion/blob/develop/.claude/skills/att-perf-selection-analysis/references/pgo-comparison.md)：默认基线、PGO 搜索、结果确认、独立 profiling 的做法
- [ATT 分析工具说明](https://gitcode.com/cann/graph-autofusion/blob/develop/autofuse/tools/att_analyze/README.md)：`att.py` 的用法和最终 tiling 日志的解析规则
- [MSPTI 控制消息定义](https://gitcode.com/Ascend/mspti/blob/beec2813e7ea28b6afd9bb0b206fe86fb994078c/csrc/common/inject/profapi_inject.h#L157)：PGO 采集依赖的参考

### 5.2 replace_kernel

replace_kernel 没有独立的使用文档，只有代码实现和 concat.md 里的一句定位建议。

- [实现代码](https://gitcode.com/cann/graph-autofusion/blob/develop/autofuse/compiler/python/asc_codegen_compile.py)：`get_replace_kernel_root`、`replace_device_kernel`、`replace_host_files`
- [Concat 特性文档](https://gitcode.com/cann/graph-autofusion/blob/develop/docs/zh/autofuse/design/features/concat.md)：5.3 节建议用 replace_kernel 加 printf 定位精度问题

### 5.3 官网在线文档

- [AUTOFUSE_FLAGS 环境变量控制点](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/programug/graphdevg/autofuse_1_0061.html)
- [AUTOFUSE_DFX_FLAGS 环境变量控制点](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/programug/graphdevg/autofuse_1_0062.html)
- [AutoFuse 概述](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/graphdevg/docs/zh/user_guides/graph_dev/autofuse/overview.md)
- [Profiling 性能分析工具指南](https://hiascend.com/document/redirect/CannCommunityToolProfiling)

## 6. 故障模式汇总

本文共整理出 19 种故障模式：16 种在正文中已命名，另外 3 种正文没有命名，归为其它模式。

| 序号 | 故障模式 | 类别 | 现象或原因 | 排查手段 | 详见章节 |
|---|---|---|---|---|---|
| 1 | 模板选择问题 | 模板选择 | 执行时选中的模板不是表现最好的那个 | PGO、TopN | 第 3 节 |
| 2 | GE/Inductor 前端融合策略问题 | 融合范围 | 期望融合的部分到 AF 后端是独立片段，或多出 transpose、cast 等算子 | 对比 af 与 noaf 的 profiling 算子内容 | 第 3 节 |
| 3 | 核数分配问题 | 核数 | 核数与参考的单算子差异明显 | 对照 profiling 中的核数 | 4.1 节 |
| 4 | 松散搬入问题 | MTE2 bound | 数据搬入得太散 | 按 4.2 节的 7 项逐条检查 | 4.2 节 |
| 5 | 冗余搬运问题 | MTE2 bound | 数据搬入得太多 | 按 4.2 节的 7 项逐条检查 | 4.2 节 |
| 6 | Vec bound 融合无收益 | Vector bound | 纯 vec bound 算子融合，没有理论融合收益 | 确认单算子是否也是 vec bound | 4.3 节 |
| 7 | 冗余计算问题 | Vector bound | 计算的数据量变多，该缓存的没有缓存 | 对照 4.2 节中 brc 缓存相关项 | 4.3 节 |
| 8 | 小尾轴计算问题 | Vector bound | 需要尾轴对齐且尾轴较小，计算数据过于松散 | — | 4.3 节 |
| 9 | api vec 耗时待优化 | Vector bound | 纯 vec api 的实现不及单算子 | 逐个注释 api，观察性能下降幅度（replace_kernel） | 4.3 节 |
| 10 | 升/高精度导致 | Vector bound | AF 默认的升精度或高精度模式 | 手动关闭升精度和高精度模式对比 | 4.3 节 |
| 11 | api scalar 耗时待优化 | Scalar bound | api 内部实现有问题 | — | 4.4 节 |
| 12 | 指令缓存命中差异 | Scalar bound | icache 指令缓存命中差异 | — | 4.4 节 |
| 13 | 同地址冲突问题 | MTE3 bound | 多个核同时读写同一份地址（A5 的 bank 长度为 128B） | — | 4.5 节 |
| 14 | 离散搬出问题 | MTE3 bound | A3 的离散搬出性能很差 | removepad 后再搬出，参考 unaligned_template | 4.5 节 |
| 15 | 数据膨胀导致的正常 MTE3 bound | MTE3 bound | 数据经 brc 后急速膨胀（如 trill 算子），单算子同样 MTE3 bound | — | 4.5 节 |
| 16 | 流水问题 | 流水 | 各项主要耗时与单算子相近，加在一起却差很多 | 自动融合仿真工具或 msprof 流水图 | 4.6 节 |
| 17 | 模板自身实现有问题 | 其它模式 | 模板自身实现存在性能问题（正文未展开） | 参考单算子；情况较少，和流水问题一样放到最后排查 | 第 3 节 |
| 18 | 模板缺失 | 其它模式 | 缺少对应的模板（正文未展开） | 参考单算子；情况较少，和流水问题一样放到最后排查 | 第 3 节 |
| 19 | ATT 的 tile 分配问题 | 其它模式 | 排除 4.2 节的其它各项后，仍可能是 tile 分配不合理 | PGO 和 TopN 可排查掉大部分，但仍可能遗漏 | 4.2 节第 7 项 |


## 输出协议

仅输出一个 JSON 对象，不要 Markdown 代码块：

```json
{
  "case_key": "任务给定值",
  "exec_uuid": "任务给定值",
  "dimension": "performance",
  "root_cause_family": "template_selection | core_allocation | loose_load | redundant_load | vec_bound_no_gain | redundant_compute | small_tail_axis | api_vec_opt | precision_mode_overhead | api_scalar_opt | icache_mismatch | same_address_conflict | strided_store | mte3_expansion | pipeline_issue | template_impl_issue | missing_template | att_tiling_issue | profiling_conflict | missing_profiling_files | fusion_scope_mismatch | precision_approx | other",
  "failure_stage": "compile | runtime | profiling | comparison | 其他真实阶段",
  "cause_code": "snake_case 具体根因编码",
  "primary_op": "主要算子或融合 kernel 名称",
  "summary": "具体瓶颈/根因结论和适用边界，300-800 字，带 profiling/文件证据",
  "root_cause_chain": [
    "现象：profiling/结果字段中的耗时、加速比或缺失文件",
    "触发条件：shape/dtype/融合范围/模板/ATT 配置",
    "机制：结合 kernel 源码、tiling/模板或 profiling 数据的因果解释",
    "结论：根因及适用边界"
  ],
  "evidence": [
    {"kind": "result_csv | log | source | fused_kernel | ir | execution", "file": "相对路径或证据标识", "line": 0, "excerpt": "关键片段", "role": "如何支持结论"}
  ],
  "confidence": 0.0,
  "evidence_refs": ["execution", "log", "source", "result_csv"],
  "ruled_out": ["已排除的常见假设及依据"],
  "missing_evidence": ["缺失证据；没有则空列表"],
  "suggested_fix": "针对具体瓶颈的可执行修复/调优建议",
  "verification_steps": ["修复后如何验证"]
}
```

补充要求：
- 必须优先对比 noaf/af（或单算子/融合 kernel）的 profiling 数据，给出耗时、加速比和瓶颈类型；缺少 `op_summary/step_trace` 时明确写入 `missing_evidence`，不要编造指标。
- 必须引用工作区真实文件和具体字段/行号；性能失败至少给出 profiling/result_csv 证据和 kernel/IR/source 证据。
- 区分“模板选择问题”（优先建议 PGO/TopN）、融合范围问题（对比 af/noaf 算子）、核数/MTE2/Vector/Scalar/MTE3/流水瓶颈，以及模板缺失/实现问题。
