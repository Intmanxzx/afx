# 本地 A/B 构图与回放

使用 AFX 和 nnsmith 的 `codex/nnsmith-parameter-generators` 分支，以及已准备好 PyTorch 的本地环境。两仓库也可以[离线构建成 wheel](ab-generator-development.md#current-experimental-entry-point)。不需要平台账号、NPU 或启动客户端。

## 用一个 seed 回放动态 ReduceSum

在新目录中运行；使用源码时，把示例路径换成两个仓库的绝对路径。如果已经安装配套 wheel，则不要设置 PYTHONPATH。

```bash
export PYTHONPATH="/path/to/afx:/path/to/nnsmith"
seed=$(python -m afx fuzz ab seed --random-seed 17 --dynamic \
  --targets aten.sum.dim_IntList \
  --sampling '{"max_nodes":1,"dim_min":2,"dim_max":8,"max_elem_per_tensor":512,"dynamic_variants":3,"dtype_mode":"all"}' \
  --distributions '{"keepdim":{"kind":"categorical","weights":[0,1]},"axes":{"kind":"boundary_weighted","boundary_probability":0.8}}')
printf '%s\n' "$seed" > seeds.txt
python -m afx fuzz ab inspect "$seed"
python -m afx fuzz ab replay "$seed"
```

- 默认配置下，不加 `--dynamic` 得到静态 `A` + 26 位大写 Base36（27 字符），加上得到动态 `B` + 26 位大写 Base36。指定 targets、sampling、distributions 或非默认 max-attempts 时，会得到自包含的 `A0…`/`B0…` 扩展 seed。请保存**完整字符串**，单独的整数 17 不包含采样配置。回放无须另存参数、张量或图，也无须再传生成选项。做字节级比较时请使用相同版本的生成器和运行时。
- 本例在同一张图上执行 3 组 shape。`keepdim` 的候选为 false/true，权重 [0,1] 强制取 true；`axes` 的边界加权策略偏向选一个轴或全部轴。每个调用的合法范围取决于 schema、算子族和实际输入。
- `dtype_mode=all` 从模型定义的合法 dtype 域抽样，不表示每个 dtype 在本机都有 kernel。

## 全图编译与批量回放

```bash
python -m afx fuzz ab replay "$seed" --compile inductor
python -m afx fuzz ab batch --seeds seeds.txt --output results.jsonl
```

批量模式每行读取一个完整 seed，输出文件必须不存在。Inductor 是本机 CPU 的 fullgraph 编译，不允许通过 graph break 回退。动态输入与动态输出捕获是两件事；后者需显式加 `--capture-dynamic-outputs`，对照时应分别保留结果。`nonfinite`、`unavailable` 和 `failed` 均不是通过。CPU 结果不证明 TorchAir 已生成 ASCIR 或 NPU 已通过。

## 算子表与维护入口

[operators.json](../../autofusex/workloads/fuzz/nnsmith/operators.json) 是元数据的唯一来源：用 `target` 唯一标识 overload，前台显示 `display_name`，类型取 `category`。目录 2 包含 975 项，目录 1 保留 368 项 E/F 算子；不要按非唯一的展示名称合并目录。执行建模另见 [schema](../../autofusex/workloads/fuzz/nnsmith/v3/schema.py)、[通用参数生成器](../../autofusex/workloads/fuzz/nnsmith/v3/parameters.py)和[算子族注册](../../autofusex/workloads/fuzz/nnsmith/v3/registry.py)。
