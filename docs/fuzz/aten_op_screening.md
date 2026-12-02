# ATen 构图范围初筛

2026-12-02，面向 **Inductor → Ascend Autofuse、主流 LLM 和推荐模型**，对 [3829 条 ATen CSV 记录](aten_op_list.csv) 做第一轮范围筛选。当前执行入口使用 `torch.compile(..., backend="inductor", fullgraph=True)`。

这是构图覆盖建议，不是实际 kernel 支持判定。筛选单位为精确 overload，数量不能与 packet 数量混用。依据为 torch 2.9.1 的 schema、Dynamo/Inductor 源码及一个捕图样例，没有执行 NPU 验证，也没有收集完整目标模型算子轨迹。

## 如何使用 CSV

原有 12 列和行序保持不变，`是否支持`仍表示当前生成器 RULES 状态。新增四列：`初筛结论`、`初筛理由`、`建议覆盖方式`、`初筛依据`。`支持计划`留给人工填写，不将建议直接变成产品支持承诺。

| 初筛结论 | overload 数 | 含义 |
|---|---:|---|
| 不独立泛化 | 658 | 建议从普通随机 Tensor 构图候选中排除；必要时通过前端或集成专项覆盖 |
| 暂缓 | 160 | 目标主干优先级低；有具体模型证据后复评 |
| 保留（已支持） | 368 | 保留现有规则，本轮不撤销覆盖 |
| 保留候选 | 464 | 建议后续补充构图建模，不代表已实现 |
| 专项覆盖 | 1862 | 相关但需要 out 缓冲、shape、别名、稀疏、量化或训练等额外模型 |
| 待确认 | 317 | 缺少目标模型或后端证据，不直接排除 |
| 合计 | 3829 | 全部记录均保留 |

优先筛选 `初筛结论=不独立泛化`。可填写“无需独立泛化”；若项目不准备做对应专项，也可按自身范围填写“不计划支持”。不要将“暂缓”“专项覆盖”“待确认”合并为“不支持”。

**out 重载保留为“专项覆盖”**。此前因 out 输出缓冲形式归入“不独立泛化”的 1077 条已统一调整。它们复用对应 functional 的数值规则，但仍需要验证 out 的 shape/dtype、内存重叠、输出别名、写回及后续读写。无需重复建立普通数值规则不等于无需产品支持。例如 div.out、div.Scalar_out、div.out_mode、div.Scalar_mode_out 均保留为专项覆盖；其他因非 NPU 后端或测试入口而排除的条目仍按其具体理由处理。

## 不独立泛化的范围

以下数量按每条记录首先匹配的理由统计，互不重复。已有 RULES 始终优先保留。

| 理由 | overload 数 | 处理 |
|---|---:|---|
| 无 Tensor 的宿主计算、字符串、查询等 | 279 | 不当作普通 Tensor 融合节点；符号形状标量另行保留 |
| 非 NPU 后端、设备迁移或打包入口 | 131 | 如 cudnn/miopen/mkldnn/MPS/FBGEMM；通用计算及 NPU 对应入口仍保留 |
| 容器、成员判断和 TorchScript 循环辅助 | 123 | 如 __contains__、__getitem__、__derive_index；前端行为由 Dynamo 集成用例覆盖 |
| Named Tensor 维度名接口 | 62 | 优先整数维度 overload；出现目标模型需求后复评 |
| 存储重绑定和内存管理 | 28 | 如 set_/resize_/pin_memory；使用生命周期/别名测试，不能推导 copy_/KV 更新也不需要 |
| PyTorch 测试专用入口 | 24 | 如 _test_*、_foobar |
| Autograd 引擎控制接口 | 11 | 如 backward/grad/requires_grad_；数值 backward 节点和训练优化器仍保留 |

## 保留的关键范围

- **Concat/Split/索引/Scatter**：cat、stack、split、gather、index_select、scatter、index_add、index_put、slice_scatter 等是重点候选。原地 index_put_/copy_ 可能承载 KV cache 写回，采用带别名和 mutation 的专项覆盖。
- **Embedding 和稀疏**：embedding、embedding_bag、_embedding_bag 及对应反向保留。推荐模型的稀疏梯度、稀疏交互和 LLM 稀疏权重需要布局/索引约束，不能因 Sparse 类别而整体排除。
- **Shape 和 guard**：size/sym_size、stride、numel、部分标量算术、断言和范围约束，作为动态序列长度、batch、变长特征的依赖来测试。
- **Matmul/Norm/Attention**：保留通用矩阵乘、linear、layer_norm/RMSNorm、softmax、attention 及低层非特定后端入口。是否走分解、外部库或融合不等于是否需要构图覆盖。
- **量化**：_scaled_mm、_weight_int4pack_mm、_weight_int8pack_mm、quantize/dequantize 等按低比特/scale/zero-point/布局协议专项建模。FBGEMM 特定实现不作为 NPU 随机构图入口。
- **训练**：未假设仅推理。相关 backward、foreach、优化器、dropout 保留专项或待确认；推荐模型训练尤其不能整体排除。
- **卷积、池化、多模态、RNN**：一维时序/混合模型入口保留候选，其余待确认。FFT、矩阵分解、分布采样和新增特殊函数先暂缓，非永久排除。

## 依据与验证边界

CSV 中的 S1–S5 对应以下证据。引用源码判断编译阶段和入口语义，不宣称每条推荐都已经经过模型回放。

| 编号 | 来源 | 支持的判断 |
|---|---|---|
| S1 | [PyTorch v2.9.1](https://github.com/pytorch/pytorch/tree/v2.9.1) 运行时 `torch._C._jit_get_all_schemas()` | 精确参数/返回类型、is_out、mutation 标志；识别列表/字典/标量、out 和 Tensor 入口 |
| S2 | [Dynamo dicts.py](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/_dynamo/variables/dicts.py#L462)、[成员判断](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/_dynamo/variables/dicts.py#L613)、[lists.py](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/_dynamo/variables/lists.py#L142) | 容器取值/成员判断由前端解析、guard 或执行，不据此排除 Tensor 索引 |
| S3 | [当前后端入口](../../autofusex/workloads/fuzz/torch_backend.py) | 当前 af-mlir/af-legacy 使用 Inductor 的 ascendc 路径 |
| S4 | [Inductor decomposition.py](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/_inductor/decomposition.py#L111)、[lowering.py](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/_inductor/lowering.py#L3725) | select_scatter/slice_scatter/split 保留为 lowering 入口；index_put_ 有直接 lowering，不能整体排除原地更新 |
| S5 | 本地 torch.export 样例：字典取 x、固定循环相加、clone 后切片赋值 | 原图含 add/clone/slice/copy_，功能化后含 copy/slice_scatter；没有这组容器/循环辅助 ATen 节点。仅为样例证据 |

本次确认 3829 个精确 target 无增删、无重复，原有字段和人工计划列保持一致，现有 368 条支持记录全部保留。建议后续从目标 LLM/推荐模型的 Dynamo/AOT 导出图采样，再依据 **NPU 对应版本**的 decomposition、lowering 和 Autofuse 覆盖探针，收敛“待确认”与“专项覆盖”。已知本清单只包含 ATen；NPU 自定义、TorchRec/FBGEMM 自定义命名空间和分布式通信算子需要另列，不能由 ATen 清单证明完整模型覆盖。
