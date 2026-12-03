# ATen 构图范围初筛

2026-12-03 更新，面向 **Inductor → Ascend Autofuse、主流 LLM 和推荐模型**，对 [3829 条 ATen CSV 记录](aten_op_list.csv) 做第一轮范围筛选。当前执行入口使用 `torch.compile(..., backend="inductor", fullgraph=True)`。

这是构图覆盖建议，不是实际 kernel 支持判定。筛选单位为精确 overload，数量不能与 packet 数量混用。依据为 torch 2.9.1 的 schema、Dynamo/Inductor 源码及一个捕图样例，没有执行 NPU 验证，也没有收集完整目标模型算子轨迹。

## 如何使用 CSV

原有列结构和行序保持不变，dtype 已统一展开为具体 torch.dtype 名称；参数类型及来源分别在新增 schema、dtype依据列说明；`是否支持`仍表示当前生成器 RULES 状态。新增四列：`初筛结论`、`初筛理由`、`建议覆盖方式`、`初筛依据`。`支持计划`留给人工填写，不将建议直接变成产品支持承诺。

| 初筛结论 | overload 数 | 含义 |
|---|---:|---|
| 保留（已支持） | 368 | 保留现有规则，本轮不撤销覆盖 |
| 保留候选 | 2086 | 建议新增构图能力，不代表已实现或 NPU 已支持 |
| 待确认 | 467 | 缺少目标模型或后端证据，不能直接排除 |
| 暂缓 | 358 | 目标主干优先级低；有具体模型证据后复评 |
| 不纳入候选 | 550 | 本轮范围外的入口，建议不作为随机计算图的生成节点 |
| 合计 | 3829 | 全部记录均保留 |

可以先筛选 `初筛结论=不纳入候选`，人工决定“不计划支持”；再审核“暂缓”和“待确认”。这只是范围建议，不能把候选数量当成已支持数量。

## 本轮修正的判定口径

**是否需要构图，与如何复用实现分开判断。** 取消“专项覆盖”结论，将相关条目按目标模型相关性归入候选或待确认；原“不独立泛化”改为明确的“不纳入候选”，只用于范围判断，不表示“共享实现即可免去建模”。

- **out 重载**：先判断对应计算是否属于目标范围，再在“建议覆盖方式”注明需要新增输出缓冲选择/分配、shape/dtype、内存重叠、返回别名、写回和后续读写约束。复用 functional 数值规则不等于已经支持 out。`div.out`、`div.Scalar_out`、`div.out_mode`、`div.Scalar_mode_out` 均为“保留候选”。
- **不因 out 形式一律保留**：FFT、矩阵分解等低优先级计算的 out 版本也暂缓；Named Tensor、特定非 NPU 后端等入口的 out 版本按其具体范围理由处理。
- **原地更新、稀疏、量化、foreach、shape 和反向**：额外的布局、状态、别名或图生成因子都是实质建模工作，不再用“专项覆盖”掩盖这部分工作。与目标模型相关的入口保留候选。
- **存储重绑定/容量调整**：set/set_、resize/resize_ 等改为“待确认”，需要实际模型图证据；不能仅因生命周期/别名建模复杂而排除。
- **数值标量 overload**：保留 int/float/bool/complex/Scalar 数值运算，包括 acos 的四个纯标量重载。标量结果可以接入下游 Tensor–Scalar、多输入和广播组合，不限于 shape/guard；需要新增标量值、类型提升、定义域与跨节点依赖建模。纯标量不是零维 Tensor，也不保证一定保留为 Inductor 节点；记录实际捕图和常量折叠情况，不把被折叠的节点算作 Autofuse 执行覆盖。
- **dtype 与接口类型分开**：dtype 只列具体 torch.dtype 名称；标量及容器参数类型在 schema 列展示，不映射成 Tensor 位宽。缺少 dtype 证据时留空，dtype依据说明来源或缺失原因。字符串、容器、类型枚举和运行时控制接口不因此自动纳入。

## 不纳入候选的范围

以下数量按每条记录首先匹配的理由统计，互不重复。已有 RULES 始终优先保留。

| 理由 | overload 数 | 处理 |
|---|---:|---|
| 字符串、容器、类型枚举和运行时查询等 | 154 | 不属于本轮数值计算依赖；纯数值标量生产者已保留 |
| 非 NPU 后端、设备迁移或打包入口 | 131 | 如 cudnn/miopen/mkldnn/MPS/FBGEMM；通用计算及 NPU 对应入口仍保留 |
| 容器、成员判断和 TorchScript 循环辅助 | 123 | 如 __contains__、__getitem__、__derive_index；前端行为由 Dynamo 集成用例覆盖 |
| Named Tensor 维度名接口 | 95 | 优先整数维度 overload；包括相应的 named out 版本，出现需求后复评 |
| PyTorch 测试专用入口 | 24 | 如 _test_*、_foobar |
| 内存固定、流记录和存储属性查询 | 12 | 属于宿主运行管理；存储重绑定和 Tensor 更新另外判断 |
| Autograd 引擎控制接口 | 11 | 如 backward/grad/requires_grad_；数值 backward 节点和训练优化器仍保留 |

## 保留的关键范围

- **Concat/Split/索引/Scatter**：cat、stack、split、gather、index_select、scatter、index_add、index_put、slice_scatter 等保留。原地 index_put_/copy_ 可能承载 KV cache 写回，需要新增别名和 mutation 构图能力。
- **Embedding 和稀疏**：embedding、embedding_bag、_embedding_bag 及对应反向保留。稀疏梯度、稀疏交互和稀疏权重需要新增布局/索引约束，不能因 Sparse 类别而整体排除。
- **Shape 和 guard**：size/sym_size、stride、numel、部分数值标量算术、断言和范围约束，需要生成动态序列长度、batch、变长特征的依赖。Tensor 到标量/列表边界另需同步、数据依赖及捕图配置约束；不保证全部能在 fullgraph 下捕获。
- **Matmul/Norm/Attention**：保留通用矩阵乘、linear、layer_norm/RMSNorm、softmax、attention 及低层非特定后端入口。是否走分解、外部库或融合不等于是否需要构图覆盖。
- **量化**：_scaled_mm、_weight_int4pack_mm、_weight_int8pack_mm、quantize/dequantize 等需要低比特/scale/zero-point/布局协议建模。FBGEMM 特定实现不作为 NPU 随机构图入口。
- **训练**：未假设仅推理。相关 backward、foreach、优化器状态更新和混合精度保留候选；与目标模型关系不明的反向/自动微分入口待确认。反向图生成因子本身也属于新增构图能力。
- **卷积、池化、多模态、RNN**：一维时序/混合模型入口保留候选，其余待确认。FFT、矩阵分解、分布采样和新增特殊函数先暂缓，非永久排除；out 形式不改变这个优先级判断。

## 依据与验证边界

CSV 中的 S1–S5 对应以下证据。引用源码判断编译阶段和入口语义，不宣称每条推荐都已经经过模型回放。

| 编号 | 来源 | 支持的判断 |
|---|---|---|
| S1 | [PyTorch v2.9.1](https://github.com/pytorch/pytorch/tree/v2.9.1) 运行时 `torch._C._jit_get_all_schemas()` | 精确参数/返回类型、is_out、mutation 标志；识别列表/字典/标量、out 和 Tensor 入口 |
| S2 | [Dynamo dicts.py](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/_dynamo/variables/dicts.py#L462)、[成员判断](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/_dynamo/variables/dicts.py#L613)、[lists.py](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/_dynamo/variables/lists.py#L142) | 容器取值/成员判断由前端解析、guard 或执行，不据此排除 Tensor 索引 |
| S3 | [当前后端入口](../../autofusex/workloads/fuzz/torch_backend.py) | 当前 af-mlir/af-legacy 使用 Inductor 的 ascendc 路径 |
| S4 | [Inductor decomposition.py](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/_inductor/decomposition.py#L111)、[lowering.py](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/_inductor/lowering.py#L3725) | select_scatter/slice_scatter/split 保留为 lowering 入口；index_put_ 有直接 lowering，不能整体排除原地更新 |
| S5 | 本地 torch.export 样例：字典取 x、固定循环相加、clone 后切片赋值 | 原图含 add/clone/slice/copy_，功能化后含 copy/slice_scatter；没有这组容器/循环辅助 ATen 节点。仅为样例证据 |

本次确认 3829 个精确 target 无增删、无重复，除 dtype 展开、未建模 result 还原、新增 schema/dtype依据与初筛建议外，原有字段和人工计划列保持一致，现有 368 条支持记录全部保留。建议后续从目标 LLM/推荐模型的 Dynamo/AOT 导出图采样，再依据 **NPU 对应版本**的 decomposition、lowering 和 Autofuse 覆盖探针，收敛“待确认”并验证候选的实际可捕图性。已知本清单只包含 ATen；NPU 自定义、TorchRec/FBGEMM 自定义命名空间和分布式通信算子需要另列，不能由 ATen 清单证明完整模型覆盖。
