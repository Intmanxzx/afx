# ATen 算子清单与生成器支持对照

截至 2026-12-02，基于 **PyTorch 2.9.1** 的运行时 schema 快照，共 **3829 个 ATen overload / 1718 个 packet**；其中当前 E/F 生成器支持 **368 个 overload / 267 个 packet**，其余 **3461 个 overload** 尚未建模。

源代码定义：[aten_catalog.py](../../autofusex/workloads/fuzz/nnsmith/aten_catalog.py)。每个精确 overload 独占一行，按类别分节、节内按 ATen target 排序，同类的已支持和未支持条目放在一起。包含 Tensor 列表输入/输出、原地、out、工厂、标量和内部算子，**不因签名形式过滤**。空 overload 名统一写成 `default`。

**“是否支持”指当前生成器是否注册该精确 target**：`是` 对应现有 RULES；`否` 表示生成器未建模，不表示 torch 本身不支持，也不代表该算子在 NPU、Autofuse 或特定 dtype 上能运行。原地/out 等条目也列出以供对照，没有隐含的排除结论。

已支持条目的 display name、category、family、dtype、result、arity、outputs、mode 保留 RULES 的原值。未支持条目的 display name 使用 packet 名，category 仅供文档浏览，尚未成为可用的 `--ops` 分类；其余未建模字段记为 `—`，不把 schema 的 Tensor 参数/返回槽数当成生成器的 arity/outputs（例如一个 `Tensor[]` 返回槽可能包含多个 tensor）。

当前可用于 `--ops` 的工具分类为 Elementwise、Broadcast、Reduce、Reshape、Transpose、Split、View，大小写不敏感。也支持已注册展示名、packet、完整 ATen target；完整 target 精确匹配 overload。例如：`--ops Elementwise,broadcast,reduce,transpose,split`。

## dtype 列的口径

- 已支持条目使用生成器声明的 dtype 组，展开如下；这是建模范围，不是设备 kernel 的支持证明。`result` 单独描述结果 dtype 或提升规则。
- 未支持且有直接 OpInfo 对应的非 mutation overload 使用 `参考 Txx（CPU/packet）`：来自同版本 PyTorch `op_db` 的 `supported_dtypes('cpu')`，同一 packet 多个测试 variant 的声明取并集，并关联 OpInfo 显式声明的 alias。**OpInfo 不区分 ATen overload**，该值只能辅助比较，不能当作这一 overload 的精确输入组合或输出 dtype；索引、mask 等辅助参数也可能有独立限制。
- `未知（无直接 OpInfo）` 表示没有直接对应的 dtype 元数据；`未知（mutation/out）` 表示未借用 functional variant 的 dtype 声明。未知不等于不支持。`不适用（无 Tensor）` 表示 schema 没有 Tensor 参数或返回值。
- 这里没有进行 dtype 实测，未验证 CUDA/NPU；没有从 `Tensor` schema 猜测 dtype，也未将所有缺失信息填成 `all`。

### 生成器 dtype 组

| dtype 组 | 展开 |
|---|---|
| all | bool, uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64, complex64, complex128 |
| complex | complex64, complex128 |
| float | float16, bfloat16, float32, float64 |
| float_complex_view | float32, float64 |
| inexact | float16, bfloat16, float32, float64, complex64, complex128 |
| integral | uint8, int8, int16, int32, int64 |
| integral_bool | bool, uint8, int8, int16, int32, int64 |
| number | uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64, complex64, complex128 |
| real | uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64 |
| real_bool | bool, uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64 |

### OpInfo CPU dtype 参考组

| 参考组 | 展开 |
|---|---|
| T01 | bool, float16, bfloat16, float32, float64, complex64, complex128 |
| T02 | bool, uint8, int8, int16, int32, int64 |
| T03 | bool, uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64 |
| T04 | bool, uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64, complex32, complex64, complex128 |
| T05 | bool, uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64, complex64, complex128 |
| T06 | bool, uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64, complex64, complex128, float8_e4m3fn, float8_e4m3fnuz, float8_e5m2, float8_e5m2fnuz |
| T07 | bool, uint8, int8, int16, int32, int64, float32, float64 |
| T08 | bool, uint8, int8, int16, int32, int64, float32, float64, complex64, complex128 |
| T09 | bool, uint8, uint16, uint32, int8, int16, int32, int64, float16, bfloat16, float32, float64, complex64, complex128 |
| T10 | complex32, complex64, complex128 |
| T11 | complex64, complex128 |
| T12 | float16, bfloat16, float32, float64 |
| T13 | float16, bfloat16, float32, float64, complex32, complex64, complex128 |
| T14 | float16, bfloat16, float32, float64, complex64, complex128 |
| T15 | float16, float32, float64 |
| T16 | float32, float64 |
| T17 | float32, float64, complex64, complex128 |
| T18 | int32, int64 |
| T19 | int64, float16, bfloat16, float32, float64 |
| T20 | int64, float16, bfloat16, float32, float64, complex64, complex128 |
| T21 | int64, float32, float64 |
| T22 | int8, int16, int32, int64, float16, bfloat16, float32, float64 |
| T23 | int8, int16, int32, int64, float16, bfloat16, float32, float64, complex64, complex128 |
| T24 | uint8, float32, float64 |
| T25 | uint8, int8, int16, int32, int64 |
| T26 | uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64 |
| T27 | uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64, complex32, complex64, complex128 |
| T28 | uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64, complex64, complex128 |
| T29 | uint8, int8, int16, int32, int64, float32, float64, complex64, complex128 |

## 分类索引

| 类别 | overload 总数 | 支持 | 未支持 |
|---|---:|---:|---:|
| [Elementwise](#elementwise) | 1271 | 256 | 1015 |
| [Broadcast](#broadcast) | 9 | 5 | 4 |
| [Reduce](#reduce) | 206 | 58 | 148 |
| [Reshape](#reshape) | 31 | 9 | 22 |
| [Transpose](#transpose) | 29 | 10 | 19 |
| [Concat](#concat) | 28 | 0 | 28 |
| [Split](#split) | 28 | 4 | 24 |
| [Gather](#gather) | 29 | 0 | 29 |
| [Scatter](#scatter) | 61 | 0 | 61 |
| [View](#view) | 84 | 26 | 58 |
| [Sort](#sort) | 68 | 0 | 68 |
| [Norm](#norm) | 47 | 0 | 47 |
| [MatMul](#matmul) | 52 | 0 | 52 |
| [Linalg](#linalg) | 146 | 0 | 146 |
| [Conv](#conv) | 73 | 0 | 73 |
| [Pool](#pool) | 49 | 0 | 49 |
| [Upsample](#upsample) | 57 | 0 | 57 |
| [Pad](#pad) | 33 | 0 | 33 |
| [Attention](#attention) | 30 | 0 | 30 |
| [FFT](#fft) | 55 | 0 | 55 |
| [Loss](#loss) | 46 | 0 | 46 |
| [RNN](#rnn) | 39 | 0 | 39 |
| [Random](#random) | 101 | 0 | 101 |
| [Factory](#factory) | 80 | 0 | 80 |
| [Quantized](#quantized) | 62 | 0 | 62 |
| [Sparse](#sparse) | 133 | 0 | 133 |
| [Backward](#backward) | 258 | 0 | 258 |
| [Backend](#backend) | 40 | 0 | 40 |
| [Storage](#storage) | 69 | 0 | 69 |
| [Scalar](#scalar) | 232 | 0 | 232 |
| [Other](#other) | 383 | 0 | 383 |

## 数据来源

- ATen 全量列表：当前安装版本的 `torch._C._jit_get_all_schemas()` 中所有 `aten::` schema。
- Torch 版本：`2.9.1`；源码 revision：`5811a8d7da873dd699ff6687092c225caffcf1bb`。
- dtype 参考：同版本 `torch.testing._internal.common_methods_invocations.op_db`（696 条 OpInfo）；不是 ATen schema 的 dtype 属性。
- 本文是版本快照；升级 torch 后应重新核对，平台/构建差异可能改变注册列表。

## Elementwise

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1 | `aten.__and__.Scalar` | __and__ | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2 | `aten.__and__.Tensor` | __and__ | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3 | `aten.__and__.bool` | __and__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 4 | `aten.__and__.int` | __and__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 5 | `aten.__contains__.Tensor` | __contains__ | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 6 | `aten.__contains__.bool` | __contains__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 7 | `aten.__contains__.complex` | __contains__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 8 | `aten.__contains__.float` | __contains__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 9 | `aten.__contains__.float_list` | __contains__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 10 | `aten.__contains__.int` | __contains__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 11 | `aten.__contains__.int_list` | __contains__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 12 | `aten.__contains__.str` | __contains__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 13 | `aten.__contains__.str_list` | __contains__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 14 | `aten.__derive_index.default` | __derive_index | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 15 | `aten.__getitem__.Dict_Tensor` | __getitem__ | Elementwise | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 16 | `aten.__getitem__.Dict_bool` | __getitem__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 17 | `aten.__getitem__.Dict_complex` | __getitem__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 18 | `aten.__getitem__.Dict_float` | __getitem__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 19 | `aten.__getitem__.Dict_int` | __getitem__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 20 | `aten.__getitem__.Dict_str` | __getitem__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 21 | `aten.__getitem__.str` | __getitem__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 22 | `aten.__getitem__.t` | __getitem__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 23 | `aten.__iand__.Scalar` | __iand__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 24 | `aten.__iand__.Tensor` | __iand__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 25 | `aten.__ilshift__.Scalar` | __ilshift__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 26 | `aten.__ilshift__.Tensor` | __ilshift__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 27 | `aten.__interpolate.default` | __interpolate | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 28 | `aten.__interpolate.scale_list` | __interpolate | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 29 | `aten.__interpolate.size_list` | __interpolate | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 30 | `aten.__interpolate.size_list_scale_list` | __interpolate | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 31 | `aten.__ior__.Scalar` | __ior__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 32 | `aten.__ior__.Tensor` | __ior__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 33 | `aten.__irshift__.Scalar` | __irshift__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 34 | `aten.__irshift__.Tensor` | __irshift__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 35 | `aten.__is__.default` | __is__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 36 | `aten.__isnot__.default` | __isnot__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 37 | `aten.__ixor__.Scalar` | __ixor__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 38 | `aten.__ixor__.Tensor` | __ixor__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 39 | `aten.__lshift__.Scalar` | lshift | Elementwise | scalar | integral | same | 1 | 1 |  | 是 |
| 40 | `aten.__lshift__.Scalar_out` | __lshift__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 41 | `aten.__lshift__.Tensor` | lshift | Elementwise | binary | integral | same | 2 | 1 |  | 是 |
| 42 | `aten.__lshift__.Tensor_out` | __lshift__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 43 | `aten.__lshift__.int` | __lshift__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 44 | `aten.__not__.default` | __not__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 45 | `aten.__or__.Scalar` | __or__ | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 46 | `aten.__or__.Tensor` | __or__ | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 47 | `aten.__or__.bool` | __or__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 48 | `aten.__or__.int` | __or__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 49 | `aten.__range_length.default` | __range_length | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 50 | `aten.__round_to_zero_floordiv.int` | __round_to_zero_floordiv | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 51 | `aten.__rshift__.Scalar` | rshift | Elementwise | scalar | integral | same | 1 | 1 |  | 是 |
| 52 | `aten.__rshift__.Scalar_out` | __rshift__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 53 | `aten.__rshift__.Tensor` | rshift | Elementwise | binary | integral | same | 2 | 1 |  | 是 |
| 54 | `aten.__rshift__.Tensor_out` | __rshift__ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 55 | `aten.__rshift__.int` | __rshift__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 56 | `aten.__xor__.Scalar` | xor | Elementwise | scalar | integral | same | 1 | 1 |  | 是 |
| 57 | `aten.__xor__.Tensor` | xor | Elementwise | binary | integral | same | 2 | 1 |  | 是 |
| 58 | `aten.__xor__.bool` | __xor__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 59 | `aten.__xor__.int` | __xor__ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 60 | `aten._conj.default` | _conj | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 61 | `aten._conj_physical.default` | _conj_physical | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 62 | `aten._conj_physical.out` | _conj_physical | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 63 | `aten._foreach_abs.default` | _foreach_abs | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 64 | `aten._foreach_abs.out` | _foreach_abs | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 65 | `aten._foreach_abs_.default` | _foreach_abs_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 66 | `aten._foreach_acos.default` | _foreach_acos | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 67 | `aten._foreach_acos.out` | _foreach_acos | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 68 | `aten._foreach_acos_.default` | _foreach_acos_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 69 | `aten._foreach_add.List` | _foreach_add | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 70 | `aten._foreach_add.List_out` | _foreach_add | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 71 | `aten._foreach_add.Scalar` | _foreach_add | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 72 | `aten._foreach_add.ScalarList` | _foreach_add | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 73 | `aten._foreach_add.ScalarList_out` | _foreach_add | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 74 | `aten._foreach_add.Scalar_out` | _foreach_add | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 75 | `aten._foreach_add.Tensor` | _foreach_add | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 76 | `aten._foreach_add.Tensor_out` | _foreach_add | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 77 | `aten._foreach_add_.List` | _foreach_add_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 78 | `aten._foreach_add_.Scalar` | _foreach_add_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 79 | `aten._foreach_add_.ScalarList` | _foreach_add_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 80 | `aten._foreach_add_.Tensor` | _foreach_add_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 81 | `aten._foreach_addcdiv.Scalar` | _foreach_addcdiv | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 82 | `aten._foreach_addcdiv.ScalarList` | _foreach_addcdiv | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 83 | `aten._foreach_addcdiv.ScalarList_out` | _foreach_addcdiv | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 84 | `aten._foreach_addcdiv.Scalar_out` | _foreach_addcdiv | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 85 | `aten._foreach_addcdiv.Tensor` | _foreach_addcdiv | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 86 | `aten._foreach_addcdiv.Tensor_out` | _foreach_addcdiv | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 87 | `aten._foreach_addcdiv_.Scalar` | _foreach_addcdiv_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 88 | `aten._foreach_addcdiv_.ScalarList` | _foreach_addcdiv_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 89 | `aten._foreach_addcdiv_.Tensor` | _foreach_addcdiv_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 90 | `aten._foreach_addcmul.Scalar` | _foreach_addcmul | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 91 | `aten._foreach_addcmul.ScalarList` | _foreach_addcmul | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 92 | `aten._foreach_addcmul.ScalarList_out` | _foreach_addcmul | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 93 | `aten._foreach_addcmul.Scalar_out` | _foreach_addcmul | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 94 | `aten._foreach_addcmul.Tensor` | _foreach_addcmul | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 95 | `aten._foreach_addcmul.Tensor_out` | _foreach_addcmul | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 96 | `aten._foreach_addcmul_.Scalar` | _foreach_addcmul_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 97 | `aten._foreach_addcmul_.ScalarList` | _foreach_addcmul_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 98 | `aten._foreach_addcmul_.Tensor` | _foreach_addcmul_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 99 | `aten._foreach_asin.default` | _foreach_asin | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 100 | `aten._foreach_asin.out` | _foreach_asin | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 101 | `aten._foreach_asin_.default` | _foreach_asin_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 102 | `aten._foreach_atan.default` | _foreach_atan | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 103 | `aten._foreach_atan.out` | _foreach_atan | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 104 | `aten._foreach_atan_.default` | _foreach_atan_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 105 | `aten._foreach_ceil.default` | _foreach_ceil | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 106 | `aten._foreach_ceil.out` | _foreach_ceil | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 107 | `aten._foreach_ceil_.default` | _foreach_ceil_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 108 | `aten._foreach_clamp_max.List` | _foreach_clamp_max | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 109 | `aten._foreach_clamp_max.List_out` | _foreach_clamp_max | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 110 | `aten._foreach_clamp_max.Scalar` | _foreach_clamp_max | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 111 | `aten._foreach_clamp_max.ScalarList` | _foreach_clamp_max | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 112 | `aten._foreach_clamp_max.ScalarList_out` | _foreach_clamp_max | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 113 | `aten._foreach_clamp_max.Scalar_out` | _foreach_clamp_max | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 114 | `aten._foreach_clamp_max_.List` | _foreach_clamp_max_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 115 | `aten._foreach_clamp_max_.Scalar` | _foreach_clamp_max_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 116 | `aten._foreach_clamp_max_.ScalarList` | _foreach_clamp_max_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 117 | `aten._foreach_clamp_min.List` | _foreach_clamp_min | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 118 | `aten._foreach_clamp_min.List_out` | _foreach_clamp_min | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 119 | `aten._foreach_clamp_min.Scalar` | _foreach_clamp_min | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 120 | `aten._foreach_clamp_min.ScalarList` | _foreach_clamp_min | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 121 | `aten._foreach_clamp_min.ScalarList_out` | _foreach_clamp_min | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 122 | `aten._foreach_clamp_min.Scalar_out` | _foreach_clamp_min | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 123 | `aten._foreach_clamp_min_.List` | _foreach_clamp_min_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 124 | `aten._foreach_clamp_min_.Scalar` | _foreach_clamp_min_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 125 | `aten._foreach_clamp_min_.ScalarList` | _foreach_clamp_min_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 126 | `aten._foreach_cos.default` | _foreach_cos | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 127 | `aten._foreach_cos.out` | _foreach_cos | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 128 | `aten._foreach_cos_.default` | _foreach_cos_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 129 | `aten._foreach_cosh.default` | _foreach_cosh | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 130 | `aten._foreach_cosh.out` | _foreach_cosh | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 131 | `aten._foreach_cosh_.default` | _foreach_cosh_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 132 | `aten._foreach_div.List` | _foreach_div | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 133 | `aten._foreach_div.List_out` | _foreach_div | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 134 | `aten._foreach_div.Scalar` | _foreach_div | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 135 | `aten._foreach_div.ScalarList` | _foreach_div | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 136 | `aten._foreach_div.ScalarList_out` | _foreach_div | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 137 | `aten._foreach_div.Scalar_out` | _foreach_div | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 138 | `aten._foreach_div.Tensor` | _foreach_div | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 139 | `aten._foreach_div.Tensor_out` | _foreach_div | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 140 | `aten._foreach_div_.List` | _foreach_div_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 141 | `aten._foreach_div_.Scalar` | _foreach_div_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 142 | `aten._foreach_div_.ScalarList` | _foreach_div_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 143 | `aten._foreach_div_.Tensor` | _foreach_div_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 144 | `aten._foreach_erf.default` | _foreach_erf | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 145 | `aten._foreach_erf.out` | _foreach_erf | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 146 | `aten._foreach_erf_.default` | _foreach_erf_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 147 | `aten._foreach_erfc.default` | _foreach_erfc | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 148 | `aten._foreach_erfc.out` | _foreach_erfc | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 149 | `aten._foreach_erfc_.default` | _foreach_erfc_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 150 | `aten._foreach_exp.default` | _foreach_exp | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 151 | `aten._foreach_exp.out` | _foreach_exp | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 152 | `aten._foreach_exp_.default` | _foreach_exp_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 153 | `aten._foreach_expm1.default` | _foreach_expm1 | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 154 | `aten._foreach_expm1.out` | _foreach_expm1 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 155 | `aten._foreach_expm1_.default` | _foreach_expm1_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 156 | `aten._foreach_floor.default` | _foreach_floor | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 157 | `aten._foreach_floor.out` | _foreach_floor | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 158 | `aten._foreach_floor_.default` | _foreach_floor_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 159 | `aten._foreach_frac.default` | _foreach_frac | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 160 | `aten._foreach_frac.out` | _foreach_frac | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 161 | `aten._foreach_frac_.default` | _foreach_frac_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 162 | `aten._foreach_lerp.List` | _foreach_lerp | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 163 | `aten._foreach_lerp.List_out` | _foreach_lerp | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 164 | `aten._foreach_lerp.Scalar` | _foreach_lerp | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 165 | `aten._foreach_lerp.ScalarList` | _foreach_lerp | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 166 | `aten._foreach_lerp.ScalarList_out` | _foreach_lerp | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 167 | `aten._foreach_lerp.Scalar_out` | _foreach_lerp | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 168 | `aten._foreach_lerp_.List` | _foreach_lerp_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 169 | `aten._foreach_lerp_.Scalar` | _foreach_lerp_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 170 | `aten._foreach_lerp_.ScalarList` | _foreach_lerp_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 171 | `aten._foreach_lgamma.default` | _foreach_lgamma | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 172 | `aten._foreach_lgamma.out` | _foreach_lgamma | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 173 | `aten._foreach_lgamma_.default` | _foreach_lgamma_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 174 | `aten._foreach_log.default` | _foreach_log | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 175 | `aten._foreach_log.out` | _foreach_log | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 176 | `aten._foreach_log10.default` | _foreach_log10 | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 177 | `aten._foreach_log10.out` | _foreach_log10 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 178 | `aten._foreach_log10_.default` | _foreach_log10_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 179 | `aten._foreach_log1p.default` | _foreach_log1p | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 180 | `aten._foreach_log1p.out` | _foreach_log1p | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 181 | `aten._foreach_log1p_.default` | _foreach_log1p_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 182 | `aten._foreach_log2.default` | _foreach_log2 | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 183 | `aten._foreach_log2.out` | _foreach_log2 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 184 | `aten._foreach_log2_.default` | _foreach_log2_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 185 | `aten._foreach_log_.default` | _foreach_log_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 186 | `aten._foreach_maximum.List` | _foreach_maximum | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 187 | `aten._foreach_maximum.List_out` | _foreach_maximum | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 188 | `aten._foreach_maximum.Scalar` | _foreach_maximum | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 189 | `aten._foreach_maximum.ScalarList` | _foreach_maximum | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 190 | `aten._foreach_maximum.ScalarList_out` | _foreach_maximum | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 191 | `aten._foreach_maximum.Scalar_out` | _foreach_maximum | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 192 | `aten._foreach_maximum_.List` | _foreach_maximum_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 193 | `aten._foreach_maximum_.Scalar` | _foreach_maximum_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 194 | `aten._foreach_maximum_.ScalarList` | _foreach_maximum_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 195 | `aten._foreach_minimum.List` | _foreach_minimum | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 196 | `aten._foreach_minimum.List_out` | _foreach_minimum | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 197 | `aten._foreach_minimum.Scalar` | _foreach_minimum | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 198 | `aten._foreach_minimum.ScalarList` | _foreach_minimum | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 199 | `aten._foreach_minimum.ScalarList_out` | _foreach_minimum | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 200 | `aten._foreach_minimum.Scalar_out` | _foreach_minimum | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 201 | `aten._foreach_minimum_.List` | _foreach_minimum_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 202 | `aten._foreach_minimum_.Scalar` | _foreach_minimum_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 203 | `aten._foreach_minimum_.ScalarList` | _foreach_minimum_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 204 | `aten._foreach_mul.List` | _foreach_mul | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 205 | `aten._foreach_mul.List_out` | _foreach_mul | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 206 | `aten._foreach_mul.Scalar` | _foreach_mul | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 207 | `aten._foreach_mul.ScalarList` | _foreach_mul | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 208 | `aten._foreach_mul.ScalarList_out` | _foreach_mul | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 209 | `aten._foreach_mul.Scalar_out` | _foreach_mul | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 210 | `aten._foreach_mul.Tensor` | _foreach_mul | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 211 | `aten._foreach_mul.Tensor_out` | _foreach_mul | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 212 | `aten._foreach_mul_.List` | _foreach_mul_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 213 | `aten._foreach_mul_.Scalar` | _foreach_mul_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 214 | `aten._foreach_mul_.ScalarList` | _foreach_mul_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 215 | `aten._foreach_mul_.Tensor` | _foreach_mul_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 216 | `aten._foreach_neg.default` | _foreach_neg | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 217 | `aten._foreach_neg.out` | _foreach_neg | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 218 | `aten._foreach_neg_.default` | _foreach_neg_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 219 | `aten._foreach_pow.List` | _foreach_pow | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 220 | `aten._foreach_pow.List_out` | _foreach_pow | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 221 | `aten._foreach_pow.Scalar` | _foreach_pow | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 222 | `aten._foreach_pow.ScalarAndTensor` | _foreach_pow | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 223 | `aten._foreach_pow.ScalarList` | _foreach_pow | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 224 | `aten._foreach_pow.ScalarList_out` | _foreach_pow | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 225 | `aten._foreach_pow.Scalar_out` | _foreach_pow | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 226 | `aten._foreach_pow_.List` | _foreach_pow_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 227 | `aten._foreach_pow_.Scalar` | _foreach_pow_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 228 | `aten._foreach_pow_.ScalarList` | _foreach_pow_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 229 | `aten._foreach_reciprocal.default` | _foreach_reciprocal | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 230 | `aten._foreach_reciprocal.out` | _foreach_reciprocal | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 231 | `aten._foreach_reciprocal_.default` | _foreach_reciprocal_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 232 | `aten._foreach_round.default` | _foreach_round | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 233 | `aten._foreach_round.out` | _foreach_round | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 234 | `aten._foreach_round_.default` | _foreach_round_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 235 | `aten._foreach_rsqrt.default` | _foreach_rsqrt | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 236 | `aten._foreach_rsqrt.out` | _foreach_rsqrt | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 237 | `aten._foreach_rsqrt_.default` | _foreach_rsqrt_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 238 | `aten._foreach_sigmoid.default` | _foreach_sigmoid | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 239 | `aten._foreach_sigmoid.out` | _foreach_sigmoid | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 240 | `aten._foreach_sigmoid_.default` | _foreach_sigmoid_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 241 | `aten._foreach_sign.default` | _foreach_sign | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 242 | `aten._foreach_sign.out` | _foreach_sign | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 243 | `aten._foreach_sign_.default` | _foreach_sign_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 244 | `aten._foreach_sin.default` | _foreach_sin | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 245 | `aten._foreach_sin.out` | _foreach_sin | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 246 | `aten._foreach_sin_.default` | _foreach_sin_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 247 | `aten._foreach_sinh.default` | _foreach_sinh | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 248 | `aten._foreach_sinh.out` | _foreach_sinh | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 249 | `aten._foreach_sinh_.default` | _foreach_sinh_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 250 | `aten._foreach_sqrt.default` | _foreach_sqrt | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 251 | `aten._foreach_sqrt.out` | _foreach_sqrt | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 252 | `aten._foreach_sqrt_.default` | _foreach_sqrt_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 253 | `aten._foreach_sub.List` | _foreach_sub | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 254 | `aten._foreach_sub.List_out` | _foreach_sub | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 255 | `aten._foreach_sub.Scalar` | _foreach_sub | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 256 | `aten._foreach_sub.ScalarList` | _foreach_sub | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 257 | `aten._foreach_sub.ScalarList_out` | _foreach_sub | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 258 | `aten._foreach_sub.Scalar_out` | _foreach_sub | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 259 | `aten._foreach_sub_.List` | _foreach_sub_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 260 | `aten._foreach_sub_.Scalar` | _foreach_sub_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 261 | `aten._foreach_sub_.ScalarList` | _foreach_sub_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 262 | `aten._foreach_tan.default` | _foreach_tan | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 263 | `aten._foreach_tan.out` | _foreach_tan | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 264 | `aten._foreach_tan_.default` | _foreach_tan_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 265 | `aten._foreach_tanh.default` | _foreach_tanh | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 266 | `aten._foreach_tanh.out` | _foreach_tanh | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 267 | `aten._foreach_tanh_.default` | _foreach_tanh_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 268 | `aten._foreach_trunc.default` | _foreach_trunc | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 269 | `aten._foreach_trunc.out` | _foreach_trunc | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 270 | `aten._foreach_trunc_.default` | _foreach_trunc_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 271 | `aten._foreach_zero.default` | _foreach_zero | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 272 | `aten._foreach_zero.out` | _foreach_zero | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 273 | `aten._foreach_zero_.default` | _foreach_zero_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 274 | `aten.abs.default` | abs | Elementwise | unary | number | abs | 1 | 1 |  | 是 |
| 275 | `aten.abs.out` | abs | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 276 | `aten.abs_.default` | abs_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 277 | `aten.absolute.default` | abs | Elementwise | unary | number | abs | 1 | 1 |  | 是 |
| 278 | `aten.absolute.out` | absolute | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 279 | `aten.absolute_.default` | absolute_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 280 | `aten.acos.Scalar` | acos | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 281 | `aten.acos.complex` | acos | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 282 | `aten.acos.default` | acos | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 283 | `aten.acos.float` | acos | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 284 | `aten.acos.int` | acos | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 285 | `aten.acos.out` | acos | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 286 | `aten.acos_.default` | acos_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 287 | `aten.acosh.Scalar` | acosh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 288 | `aten.acosh.complex` | acosh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 289 | `aten.acosh.default` | acosh | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 290 | `aten.acosh.float` | acosh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 291 | `aten.acosh.int` | acosh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 292 | `aten.acosh.out` | acosh | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 293 | `aten.acosh_.default` | acosh_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 294 | `aten.add.Scalar` | add | Elementwise | scalar | real | same | 1 | 1 |  | 是 |
| 295 | `aten.add.Scalar_out` | add | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 296 | `aten.add.Tensor` | add | Elementwise | binary | number | same | 2 | 1 |  | 是 |
| 297 | `aten.add.complex` | add | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 298 | `aten.add.complex_float` | add | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 299 | `aten.add.complex_int` | add | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 300 | `aten.add.default` | add | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 301 | `aten.add.float` | add | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 302 | `aten.add.float_complex` | add | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 303 | `aten.add.float_int` | add | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 304 | `aten.add.int` | add | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 305 | `aten.add.int_complex` | add | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 306 | `aten.add.int_float` | add | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 307 | `aten.add.out` | add | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 308 | `aten.add.str` | add | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 309 | `aten.add.t` | add | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 310 | `aten.add_.Scalar` | add_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 311 | `aten.add_.Tensor` | add_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 312 | `aten.add_.t` | add_ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 313 | `aten.addcdiv.default` | addcdiv | Elementwise | ternary | float | same | 3 | 1 |  | 是 |
| 314 | `aten.addcdiv.out` | addcdiv | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 315 | `aten.addcdiv_.default` | addcdiv_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 316 | `aten.addcmul.default` | addcmul | Elementwise | ternary | float | same | 3 | 1 |  | 是 |
| 317 | `aten.addcmul.out` | addcmul | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 318 | `aten.addcmul_.default` | addcmul_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 319 | `aten.angle.Scalar` | angle | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 320 | `aten.angle.complex` | angle | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 321 | `aten.angle.default` | angle | Elementwise | unary | inexact | real | 1 | 1 |  | 是 |
| 322 | `aten.angle.float` | angle | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 323 | `aten.angle.int` | angle | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 324 | `aten.angle.out` | angle | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 325 | `aten.arccos.default` | arccos | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 326 | `aten.arccos.out` | arccos | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 327 | `aten.arccos_.default` | arccos_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 328 | `aten.arccosh.default` | arccosh | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 329 | `aten.arccosh.out` | arccosh | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 330 | `aten.arccosh_.default` | arccosh_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 331 | `aten.arcsin.default` | arcsin | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 332 | `aten.arcsin.out` | arcsin | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 333 | `aten.arcsin_.default` | arcsin_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 334 | `aten.arcsinh.default` | arcsinh | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 335 | `aten.arcsinh.out` | arcsinh | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 336 | `aten.arcsinh_.default` | arcsinh_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 337 | `aten.arctan.default` | arctan | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 338 | `aten.arctan.out` | arctan | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 339 | `aten.arctan2.default` | arctan2 | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 340 | `aten.arctan2.out` | arctan2 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 341 | `aten.arctan2_.default` | arctan2_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 342 | `aten.arctan_.default` | arctan_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 343 | `aten.arctanh.default` | arctanh | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 344 | `aten.arctanh.out` | arctanh | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 345 | `aten.arctanh_.default` | arctanh_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 346 | `aten.asin.Scalar` | asin | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 347 | `aten.asin.complex` | asin | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 348 | `aten.asin.default` | asin | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 349 | `aten.asin.float` | asin | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 350 | `aten.asin.int` | asin | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 351 | `aten.asin.out` | asin | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 352 | `aten.asin_.default` | asin_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 353 | `aten.asinh.Scalar` | asinh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 354 | `aten.asinh.complex` | asinh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 355 | `aten.asinh.default` | asinh | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 356 | `aten.asinh.float` | asinh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 357 | `aten.asinh.int` | asinh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 358 | `aten.asinh.out` | asinh | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 359 | `aten.asinh_.default` | asinh_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 360 | `aten.atan.Scalar` | atan | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 361 | `aten.atan.complex` | atan | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 362 | `aten.atan.default` | atan | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 363 | `aten.atan.float` | atan | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 364 | `aten.atan.int` | atan | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 365 | `aten.atan.out` | atan | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 366 | `aten.atan2.Scalar_Scalar` | atan2 | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 367 | `aten.atan2.default` | atan2 | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 368 | `aten.atan2.float` | atan2 | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 369 | `aten.atan2.float_int` | atan2 | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 370 | `aten.atan2.int` | atan2 | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 371 | `aten.atan2.int_float` | atan2 | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 372 | `aten.atan2.out` | atan2 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 373 | `aten.atan2_.default` | atan2_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 374 | `aten.atan_.default` | atan_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 375 | `aten.atanh.Scalar` | atanh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 376 | `aten.atanh.complex` | atanh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 377 | `aten.atanh.default` | atanh | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 378 | `aten.atanh.float` | atanh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 379 | `aten.atanh.int` | atanh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 380 | `aten.atanh.out` | atanh | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 381 | `aten.atanh_.default` | atanh_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 382 | `aten.bitwise_and.Scalar` | bitwise_and | Elementwise | scalar | integral | same | 1 | 1 |  | 是 |
| 383 | `aten.bitwise_and.Scalar_Tensor` | bitwise_and | Elementwise | scalar_left | integral | same | 1 | 1 |  | 是 |
| 384 | `aten.bitwise_and.Scalar_Tensor_out` | bitwise_and | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 385 | `aten.bitwise_and.Scalar_out` | bitwise_and | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 386 | `aten.bitwise_and.Tensor` | bitwise_and | Elementwise | binary | integral_bool | same | 2 | 1 |  | 是 |
| 387 | `aten.bitwise_and.Tensor_out` | bitwise_and | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 388 | `aten.bitwise_and_.Scalar` | bitwise_and_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 389 | `aten.bitwise_and_.Tensor` | bitwise_and_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 390 | `aten.bitwise_left_shift.Scalar_Tensor` | bitwise_lshift | Elementwise | scalar_left | integral | same | 1 | 1 |  | 是 |
| 391 | `aten.bitwise_left_shift.Scalar_Tensor_out` | bitwise_left_shift | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 392 | `aten.bitwise_left_shift.Tensor` | bitwise_lshift | Elementwise | binary | integral | same | 2 | 1 |  | 是 |
| 393 | `aten.bitwise_left_shift.Tensor_Scalar` | bitwise_lshift | Elementwise | scalar | integral | same | 1 | 1 |  | 是 |
| 394 | `aten.bitwise_left_shift.Tensor_Scalar_out` | bitwise_left_shift | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 395 | `aten.bitwise_left_shift.Tensor_out` | bitwise_left_shift | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 396 | `aten.bitwise_left_shift_.Tensor` | bitwise_left_shift_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 397 | `aten.bitwise_left_shift_.Tensor_Scalar` | bitwise_left_shift_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 398 | `aten.bitwise_not.default` | bitwise_not | Elementwise | unary | integral_bool | same | 1 | 1 |  | 是 |
| 399 | `aten.bitwise_not.out` | bitwise_not | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 400 | `aten.bitwise_not_.default` | bitwise_not_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 401 | `aten.bitwise_or.Scalar` | bitwise_or | Elementwise | scalar | integral | same | 1 | 1 |  | 是 |
| 402 | `aten.bitwise_or.Scalar_Tensor` | bitwise_or | Elementwise | scalar_left | integral | same | 1 | 1 |  | 是 |
| 403 | `aten.bitwise_or.Scalar_Tensor_out` | bitwise_or | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 404 | `aten.bitwise_or.Scalar_out` | bitwise_or | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 405 | `aten.bitwise_or.Tensor` | bitwise_or | Elementwise | binary | integral_bool | same | 2 | 1 |  | 是 |
| 406 | `aten.bitwise_or.Tensor_out` | bitwise_or | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 407 | `aten.bitwise_or_.Scalar` | bitwise_or_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 408 | `aten.bitwise_or_.Tensor` | bitwise_or_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 409 | `aten.bitwise_right_shift.Scalar_Tensor` | bitwise_rshift | Elementwise | scalar_left | integral | same | 1 | 1 |  | 是 |
| 410 | `aten.bitwise_right_shift.Scalar_Tensor_out` | bitwise_right_shift | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 411 | `aten.bitwise_right_shift.Tensor` | bitwise_rshift | Elementwise | binary | integral | same | 2 | 1 |  | 是 |
| 412 | `aten.bitwise_right_shift.Tensor_Scalar` | bitwise_rshift | Elementwise | scalar | integral | same | 1 | 1 |  | 是 |
| 413 | `aten.bitwise_right_shift.Tensor_Scalar_out` | bitwise_right_shift | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 414 | `aten.bitwise_right_shift.Tensor_out` | bitwise_right_shift | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 415 | `aten.bitwise_right_shift_.Tensor` | bitwise_right_shift_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 416 | `aten.bitwise_right_shift_.Tensor_Scalar` | bitwise_right_shift_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 417 | `aten.bitwise_xor.Scalar` | bitwise_xor | Elementwise | scalar | integral | same | 1 | 1 |  | 是 |
| 418 | `aten.bitwise_xor.Scalar_Tensor` | bitwise_xor | Elementwise | scalar_left | integral | same | 1 | 1 |  | 是 |
| 419 | `aten.bitwise_xor.Scalar_Tensor_out` | bitwise_xor | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 420 | `aten.bitwise_xor.Scalar_out` | bitwise_xor | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 421 | `aten.bitwise_xor.Tensor` | bitwise_xor | Elementwise | binary | integral_bool | same | 2 | 1 |  | 是 |
| 422 | `aten.bitwise_xor.Tensor_out` | bitwise_xor | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 423 | `aten.bitwise_xor_.Scalar` | bitwise_xor_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 424 | `aten.bitwise_xor_.Tensor` | bitwise_xor_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 425 | `aten.ceil.Scalar` | ceil | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 426 | `aten.ceil.default` | ceil | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 427 | `aten.ceil.float` | ceil | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 428 | `aten.ceil.int` | ceil | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 429 | `aten.ceil.out` | ceil | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 430 | `aten.ceil_.default` | ceil_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 431 | `aten.celu.default` | celu | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 432 | `aten.celu.out` | celu | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 433 | `aten.celu_.default` | celu_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 434 | `aten.clamp.Tensor` | clamp | Elementwise | ternary | real | same | 3 | 1 |  | 是 |
| 435 | `aten.clamp.Tensor_out` | clamp | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 436 | `aten.clamp.default` | clamp | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 437 | `aten.clamp.out` | clamp | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 438 | `aten.clamp_.Tensor` | clamp_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 439 | `aten.clamp_.default` | clamp_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 440 | `aten.clamp_max.Tensor` | clamp_max | Elementwise | binary | real | same | 2 | 1 |  | 是 |
| 441 | `aten.clamp_max.Tensor_out` | clamp_max | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 442 | `aten.clamp_max.default` | clamp_max | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 443 | `aten.clamp_max.out` | clamp_max | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 444 | `aten.clamp_max_.Tensor` | clamp_max_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 445 | `aten.clamp_max_.default` | clamp_max_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 446 | `aten.clamp_min.Tensor` | clamp_min | Elementwise | binary | real | same | 2 | 1 |  | 是 |
| 447 | `aten.clamp_min.Tensor_out` | clamp_min | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 448 | `aten.clamp_min.default` | clamp_min | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 449 | `aten.clamp_min.out` | clamp_min | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 450 | `aten.clamp_min_.Tensor` | clamp_min_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 451 | `aten.clamp_min_.default` | clamp_min_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 452 | `aten.clip.Tensor` | clip | Elementwise | ternary | real | same | 3 | 1 |  | 是 |
| 453 | `aten.clip.Tensor_out` | clip | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 454 | `aten.clip.default` | clip | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 455 | `aten.clip.out` | clip | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 456 | `aten.clip_.Tensor` | clip_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 457 | `aten.clip_.default` | clip_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 458 | `aten.complex.default` | complex | Elementwise | — | 参考 T15（CPU/packet） | — | — | — | — | 否 |
| 459 | `aten.complex.out` | complex | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 460 | `aten.conj.default` | conj | Elementwise | unary | number | same | 1 | 1 |  | 是 |
| 461 | `aten.conj_physical.default` | conj_physical | Elementwise | unary | number | same | 1 | 1 |  | 是 |
| 462 | `aten.conj_physical.out` | conj_physical | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 463 | `aten.conj_physical_.default` | conj_physical_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 464 | `aten.copysign.Scalar` | copysign | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 465 | `aten.copysign.Scalar_out` | copysign | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 466 | `aten.copysign.Tensor` | copysign | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 467 | `aten.copysign.default` | copysign | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 468 | `aten.copysign.float` | copysign | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 469 | `aten.copysign.float_int` | copysign | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 470 | `aten.copysign.int` | copysign | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 471 | `aten.copysign.int_float` | copysign | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 472 | `aten.copysign.out` | copysign | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 473 | `aten.copysign_.Scalar` | copysign_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 474 | `aten.copysign_.Tensor` | copysign_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 475 | `aten.cos.Scalar` | cos | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 476 | `aten.cos.complex` | cos | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 477 | `aten.cos.default` | cos | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 478 | `aten.cos.float` | cos | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 479 | `aten.cos.int` | cos | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 480 | `aten.cos.out` | cos | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 481 | `aten.cos_.default` | cos_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 482 | `aten.cosh.Scalar` | cosh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 483 | `aten.cosh.complex` | cosh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 484 | `aten.cosh.default` | cosh | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 485 | `aten.cosh.float` | cosh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 486 | `aten.cosh.int` | cosh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 487 | `aten.cosh.out` | cosh | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 488 | `aten.cosh_.default` | cosh_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 489 | `aten.deg2rad.default` | deg2rad | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 490 | `aten.deg2rad.out` | deg2rad | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 491 | `aten.deg2rad_.default` | deg2rad_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 492 | `aten.digamma.default` | digamma | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 493 | `aten.digamma.out` | digamma | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 494 | `aten.digamma_.default` | digamma_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 495 | `aten.div.Scalar` | div | Elementwise | scalar | real | division | 1 | 1 |  | 是 |
| 496 | `aten.div.Scalar_mode` | div | Elementwise | scalar | real | same | 1 | 1 |  | 是 |
| 497 | `aten.div.Scalar_mode_out` | div | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 498 | `aten.div.Scalar_out` | div | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 499 | `aten.div.Tensor` | div | Elementwise | binary | number | division | 2 | 1 |  | 是 |
| 500 | `aten.div.Tensor_mode` | div | Elementwise | binary | real | same | 2 | 1 |  | 是 |
| 501 | `aten.div.complex` | div | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 502 | `aten.div.default` | div | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 503 | `aten.div.float` | div | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 504 | `aten.div.int` | div | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 505 | `aten.div.out` | div | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 506 | `aten.div.out_mode` | div | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 507 | `aten.div_.Scalar` | div_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 508 | `aten.div_.Scalar_mode` | div_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 509 | `aten.div_.Tensor` | div_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 510 | `aten.div_.Tensor_mode` | div_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 511 | `aten.divide.Scalar` | divide | Elementwise | scalar | real | division | 1 | 1 |  | 是 |
| 512 | `aten.divide.Scalar_mode` | divide | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 513 | `aten.divide.Tensor` | divide | Elementwise | binary | number | division | 2 | 1 |  | 是 |
| 514 | `aten.divide.Tensor_mode` | divide | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 515 | `aten.divide.out` | divide | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 516 | `aten.divide.out_mode` | divide | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 517 | `aten.divide_.Scalar` | divide_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 518 | `aten.divide_.Scalar_mode` | divide_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 519 | `aten.divide_.Tensor` | divide_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 520 | `aten.divide_.Tensor_mode` | divide_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 521 | `aten.elu.default` | elu | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 522 | `aten.elu.out` | elu | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 523 | `aten.elu_.default` | elu_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 524 | `aten.eq.Scalar` | eq | Elementwise | scalar | real_bool | bool | 1 | 1 |  | 是 |
| 525 | `aten.eq.Scalar_out` | eq | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 526 | `aten.eq.Tensor` | eq | Elementwise | binary | all | bool | 2 | 1 |  | 是 |
| 527 | `aten.eq.Tensor_list` | eq | Elementwise | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 528 | `aten.eq.Tensor_out` | eq | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 529 | `aten.eq.bool` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 530 | `aten.eq.bool_list` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 531 | `aten.eq.complex` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 532 | `aten.eq.complex_float` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 533 | `aten.eq.default` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 534 | `aten.eq.device` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 535 | `aten.eq.enum` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 536 | `aten.eq.float` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 537 | `aten.eq.float_complex` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 538 | `aten.eq.float_int` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 539 | `aten.eq.float_list` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 540 | `aten.eq.int` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 541 | `aten.eq.int_float` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 542 | `aten.eq.int_list` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 543 | `aten.eq.str` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 544 | `aten.eq.str_list` | eq | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 545 | `aten.eq_.Scalar` | eq_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 546 | `aten.eq_.Tensor` | eq_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 547 | `aten.erf.Scalar` | erf | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 548 | `aten.erf.default` | erf | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 549 | `aten.erf.float` | erf | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 550 | `aten.erf.int` | erf | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 551 | `aten.erf.out` | erf | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 552 | `aten.erf_.default` | erf_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 553 | `aten.erfc.Scalar` | erfc | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 554 | `aten.erfc.default` | erfc | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 555 | `aten.erfc.float` | erfc | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 556 | `aten.erfc.int` | erfc | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 557 | `aten.erfc.out` | erfc | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 558 | `aten.erfc_.default` | erfc_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 559 | `aten.erfinv.default` | erfinv | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 560 | `aten.erfinv.out` | erfinv | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 561 | `aten.erfinv_.default` | erfinv_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 562 | `aten.exp.Scalar` | exp | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 563 | `aten.exp.complex` | exp | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 564 | `aten.exp.default` | exp | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 565 | `aten.exp.float` | exp | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 566 | `aten.exp.int` | exp | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 567 | `aten.exp.out` | exp | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 568 | `aten.exp2.default` | exp2 | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 569 | `aten.exp2.out` | exp2 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 570 | `aten.exp2_.default` | exp2_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 571 | `aten.exp_.default` | exp_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 572 | `aten.expm1.Scalar` | expm1 | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 573 | `aten.expm1.default` | expm1 | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 574 | `aten.expm1.float` | expm1 | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 575 | `aten.expm1.int` | expm1 | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 576 | `aten.expm1.out` | expm1 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 577 | `aten.expm1_.default` | expm1_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 578 | `aten.fill.Scalar` | fill | Elementwise | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 579 | `aten.fill.Scalar_out` | fill | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 580 | `aten.fill.Tensor` | fill | Elementwise | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 581 | `aten.fill.Tensor_out` | fill | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 582 | `aten.fill_.Scalar` | fill_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 583 | `aten.fill_.Tensor` | fill_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 584 | `aten.fix.default` | fix | Elementwise | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 585 | `aten.fix.out` | fix | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 586 | `aten.fix_.default` | fix_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 587 | `aten.float_power.Scalar` | float_power | Elementwise | scalar_left | number | float_power | 1 | 1 |  | 是 |
| 588 | `aten.float_power.Scalar_out` | float_power | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 589 | `aten.float_power.Tensor_Scalar` | float_power | Elementwise | scalar | number | float_power | 1 | 1 |  | 是 |
| 590 | `aten.float_power.Tensor_Scalar_out` | float_power | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 591 | `aten.float_power.Tensor_Tensor` | float_power | Elementwise | binary | number | float_power | 2 | 1 |  | 是 |
| 592 | `aten.float_power.Tensor_Tensor_out` | float_power | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 593 | `aten.float_power_.Scalar` | float_power_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 594 | `aten.float_power_.Tensor` | float_power_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 595 | `aten.floor.Scalar` | floor | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 596 | `aten.floor.default` | floor | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 597 | `aten.floor.float` | floor | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 598 | `aten.floor.int` | floor | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 599 | `aten.floor.out` | floor | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 600 | `aten.floor_.default` | floor_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 601 | `aten.floor_divide.Scalar` | floor_divide | Elementwise | scalar | real | same | 1 | 1 |  | 是 |
| 602 | `aten.floor_divide.Scalar_out` | floor_divide | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 603 | `aten.floor_divide.default` | floor_divide | Elementwise | binary | real | same | 2 | 1 |  | 是 |
| 604 | `aten.floor_divide.out` | floor_divide | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 605 | `aten.floor_divide_.Scalar` | floor_divide_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 606 | `aten.floor_divide_.Tensor` | floor_divide_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 607 | `aten.fmax.default` | fmax | Elementwise | binary | real | same | 2 | 1 |  | 是 |
| 608 | `aten.fmax.out` | fmax | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 609 | `aten.fmin.default` | fmin | Elementwise | binary | real | same | 2 | 1 |  | 是 |
| 610 | `aten.fmin.out` | fmin | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 611 | `aten.fmod.Scalar` | fmod | Elementwise | scalar | real | same | 1 | 1 |  | 是 |
| 612 | `aten.fmod.Scalar_out` | fmod | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 613 | `aten.fmod.Tensor` | fmod | Elementwise | binary | real | same | 2 | 1 |  | 是 |
| 614 | `aten.fmod.Tensor_out` | fmod | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 615 | `aten.fmod.default` | fmod | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 616 | `aten.fmod.float` | fmod | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 617 | `aten.fmod.float_int` | fmod | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 618 | `aten.fmod.int` | fmod | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 619 | `aten.fmod.int_float` | fmod | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 620 | `aten.fmod_.Scalar` | fmod_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 621 | `aten.fmod_.Tensor` | fmod_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 622 | `aten.frac.default` | frac | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 623 | `aten.frac.out` | frac | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 624 | `aten.frac_.default` | frac_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 625 | `aten.frexp.Tensor` | frexp | Elementwise | unary | float | same | 1 | 2 | exponent | 是 |
| 626 | `aten.frexp.Tensor_out` | frexp | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 627 | `aten.frexp.default` | frexp | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 628 | `aten.gcd.default` | gcd | Elementwise | binary | integral | same | 2 | 1 |  | 是 |
| 629 | `aten.gcd.int` | gcd | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 630 | `aten.gcd.out` | gcd | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 631 | `aten.gcd_.default` | gcd_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 632 | `aten.ge.Scalar` | ge | Elementwise | scalar | real_bool | bool | 1 | 1 |  | 是 |
| 633 | `aten.ge.Scalar_out` | ge | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 634 | `aten.ge.Tensor` | ge | Elementwise | binary | real_bool | bool | 2 | 1 |  | 是 |
| 635 | `aten.ge.Tensor_out` | ge | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 636 | `aten.ge.default` | ge | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 637 | `aten.ge.float` | ge | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 638 | `aten.ge.float_int` | ge | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 639 | `aten.ge.int` | ge | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 640 | `aten.ge.int_float` | ge | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 641 | `aten.ge.str` | ge | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 642 | `aten.ge_.Scalar` | ge_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 643 | `aten.ge_.Tensor` | ge_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 644 | `aten.gelu.default` | gelu | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 645 | `aten.gelu.out` | gelu | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 646 | `aten.gelu_.default` | gelu_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 647 | `aten.gelu_backward.default` | gelu_backward | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 648 | `aten.glu.default` | glu | Elementwise | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 649 | `aten.glu.out` | glu | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 650 | `aten.greater.Scalar` | greater | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 651 | `aten.greater.Scalar_out` | greater | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 652 | `aten.greater.Tensor` | greater | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 653 | `aten.greater.Tensor_out` | greater | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 654 | `aten.greater_.Scalar` | greater_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 655 | `aten.greater_.Tensor` | greater_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 656 | `aten.greater_equal.Scalar` | greater_equal | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 657 | `aten.greater_equal.Scalar_out` | greater_equal | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 658 | `aten.greater_equal.Tensor` | greater_equal | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 659 | `aten.greater_equal.Tensor_out` | greater_equal | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 660 | `aten.greater_equal_.Scalar` | greater_equal_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 661 | `aten.greater_equal_.Tensor` | greater_equal_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 662 | `aten.gt.Scalar` | gt | Elementwise | scalar | real_bool | bool | 1 | 1 |  | 是 |
| 663 | `aten.gt.Scalar_out` | gt | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 664 | `aten.gt.Tensor` | gt | Elementwise | binary | real_bool | bool | 2 | 1 |  | 是 |
| 665 | `aten.gt.Tensor_out` | gt | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 666 | `aten.gt.default` | gt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 667 | `aten.gt.float` | gt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 668 | `aten.gt.float_int` | gt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 669 | `aten.gt.int` | gt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 670 | `aten.gt.int_float` | gt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 671 | `aten.gt.str` | gt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 672 | `aten.gt_.Scalar` | gt_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 673 | `aten.gt_.Tensor` | gt_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 674 | `aten.hardshrink.default` | hardshrink | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 675 | `aten.hardshrink.out` | hardshrink | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 676 | `aten.hardsigmoid.default` | hardsigmoid | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 677 | `aten.hardsigmoid.out` | hardsigmoid | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 678 | `aten.hardsigmoid_.default` | hardsigmoid_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 679 | `aten.hardswish.default` | hardswish | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 680 | `aten.hardswish.out` | hardswish | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 681 | `aten.hardswish_.default` | hardswish_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 682 | `aten.hardtanh.default` | hardtanh | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 683 | `aten.hardtanh.out` | hardtanh | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 684 | `aten.hardtanh_.default` | hardtanh_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 685 | `aten.heaviside.default` | heaviside | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 686 | `aten.heaviside.out` | heaviside | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 687 | `aten.heaviside_.default` | heaviside_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 688 | `aten.hypot.default` | hypot | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 689 | `aten.hypot.out` | hypot | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 690 | `aten.hypot_.default` | hypot_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 691 | `aten.i0.default` | i0 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 692 | `aten.i0.out` | i0 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 693 | `aten.i0_.default` | i0_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 694 | `aten.igamma.default` | igamma | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 695 | `aten.igamma.out` | igamma | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 696 | `aten.igamma_.default` | igamma_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 697 | `aten.igammac.default` | igammac | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 698 | `aten.igammac.out` | igammac | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 699 | `aten.igammac_.default` | igammac_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 700 | `aten.imag.default` | imag | Elementwise | unary | complex | real | 1 | 1 |  | 是 |
| 701 | `aten.isclose.default` | isclose | Elementwise | binary | float | bool | 2 | 1 |  | 是 |
| 702 | `aten.isfinite.complex` | isfinite | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 703 | `aten.isfinite.default` | isfinite | Elementwise | unary | all | bool | 1 | 1 |  | 是 |
| 704 | `aten.isfinite.float` | isfinite | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 705 | `aten.isinf.complex` | isinf | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 706 | `aten.isinf.default` | isinf | Elementwise | unary | all | bool | 1 | 1 |  | 是 |
| 707 | `aten.isinf.float` | isinf | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 708 | `aten.isinf.out` | isinf | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 709 | `aten.isnan.complex` | isnan | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 710 | `aten.isnan.default` | isnan | Elementwise | unary | all | bool | 1 | 1 |  | 是 |
| 711 | `aten.isnan.float` | isnan | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 712 | `aten.isnan.out` | isnan | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 713 | `aten.isneginf.default` | isneginf | Elementwise | unary | real | bool | 1 | 1 |  | 是 |
| 714 | `aten.isneginf.out` | isneginf | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 715 | `aten.isposinf.default` | isposinf | Elementwise | unary | real | bool | 1 | 1 |  | 是 |
| 716 | `aten.isposinf.out` | isposinf | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 717 | `aten.isreal.default` | isreal | Elementwise | unary | all | bool | 1 | 1 |  | 是 |
| 718 | `aten.lcm.default` | lcm | Elementwise | binary | integral | same | 2 | 1 |  | 是 |
| 719 | `aten.lcm.out` | lcm | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 720 | `aten.lcm_.default` | lcm_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 721 | `aten.ldexp.Tensor` | ldexp | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 722 | `aten.ldexp.default` | ldexp | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 723 | `aten.ldexp.out` | ldexp | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 724 | `aten.ldexp_.default` | ldexp_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 725 | `aten.le.Scalar` | le | Elementwise | scalar | real_bool | bool | 1 | 1 |  | 是 |
| 726 | `aten.le.Scalar_out` | le | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 727 | `aten.le.Tensor` | le | Elementwise | binary | real_bool | bool | 2 | 1 |  | 是 |
| 728 | `aten.le.Tensor_out` | le | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 729 | `aten.le.default` | le | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 730 | `aten.le.float` | le | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 731 | `aten.le.float_int` | le | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 732 | `aten.le.int` | le | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 733 | `aten.le.int_float` | le | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 734 | `aten.le.str` | le | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 735 | `aten.le_.Scalar` | le_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 736 | `aten.le_.Tensor` | le_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 737 | `aten.leaky_relu.default` | leaky_relu | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 738 | `aten.leaky_relu.out` | leaky_relu | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 739 | `aten.leaky_relu_.default` | leaky_relu_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 740 | `aten.lerp.Scalar` | lerp | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 741 | `aten.lerp.Scalar_out` | lerp | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 742 | `aten.lerp.Tensor` | lerp | Elementwise | ternary | float | same | 3 | 1 |  | 是 |
| 743 | `aten.lerp.Tensor_out` | lerp | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 744 | `aten.lerp_.Scalar` | lerp_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 745 | `aten.lerp_.Tensor` | lerp_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 746 | `aten.less.Scalar` | less | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 747 | `aten.less.Scalar_out` | less | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 748 | `aten.less.Tensor` | less | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 749 | `aten.less.Tensor_out` | less | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 750 | `aten.less_.Scalar` | less_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 751 | `aten.less_.Tensor` | less_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 752 | `aten.less_equal.Scalar` | less_equal | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 753 | `aten.less_equal.Scalar_out` | less_equal | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 754 | `aten.less_equal.Tensor` | less_equal | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 755 | `aten.less_equal.Tensor_out` | less_equal | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 756 | `aten.less_equal_.Scalar` | less_equal_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 757 | `aten.less_equal_.Tensor` | less_equal_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 758 | `aten.lgamma.Scalar` | lgamma | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 759 | `aten.lgamma.default` | lgamma | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 760 | `aten.lgamma.float` | lgamma | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 761 | `aten.lgamma.int` | lgamma | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 762 | `aten.lgamma.out` | lgamma | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 763 | `aten.lgamma_.default` | lgamma_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 764 | `aten.log.Scalar` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 765 | `aten.log.Scalar_Scalar` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 766 | `aten.log.complex` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 767 | `aten.log.complex_complex` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 768 | `aten.log.complex_float` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 769 | `aten.log.complex_int` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 770 | `aten.log.default` | log | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 771 | `aten.log.float` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 772 | `aten.log.float_complex` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 773 | `aten.log.float_float` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 774 | `aten.log.float_int` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 775 | `aten.log.int` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 776 | `aten.log.int_complex` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 777 | `aten.log.int_float` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 778 | `aten.log.int_int` | log | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 779 | `aten.log.out` | log | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 780 | `aten.log10.Scalar` | log10 | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 781 | `aten.log10.complex` | log10 | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 782 | `aten.log10.default` | log10 | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 783 | `aten.log10.float` | log10 | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 784 | `aten.log10.int` | log10 | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 785 | `aten.log10.out` | log10 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 786 | `aten.log10_.default` | log10_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 787 | `aten.log1p.Scalar` | log1p | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 788 | `aten.log1p.default` | log1p | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 789 | `aten.log1p.float` | log1p | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 790 | `aten.log1p.int` | log1p | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 791 | `aten.log1p.out` | log1p | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 792 | `aten.log1p_.default` | log1p_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 793 | `aten.log2.default` | log2 | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 794 | `aten.log2.out` | log2 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 795 | `aten.log2_.default` | log2_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 796 | `aten.log_.default` | log_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 797 | `aten.log_sigmoid.default` | logsigmoid | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 798 | `aten.log_sigmoid.out` | log_sigmoid | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 799 | `aten.logaddexp.default` | logaddexp | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 800 | `aten.logaddexp.out` | logaddexp | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 801 | `aten.logaddexp2.default` | logaddexp2 | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 802 | `aten.logaddexp2.out` | logaddexp2 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 803 | `aten.logical_and.default` | logical_and | Elementwise | binary | all | bool | 2 | 1 |  | 是 |
| 804 | `aten.logical_and.out` | logical_and | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 805 | `aten.logical_and_.default` | logical_and_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 806 | `aten.logical_not.default` | logical_not | Elementwise | unary | all | bool | 1 | 1 |  | 是 |
| 807 | `aten.logical_not.out` | logical_not | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 808 | `aten.logical_not_.default` | logical_not_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 809 | `aten.logical_or.default` | logical_or | Elementwise | binary | all | bool | 2 | 1 |  | 是 |
| 810 | `aten.logical_or.out` | logical_or | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 811 | `aten.logical_or_.default` | logical_or_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 812 | `aten.logical_xor.default` | logical_xor | Elementwise | binary | all | bool | 2 | 1 |  | 是 |
| 813 | `aten.logical_xor.out` | logical_xor | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 814 | `aten.logical_xor_.default` | logical_xor_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 815 | `aten.logit.default` | logit | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 816 | `aten.logit.out` | logit | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 817 | `aten.logit_.default` | logit_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 818 | `aten.logit_backward.default` | logit_backward | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 819 | `aten.lt.Scalar` | lt | Elementwise | scalar | real_bool | bool | 1 | 1 |  | 是 |
| 820 | `aten.lt.Scalar_out` | lt | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 821 | `aten.lt.Tensor` | lt | Elementwise | binary | real_bool | bool | 2 | 1 |  | 是 |
| 822 | `aten.lt.Tensor_out` | lt | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 823 | `aten.lt.default` | lt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 824 | `aten.lt.float` | lt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 825 | `aten.lt.float_int` | lt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 826 | `aten.lt.int` | lt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 827 | `aten.lt.int_float` | lt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 828 | `aten.lt.str` | lt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 829 | `aten.lt_.Scalar` | lt_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 830 | `aten.lt_.Tensor` | lt_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 831 | `aten.masked_fill.Scalar` | masked_fill | Elementwise | masked | float | same | 2 | 1 |  | 是 |
| 832 | `aten.masked_fill.Scalar_out` | masked_fill | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 833 | `aten.masked_fill.Tensor` | masked_fill | Elementwise | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 834 | `aten.masked_fill.Tensor_out` | masked_fill | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 835 | `aten.masked_fill_.Scalar` | masked_fill_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 836 | `aten.masked_fill_.Tensor` | masked_fill_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 837 | `aten.max.other` | max | Elementwise | binary | real | same | 2 | 1 |  | 是 |
| 838 | `aten.maximum.default` | maximum | Elementwise | binary | real | same | 2 | 1 |  | 是 |
| 839 | `aten.maximum.out` | maximum | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 840 | `aten.min.other` | min | Elementwise | binary | real | same | 2 | 1 |  | 是 |
| 841 | `aten.minimum.default` | minimum | Elementwise | binary | real | same | 2 | 1 |  | 是 |
| 842 | `aten.minimum.out` | minimum | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 843 | `aten.mish.default` | mish | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 844 | `aten.mish.out` | mish | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 845 | `aten.mish_.default` | mish_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 846 | `aten.mul.Scalar` | mul | Elementwise | scalar | real | same | 1 | 1 |  | 是 |
| 847 | `aten.mul.Scalar_out` | mul | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 848 | `aten.mul.Tensor` | mul | Elementwise | binary | number | same | 2 | 1 |  | 是 |
| 849 | `aten.mul.complex` | mul | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 850 | `aten.mul.complex_float` | mul | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 851 | `aten.mul.complex_int` | mul | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 852 | `aten.mul.default` | mul | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 853 | `aten.mul.float` | mul | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 854 | `aten.mul.float_complex` | mul | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 855 | `aten.mul.float_int` | mul | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 856 | `aten.mul.int` | mul | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 857 | `aten.mul.int_complex` | mul | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 858 | `aten.mul.int_float` | mul | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 859 | `aten.mul.left_t` | mul | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 860 | `aten.mul.out` | mul | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 861 | `aten.mul.right_` | mul | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 862 | `aten.mul_.Scalar` | mul_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 863 | `aten.mul_.Tensor` | mul_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 864 | `aten.mul_.t` | mul_ | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 865 | `aten.multiply.Scalar` | mul | Elementwise | scalar | real | same | 1 | 1 |  | 是 |
| 866 | `aten.multiply.Tensor` | mul | Elementwise | binary | number | same | 2 | 1 |  | 是 |
| 867 | `aten.multiply.out` | multiply | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 868 | `aten.multiply_.Scalar` | multiply_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 869 | `aten.multiply_.Tensor` | multiply_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 870 | `aten.mvlgamma.default` | mvlgamma | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 871 | `aten.mvlgamma.out` | mvlgamma | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 872 | `aten.mvlgamma_.default` | mvlgamma_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 873 | `aten.nan_to_num.default` | nan_to_num | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 874 | `aten.nan_to_num.out` | nan_to_num | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 875 | `aten.nan_to_num_.default` | nan_to_num_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 876 | `aten.native_dropout_backward.default` | native_dropout_backward | Elementwise | masked | float | same | 2 | 1 |  | 是 |
| 877 | `aten.ne.Scalar` | ne | Elementwise | scalar | real_bool | bool | 1 | 1 |  | 是 |
| 878 | `aten.ne.Scalar_out` | ne | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 879 | `aten.ne.Tensor` | ne | Elementwise | binary | all | bool | 2 | 1 |  | 是 |
| 880 | `aten.ne.Tensor_list` | ne | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 881 | `aten.ne.Tensor_out` | ne | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 882 | `aten.ne.bool` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 883 | `aten.ne.bool_list` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 884 | `aten.ne.complex` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 885 | `aten.ne.complex_float` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 886 | `aten.ne.default` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 887 | `aten.ne.device` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 888 | `aten.ne.enum` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 889 | `aten.ne.float` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 890 | `aten.ne.float_complex` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 891 | `aten.ne.float_int` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 892 | `aten.ne.float_list` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 893 | `aten.ne.int` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 894 | `aten.ne.int_float` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 895 | `aten.ne.int_list` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 896 | `aten.ne.str` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 897 | `aten.ne.str_list` | ne | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 898 | `aten.ne_.Scalar` | ne_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 899 | `aten.ne_.Tensor` | ne_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 900 | `aten.neg.Scalar` | neg | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 901 | `aten.neg.complex` | neg | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 902 | `aten.neg.default` | neg | Elementwise | unary | number | same | 1 | 1 |  | 是 |
| 903 | `aten.neg.float` | neg | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 904 | `aten.neg.int` | neg | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 905 | `aten.neg.out` | neg | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 906 | `aten.neg_.default` | neg_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 907 | `aten.negative.default` | neg | Elementwise | unary | number | same | 1 | 1 |  | 是 |
| 908 | `aten.negative.out` | negative | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 909 | `aten.negative_.default` | negative_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 910 | `aten.nextafter.default` | nextafter | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 911 | `aten.nextafter.out` | nextafter | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 912 | `aten.nextafter_.default` | nextafter_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 913 | `aten.not_equal.Scalar` | not_equal | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 914 | `aten.not_equal.Scalar_out` | not_equal | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 915 | `aten.not_equal.Tensor` | not_equal | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 916 | `aten.not_equal.Tensor_out` | not_equal | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 917 | `aten.not_equal_.Scalar` | not_equal_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 918 | `aten.not_equal_.Tensor` | not_equal_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 919 | `aten.polar.Scalar_Scalar` | polar | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 920 | `aten.polar.default` | polar | Elementwise | — | 参考 T16（CPU/packet） | — | — | — | — | 否 |
| 921 | `aten.polar.float` | polar | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 922 | `aten.polar.float_int` | polar | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 923 | `aten.polar.int` | polar | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 924 | `aten.polar.int_float` | polar | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 925 | `aten.polar.out` | polar | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 926 | `aten.polygamma.default` | polygamma | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 927 | `aten.polygamma.out` | polygamma | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 928 | `aten.polygamma_.default` | polygamma_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 929 | `aten.positive.default` | positive | Elementwise | unary | number | same | 1 | 1 |  | 是 |
| 930 | `aten.pow.Scalar` | pow | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 931 | `aten.pow.Scalar_Scalar` | pow | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 932 | `aten.pow.Scalar_out` | pow | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 933 | `aten.pow.Tensor_Scalar` | pow | Elementwise | scalar | real | same | 1 | 1 |  | 是 |
| 934 | `aten.pow.Tensor_Scalar_out` | pow | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 935 | `aten.pow.Tensor_Tensor` | pow | Elementwise | binary | number | same | 2 | 1 |  | 是 |
| 936 | `aten.pow.Tensor_Tensor_out` | pow | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 937 | `aten.pow.complex` | pow | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 938 | `aten.pow.complex_float` | pow | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 939 | `aten.pow.float` | pow | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 940 | `aten.pow.float_complex` | pow | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 941 | `aten.pow.float_int` | pow | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 942 | `aten.pow.int` | pow | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 943 | `aten.pow.int_float` | pow | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 944 | `aten.pow.int_to_int` | pow | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 945 | `aten.pow_.Scalar` | pow_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 946 | `aten.pow_.Tensor` | pow_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 947 | `aten.rad2deg.default` | rad2deg | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 948 | `aten.rad2deg.out` | rad2deg | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 949 | `aten.rad2deg_.default` | rad2deg_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 950 | `aten.real.default` | real | Elementwise | unary | complex | real | 1 | 1 |  | 是 |
| 951 | `aten.reciprocal.default` | reciprocal | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 952 | `aten.reciprocal.out` | reciprocal | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 953 | `aten.reciprocal_.default` | reciprocal_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 954 | `aten.relu.default` | relu | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 955 | `aten.relu.out` | relu | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 956 | `aten.relu6.default` | relu6 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 957 | `aten.relu6_.default` | relu6_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 958 | `aten.relu_.default` | relu_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 959 | `aten.remainder.Scalar` | remainder | Elementwise | scalar | real | same | 1 | 1 |  | 是 |
| 960 | `aten.remainder.Scalar_Tensor` | remainder | Elementwise | scalar_left | real | same | 1 | 1 |  | 是 |
| 961 | `aten.remainder.Scalar_Tensor_out` | remainder | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 962 | `aten.remainder.Scalar_out` | remainder | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 963 | `aten.remainder.Tensor` | remainder | Elementwise | binary | real | same | 2 | 1 |  | 是 |
| 964 | `aten.remainder.Tensor_out` | remainder | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 965 | `aten.remainder.default` | remainder | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 966 | `aten.remainder.float` | remainder | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 967 | `aten.remainder.float_int` | remainder | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 968 | `aten.remainder.int` | remainder | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 969 | `aten.remainder.int_float` | remainder | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 970 | `aten.remainder_.Scalar` | remainder_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 971 | `aten.remainder_.Tensor` | remainder_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 972 | `aten.resolve_conj.default` | resolve_conj | Elementwise | unary | number | same | 1 | 1 |  | 是 |
| 973 | `aten.resolve_neg.default` | resolve_neg | Elementwise | unary | number | same | 1 | 1 |  | 是 |
| 974 | `aten.round.Scalar` | round | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 975 | `aten.round.decimals` | round | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 976 | `aten.round.decimals_out` | round | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 977 | `aten.round.default` | round | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 978 | `aten.round.float` | round | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 979 | `aten.round.int` | round | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 980 | `aten.round.out` | round | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 981 | `aten.round_.decimals` | round_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 982 | `aten.round_.default` | round_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 983 | `aten.rrelu.default` | rrelu | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 984 | `aten.rrelu_.default` | rrelu_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 985 | `aten.rsqrt.default` | rsqrt | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 986 | `aten.rsqrt.out` | rsqrt | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 987 | `aten.rsqrt_.default` | rsqrt_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 988 | `aten.rsub.Scalar` | rsub | Elementwise | scalar | real | same | 1 | 1 |  | 是 |
| 989 | `aten.rsub.Scalar_out` | rsub | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 990 | `aten.rsub.Tensor` | rsub | Elementwise | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 991 | `aten.rsub.Tensor_out` | rsub | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 992 | `aten.selu.default` | selu | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 993 | `aten.selu_.default` | selu_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 994 | `aten.sgn.default` | sgn | Elementwise | unary | number | same | 1 | 1 |  | 是 |
| 995 | `aten.sgn.out` | sgn | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 996 | `aten.sgn_.default` | sgn_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 997 | `aten.sigmoid.default` | sigmoid | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 998 | `aten.sigmoid.out` | sigmoid | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 999 | `aten.sigmoid_.default` | sigmoid_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1000 | `aten.sigmoid_backward.default` | sigmoid_backward | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1001 | `aten.sign.default` | sign | Elementwise | unary | real | same | 1 | 1 |  | 是 |
| 1002 | `aten.sign.out` | sign | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1003 | `aten.sign_.default` | sign_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1004 | `aten.signbit.default` | signbit | Elementwise | unary | real | bool | 1 | 1 |  | 是 |
| 1005 | `aten.signbit.out` | signbit | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1006 | `aten.silu.default` | silu | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1007 | `aten.silu.out` | silu | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1008 | `aten.silu_.default` | silu_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1009 | `aten.silu_backward.default` | silu_backward | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1010 | `aten.sin.Scalar` | sin | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1011 | `aten.sin.complex` | sin | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1012 | `aten.sin.default` | sin | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 1013 | `aten.sin.float` | sin | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1014 | `aten.sin.int` | sin | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1015 | `aten.sin.out` | sin | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1016 | `aten.sin_.default` | sin_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1017 | `aten.sinc.default` | sinc | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 1018 | `aten.sinc.out` | sinc | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1019 | `aten.sinc_.default` | sinc_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1020 | `aten.sinh.Scalar` | sinh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1021 | `aten.sinh.complex` | sinh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1022 | `aten.sinh.default` | sinh | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 1023 | `aten.sinh.float` | sinh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1024 | `aten.sinh.int` | sinh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1025 | `aten.sinh.out` | sinh | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1026 | `aten.sinh_.default` | sinh_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1027 | `aten.softplus.default` | softplus | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 1028 | `aten.softplus.out` | softplus | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1029 | `aten.softshrink.default` | softshrink | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 1030 | `aten.softshrink.out` | softshrink | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1031 | `aten.special_airy_ai.default` | special_airy_ai | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1032 | `aten.special_airy_ai.out` | special_airy_ai | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1033 | `aten.special_bessel_j0.default` | special_bessel_j0 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1034 | `aten.special_bessel_j0.out` | special_bessel_j0 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1035 | `aten.special_bessel_j1.default` | special_bessel_j1 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1036 | `aten.special_bessel_j1.out` | special_bessel_j1 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1037 | `aten.special_bessel_y0.default` | special_bessel_y0 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1038 | `aten.special_bessel_y0.out` | special_bessel_y0 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1039 | `aten.special_bessel_y1.default` | special_bessel_y1 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1040 | `aten.special_bessel_y1.out` | special_bessel_y1 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1041 | `aten.special_chebyshev_polynomial_t.default` | special_chebyshev_polynomial_t | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1042 | `aten.special_chebyshev_polynomial_t.n_scalar` | special_chebyshev_polynomial_t | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1043 | `aten.special_chebyshev_polynomial_t.n_scalar_out` | special_chebyshev_polynomial_t | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1044 | `aten.special_chebyshev_polynomial_t.out` | special_chebyshev_polynomial_t | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1045 | `aten.special_chebyshev_polynomial_t.x_scalar` | special_chebyshev_polynomial_t | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1046 | `aten.special_chebyshev_polynomial_t.x_scalar_out` | special_chebyshev_polynomial_t | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1047 | `aten.special_chebyshev_polynomial_u.default` | special_chebyshev_polynomial_u | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1048 | `aten.special_chebyshev_polynomial_u.n_scalar` | special_chebyshev_polynomial_u | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1049 | `aten.special_chebyshev_polynomial_u.n_scalar_out` | special_chebyshev_polynomial_u | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1050 | `aten.special_chebyshev_polynomial_u.out` | special_chebyshev_polynomial_u | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1051 | `aten.special_chebyshev_polynomial_u.x_scalar` | special_chebyshev_polynomial_u | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1052 | `aten.special_chebyshev_polynomial_u.x_scalar_out` | special_chebyshev_polynomial_u | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1053 | `aten.special_chebyshev_polynomial_v.default` | special_chebyshev_polynomial_v | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1054 | `aten.special_chebyshev_polynomial_v.n_scalar` | special_chebyshev_polynomial_v | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1055 | `aten.special_chebyshev_polynomial_v.n_scalar_out` | special_chebyshev_polynomial_v | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1056 | `aten.special_chebyshev_polynomial_v.out` | special_chebyshev_polynomial_v | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1057 | `aten.special_chebyshev_polynomial_v.x_scalar` | special_chebyshev_polynomial_v | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1058 | `aten.special_chebyshev_polynomial_v.x_scalar_out` | special_chebyshev_polynomial_v | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1059 | `aten.special_chebyshev_polynomial_w.default` | special_chebyshev_polynomial_w | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1060 | `aten.special_chebyshev_polynomial_w.n_scalar` | special_chebyshev_polynomial_w | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1061 | `aten.special_chebyshev_polynomial_w.n_scalar_out` | special_chebyshev_polynomial_w | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1062 | `aten.special_chebyshev_polynomial_w.out` | special_chebyshev_polynomial_w | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1063 | `aten.special_chebyshev_polynomial_w.x_scalar` | special_chebyshev_polynomial_w | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1064 | `aten.special_chebyshev_polynomial_w.x_scalar_out` | special_chebyshev_polynomial_w | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1065 | `aten.special_digamma.default` | special_digamma | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1066 | `aten.special_digamma.out` | special_digamma | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1067 | `aten.special_entr.default` | special_entr | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1068 | `aten.special_entr.out` | special_entr | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1069 | `aten.special_erf.default` | special_erf | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1070 | `aten.special_erf.out` | special_erf | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1071 | `aten.special_erfc.default` | special_erfc | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1072 | `aten.special_erfc.out` | special_erfc | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1073 | `aten.special_erfcx.default` | special_erfcx | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1074 | `aten.special_erfcx.out` | special_erfcx | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1075 | `aten.special_erfinv.default` | special_erfinv | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1076 | `aten.special_erfinv.out` | special_erfinv | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1077 | `aten.special_exp2.default` | special_exp2 | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1078 | `aten.special_exp2.out` | special_exp2 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1079 | `aten.special_expit.default` | special_expit | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1080 | `aten.special_expit.out` | special_expit | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1081 | `aten.special_expm1.default` | special_expm1 | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1082 | `aten.special_expm1.out` | special_expm1 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1083 | `aten.special_gammainc.default` | special_gammainc | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1084 | `aten.special_gammainc.out` | special_gammainc | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1085 | `aten.special_gammaincc.default` | special_gammaincc | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1086 | `aten.special_gammaincc.out` | special_gammaincc | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1087 | `aten.special_gammaln.default` | special_gammaln | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1088 | `aten.special_gammaln.out` | special_gammaln | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1089 | `aten.special_hermite_polynomial_h.default` | special_hermite_polynomial_h | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1090 | `aten.special_hermite_polynomial_h.n_scalar` | special_hermite_polynomial_h | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1091 | `aten.special_hermite_polynomial_h.n_scalar_out` | special_hermite_polynomial_h | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1092 | `aten.special_hermite_polynomial_h.out` | special_hermite_polynomial_h | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1093 | `aten.special_hermite_polynomial_h.x_scalar` | special_hermite_polynomial_h | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1094 | `aten.special_hermite_polynomial_h.x_scalar_out` | special_hermite_polynomial_h | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1095 | `aten.special_hermite_polynomial_he.default` | special_hermite_polynomial_he | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1096 | `aten.special_hermite_polynomial_he.n_scalar` | special_hermite_polynomial_he | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1097 | `aten.special_hermite_polynomial_he.n_scalar_out` | special_hermite_polynomial_he | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1098 | `aten.special_hermite_polynomial_he.out` | special_hermite_polynomial_he | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1099 | `aten.special_hermite_polynomial_he.x_scalar` | special_hermite_polynomial_he | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1100 | `aten.special_hermite_polynomial_he.x_scalar_out` | special_hermite_polynomial_he | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1101 | `aten.special_i0.default` | special_i0 | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1102 | `aten.special_i0.out` | special_i0 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1103 | `aten.special_i0e.default` | special_i0e | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1104 | `aten.special_i0e.out` | special_i0e | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1105 | `aten.special_i1.default` | special_i1 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1106 | `aten.special_i1.out` | special_i1 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1107 | `aten.special_i1e.default` | special_i1e | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1108 | `aten.special_i1e.out` | special_i1e | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1109 | `aten.special_laguerre_polynomial_l.default` | special_laguerre_polynomial_l | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1110 | `aten.special_laguerre_polynomial_l.n_scalar` | special_laguerre_polynomial_l | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1111 | `aten.special_laguerre_polynomial_l.n_scalar_out` | special_laguerre_polynomial_l | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1112 | `aten.special_laguerre_polynomial_l.out` | special_laguerre_polynomial_l | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1113 | `aten.special_laguerre_polynomial_l.x_scalar` | special_laguerre_polynomial_l | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1114 | `aten.special_laguerre_polynomial_l.x_scalar_out` | special_laguerre_polynomial_l | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1115 | `aten.special_legendre_polynomial_p.default` | special_legendre_polynomial_p | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1116 | `aten.special_legendre_polynomial_p.n_scalar` | special_legendre_polynomial_p | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1117 | `aten.special_legendre_polynomial_p.n_scalar_out` | special_legendre_polynomial_p | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1118 | `aten.special_legendre_polynomial_p.out` | special_legendre_polynomial_p | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1119 | `aten.special_legendre_polynomial_p.x_scalar` | special_legendre_polynomial_p | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1120 | `aten.special_legendre_polynomial_p.x_scalar_out` | special_legendre_polynomial_p | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1121 | `aten.special_log1p.default` | special_log1p | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1122 | `aten.special_log1p.out` | special_log1p | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1123 | `aten.special_log_ndtr.default` | special_log_ndtr | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1124 | `aten.special_log_ndtr.out` | special_log_ndtr | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1125 | `aten.special_logit.default` | special_logit | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1126 | `aten.special_logit.out` | special_logit | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1127 | `aten.special_modified_bessel_i0.default` | special_modified_bessel_i0 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1128 | `aten.special_modified_bessel_i0.out` | special_modified_bessel_i0 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1129 | `aten.special_modified_bessel_i1.default` | special_modified_bessel_i1 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1130 | `aten.special_modified_bessel_i1.out` | special_modified_bessel_i1 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1131 | `aten.special_modified_bessel_k0.default` | special_modified_bessel_k0 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1132 | `aten.special_modified_bessel_k0.out` | special_modified_bessel_k0 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1133 | `aten.special_modified_bessel_k1.default` | special_modified_bessel_k1 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1134 | `aten.special_modified_bessel_k1.out` | special_modified_bessel_k1 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1135 | `aten.special_multigammaln.default` | special_multigammaln | Elementwise | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1136 | `aten.special_multigammaln.out` | special_multigammaln | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1137 | `aten.special_ndtr.default` | special_ndtr | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1138 | `aten.special_ndtr.out` | special_ndtr | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1139 | `aten.special_ndtri.default` | special_ndtri | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1140 | `aten.special_ndtri.out` | special_ndtri | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1141 | `aten.special_polygamma.default` | special_polygamma | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1142 | `aten.special_polygamma.out` | special_polygamma | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1143 | `aten.special_psi.default` | special_psi | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1144 | `aten.special_psi.out` | special_psi | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1145 | `aten.special_round.default` | special_round | Elementwise | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1146 | `aten.special_round.out` | special_round | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1147 | `aten.special_scaled_modified_bessel_k0.default` | special_scaled_modified_bessel_k0 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1148 | `aten.special_scaled_modified_bessel_k0.out` | special_scaled_modified_bessel_k0 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1149 | `aten.special_scaled_modified_bessel_k1.default` | special_scaled_modified_bessel_k1 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1150 | `aten.special_scaled_modified_bessel_k1.out` | special_scaled_modified_bessel_k1 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1151 | `aten.special_shifted_chebyshev_polynomial_t.default` | special_shifted_chebyshev_polynomial_t | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1152 | `aten.special_shifted_chebyshev_polynomial_t.n_scalar` | special_shifted_chebyshev_polynomial_t | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1153 | `aten.special_shifted_chebyshev_polynomial_t.n_scalar_out` | special_shifted_chebyshev_polynomial_t | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1154 | `aten.special_shifted_chebyshev_polynomial_t.out` | special_shifted_chebyshev_polynomial_t | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1155 | `aten.special_shifted_chebyshev_polynomial_t.x_scalar` | special_shifted_chebyshev_polynomial_t | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1156 | `aten.special_shifted_chebyshev_polynomial_t.x_scalar_out` | special_shifted_chebyshev_polynomial_t | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1157 | `aten.special_shifted_chebyshev_polynomial_u.default` | special_shifted_chebyshev_polynomial_u | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1158 | `aten.special_shifted_chebyshev_polynomial_u.n_scalar` | special_shifted_chebyshev_polynomial_u | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1159 | `aten.special_shifted_chebyshev_polynomial_u.n_scalar_out` | special_shifted_chebyshev_polynomial_u | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1160 | `aten.special_shifted_chebyshev_polynomial_u.out` | special_shifted_chebyshev_polynomial_u | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1161 | `aten.special_shifted_chebyshev_polynomial_u.x_scalar` | special_shifted_chebyshev_polynomial_u | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1162 | `aten.special_shifted_chebyshev_polynomial_u.x_scalar_out` | special_shifted_chebyshev_polynomial_u | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1163 | `aten.special_shifted_chebyshev_polynomial_v.default` | special_shifted_chebyshev_polynomial_v | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1164 | `aten.special_shifted_chebyshev_polynomial_v.n_scalar` | special_shifted_chebyshev_polynomial_v | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1165 | `aten.special_shifted_chebyshev_polynomial_v.n_scalar_out` | special_shifted_chebyshev_polynomial_v | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1166 | `aten.special_shifted_chebyshev_polynomial_v.out` | special_shifted_chebyshev_polynomial_v | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1167 | `aten.special_shifted_chebyshev_polynomial_v.x_scalar` | special_shifted_chebyshev_polynomial_v | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1168 | `aten.special_shifted_chebyshev_polynomial_v.x_scalar_out` | special_shifted_chebyshev_polynomial_v | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1169 | `aten.special_shifted_chebyshev_polynomial_w.default` | special_shifted_chebyshev_polynomial_w | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1170 | `aten.special_shifted_chebyshev_polynomial_w.n_scalar` | special_shifted_chebyshev_polynomial_w | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1171 | `aten.special_shifted_chebyshev_polynomial_w.n_scalar_out` | special_shifted_chebyshev_polynomial_w | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1172 | `aten.special_shifted_chebyshev_polynomial_w.out` | special_shifted_chebyshev_polynomial_w | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1173 | `aten.special_shifted_chebyshev_polynomial_w.x_scalar` | special_shifted_chebyshev_polynomial_w | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1174 | `aten.special_shifted_chebyshev_polynomial_w.x_scalar_out` | special_shifted_chebyshev_polynomial_w | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1175 | `aten.special_sinc.default` | special_sinc | Elementwise | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1176 | `aten.special_sinc.out` | special_sinc | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1177 | `aten.special_spherical_bessel_j0.default` | special_spherical_bessel_j0 | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1178 | `aten.special_spherical_bessel_j0.out` | special_spherical_bessel_j0 | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1179 | `aten.special_xlog1py.default` | special_xlog1py | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1180 | `aten.special_xlog1py.other_scalar` | special_xlog1py | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1181 | `aten.special_xlog1py.other_scalar_out` | special_xlog1py | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1182 | `aten.special_xlog1py.out` | special_xlog1py | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1183 | `aten.special_xlog1py.self_scalar` | special_xlog1py | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1184 | `aten.special_xlog1py.self_scalar_out` | special_xlog1py | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1185 | `aten.special_xlogy.default` | special_xlogy | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1186 | `aten.special_xlogy.other_scalar` | special_xlogy | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1187 | `aten.special_xlogy.other_scalar_out` | special_xlogy | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1188 | `aten.special_xlogy.out` | special_xlogy | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1189 | `aten.special_xlogy.self_scalar` | special_xlogy | Elementwise | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1190 | `aten.special_xlogy.self_scalar_out` | special_xlogy | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1191 | `aten.special_zeta.default` | special_zeta | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1192 | `aten.special_zeta.other_scalar` | special_zeta | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1193 | `aten.special_zeta.other_scalar_out` | special_zeta | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1194 | `aten.special_zeta.out` | special_zeta | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1195 | `aten.special_zeta.self_scalar` | special_zeta | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1196 | `aten.special_zeta.self_scalar_out` | special_zeta | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1197 | `aten.sqrt.Scalar` | sqrt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1198 | `aten.sqrt.complex` | sqrt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1199 | `aten.sqrt.default` | sqrt | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 1200 | `aten.sqrt.float` | sqrt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1201 | `aten.sqrt.int` | sqrt | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1202 | `aten.sqrt.out` | sqrt | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1203 | `aten.sqrt_.default` | sqrt_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1204 | `aten.square.default` | square | Elementwise | unary | number | same | 1 | 1 |  | 是 |
| 1205 | `aten.square.out` | square | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1206 | `aten.square_.default` | square_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1207 | `aten.sub.Scalar` | sub | Elementwise | scalar | real | same | 1 | 1 |  | 是 |
| 1208 | `aten.sub.Scalar_out` | sub | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1209 | `aten.sub.Tensor` | sub | Elementwise | binary | number | same | 2 | 1 |  | 是 |
| 1210 | `aten.sub.complex` | sub | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1211 | `aten.sub.complex_float` | sub | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1212 | `aten.sub.complex_int` | sub | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1213 | `aten.sub.default` | sub | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1214 | `aten.sub.float` | sub | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1215 | `aten.sub.float_complex` | sub | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1216 | `aten.sub.float_int` | sub | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1217 | `aten.sub.int` | sub | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1218 | `aten.sub.int_complex` | sub | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1219 | `aten.sub.int_float` | sub | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1220 | `aten.sub.out` | sub | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1221 | `aten.sub_.Scalar` | sub_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1222 | `aten.sub_.Tensor` | sub_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1223 | `aten.subtract.Scalar` | subtract | Elementwise | — | 参考 T27（CPU/packet） | — | — | — | — | 否 |
| 1224 | `aten.subtract.Tensor` | subtract | Elementwise | — | 参考 T27（CPU/packet） | — | — | — | — | 否 |
| 1225 | `aten.subtract.out` | subtract | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1226 | `aten.subtract_.Scalar` | subtract_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1227 | `aten.subtract_.Tensor` | subtract_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1228 | `aten.tan.Scalar` | tan | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1229 | `aten.tan.complex` | tan | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1230 | `aten.tan.default` | tan | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 1231 | `aten.tan.float` | tan | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1232 | `aten.tan.int` | tan | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1233 | `aten.tan.out` | tan | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1234 | `aten.tan_.default` | tan_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1235 | `aten.tanh.Scalar` | tanh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1236 | `aten.tanh.complex` | tanh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1237 | `aten.tanh.default` | tanh | Elementwise | unary | inexact | same | 1 | 1 |  | 是 |
| 1238 | `aten.tanh.float` | tanh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1239 | `aten.tanh.int` | tanh | Elementwise | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1240 | `aten.tanh.out` | tanh | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1241 | `aten.tanh_.default` | tanh_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1242 | `aten.tanh_backward.default` | tanh_backward | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1243 | `aten.threshold.default` | threshold | Elementwise | unary_param | float | same | 1 | 1 |  | 是 |
| 1244 | `aten.threshold.out` | threshold | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1245 | `aten.threshold_.default` | threshold_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1246 | `aten.threshold_backward.default` | threshold_backward | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1247 | `aten.true_divide.Scalar` | div | Elementwise | scalar | real | division | 1 | 1 |  | 是 |
| 1248 | `aten.true_divide.Tensor` | div | Elementwise | binary | number | division | 2 | 1 |  | 是 |
| 1249 | `aten.true_divide.out` | true_divide | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1250 | `aten.true_divide_.Scalar` | true_divide_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1251 | `aten.true_divide_.Tensor` | true_divide_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1252 | `aten.trunc.default` | trunc | Elementwise | unary | float | same | 1 | 1 |  | 是 |
| 1253 | `aten.trunc.out` | trunc | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1254 | `aten.trunc_.default` | trunc_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1255 | `aten.where.Scalar` | where | Elementwise | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1256 | `aten.where.ScalarOther` | where | Elementwise | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1257 | `aten.where.ScalarSelf` | where | Elementwise | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1258 | `aten.where.default` | where | Elementwise | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1259 | `aten.where.self` | where | Elementwise | where | all | same | 3 | 1 |  | 是 |
| 1260 | `aten.where.self_out` | where | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1261 | `aten.xlogy.OutScalar_Other` | xlogy | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1262 | `aten.xlogy.OutScalar_Self` | xlogy | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1263 | `aten.xlogy.OutTensor` | xlogy | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1264 | `aten.xlogy.Scalar_Other` | xlogy | Elementwise | scalar | float | same | 1 | 1 |  | 是 |
| 1265 | `aten.xlogy.Scalar_Self` | xlogy | Elementwise | scalar_left | float | same | 1 | 1 |  | 是 |
| 1266 | `aten.xlogy.Tensor` | xlogy | Elementwise | binary | float | same | 2 | 1 |  | 是 |
| 1267 | `aten.xlogy_.Scalar_Other` | xlogy_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1268 | `aten.xlogy_.Tensor` | xlogy_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1269 | `aten.zero.default` | zero | Elementwise | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1270 | `aten.zero.out` | zero | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1271 | `aten.zero_.default` | zero_ | Elementwise | — | 未知（mutation/out） | — | — | — | — | 否 |

## Broadcast

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1272 | `aten.broadcast_tensors.default` | broadcast | Broadcast | view_pair | all | same | 2 | 2 | broadcast | 是 |
| 1273 | `aten.broadcast_to.default` | broadcast | Broadcast | view | all | same | 1 | 1 | expand | 是 |
| 1274 | `aten.cartesian_prod.default` | cartesian_prod | Broadcast | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1275 | `aten.expand.default` | expand | Broadcast | view | all | same | 1 | 1 | expand | 是 |
| 1276 | `aten.expand_as.default` | expand_as | Broadcast | view_pair | all | same | 2 | 1 | expand | 是 |
| 1277 | `aten.expand_copy.default` | expand_copy | Broadcast | view | all | same | 1 | 1 | expand | 是 |
| 1278 | `aten.expand_copy.out` | expand_copy | Broadcast | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1279 | `aten.meshgrid.default` | meshgrid | Broadcast | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1280 | `aten.meshgrid.indexing` | meshgrid | Broadcast | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |

## Reduce

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1281 | `aten._aminmax.default` | _aminmax | Reduce | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1282 | `aten._aminmax.dim` | _aminmax | Reduce | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1283 | `aten._aminmax.dim_out` | _aminmax | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1284 | `aten._aminmax.out` | _aminmax | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1285 | `aten._foreach_max.default` | _foreach_max | Reduce | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1286 | `aten._foreach_max.out` | _foreach_max | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1287 | `aten._foreach_norm.Scalar` | _foreach_norm | Reduce | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1288 | `aten._foreach_norm.Scalar_out` | _foreach_norm | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1289 | `aten._log_softmax.default` | logsoftmax | Reduce | scan | float | same | 1 | 1 |  | 是 |
| 1290 | `aten._log_softmax.out` | _log_softmax | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1291 | `aten._logcumsumexp.default` | _logcumsumexp | Reduce | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1292 | `aten._logcumsumexp.out` | _logcumsumexp | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1293 | `aten._softmax.default` | softmax | Reduce | scan | float | same | 1 | 1 |  | 是 |
| 1294 | `aten._softmax.out` | _softmax | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1295 | `aten.all.all_out` | all | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1296 | `aten.all.bool` | all | Reduce | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1297 | `aten.all.default` | reduceall | Reduce | reduce_all | all | logical_reduce | 1 | 1 |  | 是 |
| 1298 | `aten.all.dim` | reduceall | Reduce | reduce_one | all | logical_reduce | 1 | 1 |  | 是 |
| 1299 | `aten.all.dimname` | all | Reduce | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1300 | `aten.all.dimname_out` | all | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1301 | `aten.all.dims` | reduceall | Reduce | reduce | all | logical_reduce | 1 | 1 |  | 是 |
| 1302 | `aten.all.dims_out` | all | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1303 | `aten.all.float` | all | Reduce | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1304 | `aten.all.int` | all | Reduce | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1305 | `aten.all.out` | all | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1306 | `aten.amax.default` | reducemax | Reduce | reduce | real_bool | same | 1 | 1 |  | 是 |
| 1307 | `aten.amax.out` | amax | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1308 | `aten.amin.default` | reducemin | Reduce | reduce | real_bool | same | 1 | 1 |  | 是 |
| 1309 | `aten.amin.out` | amin | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1310 | `aten.aminmax.default` | aminmax | Reduce | reduce_optional | real_bool | same | 1 | 2 |  | 是 |
| 1311 | `aten.aminmax.out` | aminmax | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1312 | `aten.any.all_out` | any | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1313 | `aten.any.bool` | any | Reduce | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1314 | `aten.any.default` | reduceany | Reduce | reduce_all | all | logical_reduce | 1 | 1 |  | 是 |
| 1315 | `aten.any.dim` | reduceany | Reduce | reduce_one | all | logical_reduce | 1 | 1 |  | 是 |
| 1316 | `aten.any.dimname` | any | Reduce | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1317 | `aten.any.dimname_out` | any | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1318 | `aten.any.dims` | reduceany | Reduce | reduce | all | logical_reduce | 1 | 1 |  | 是 |
| 1319 | `aten.any.dims_out` | any | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1320 | `aten.any.float` | any | Reduce | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1321 | `aten.any.int` | any | Reduce | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1322 | `aten.any.out` | any | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1323 | `aten.any.str` | any | Reduce | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1324 | `aten.argmax.default` | argmax | Reduce | reduce_optional | real | int64 | 1 | 1 |  | 是 |
| 1325 | `aten.argmax.out` | argmax | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1326 | `aten.argmin.default` | argmin | Reduce | reduce_optional | real | int64 | 1 | 1 |  | 是 |
| 1327 | `aten.argmin.out` | argmin | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1328 | `aten.count_nonzero.default` | count_nonzero | Reduce | reduce_optional | all | int64 | 1 | 1 |  | 是 |
| 1329 | `aten.count_nonzero.dim_IntList` | count_nonzero | Reduce | reduce | all | int64 | 1 | 1 |  | 是 |
| 1330 | `aten.count_nonzero.dim_IntList_out` | count_nonzero | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1331 | `aten.count_nonzero.out` | count_nonzero | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1332 | `aten.cummax.default` | cummax | Reduce | scan | real_bool | same | 1 | 2 | indices | 是 |
| 1333 | `aten.cummax.dimname` | cummax | Reduce | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1334 | `aten.cummax.dimname_out` | cummax | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1335 | `aten.cummax.out` | cummax | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1336 | `aten.cummin.default` | cummin | Reduce | scan | real_bool | same | 1 | 2 | indices | 是 |
| 1337 | `aten.cummin.dimname` | cummin | Reduce | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1338 | `aten.cummin.dimname_out` | cummin | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1339 | `aten.cummin.out` | cummin | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1340 | `aten.cumprod.default` | cumprod | Reduce | scan | real_bool | promote_int | 1 | 1 |  | 是 |
| 1341 | `aten.cumprod.dimname` | cumprod | Reduce | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1342 | `aten.cumprod.dimname_out` | cumprod | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1343 | `aten.cumprod.out` | cumprod | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1344 | `aten.cumprod_.default` | cumprod_ | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1345 | `aten.cumprod_.dimname` | cumprod_ | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1346 | `aten.cumsum.default` | cumsum | Reduce | scan | real_bool | promote_int | 1 | 1 |  | 是 |
| 1347 | `aten.cumsum.dimname` | cumsum | Reduce | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1348 | `aten.cumsum.dimname_out` | cumsum | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1349 | `aten.cumsum.out` | cumsum | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1350 | `aten.cumsum_.default` | cumsum_ | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1351 | `aten.cumsum_.dimname` | cumsum_ | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1352 | `aten.cumulative_trapezoid.dx` | cumulative_trapezoid | Reduce | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1353 | `aten.cumulative_trapezoid.x` | cumulative_trapezoid | Reduce | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1354 | `aten.dist.default` | dist | Reduce | dist | float | same | 2 | 1 |  | 是 |
| 1355 | `aten.dist.out` | dist | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1356 | `aten.kthvalue.default` | kthvalue | Reduce | reduce_one | real | same | 1 | 2 | indices | 是 |
| 1357 | `aten.kthvalue.dimname` | kthvalue | Reduce | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1358 | `aten.kthvalue.dimname_out` | kthvalue | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1359 | `aten.kthvalue.values` | kthvalue | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1360 | `aten.linalg_vector_norm.default` | vector_norm | Reduce | reduce | inexact | real | 1 | 1 | norm | 是 |
| 1361 | `aten.linalg_vector_norm.out` | linalg_vector_norm | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1362 | `aten.log_softmax.Dimname` | log_softmax | Reduce | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1363 | `aten.log_softmax.int` | logsoftmax | Reduce | scan | float | same | 1 | 1 |  | 是 |
| 1364 | `aten.log_softmax.int_out` | log_softmax | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1365 | `aten.logcumsumexp.default` | logcumsumexp | Reduce | scan | float | same | 1 | 1 |  | 是 |
| 1366 | `aten.logcumsumexp.dimname` | logcumsumexp | Reduce | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 1367 | `aten.logcumsumexp.dimname_out` | logcumsumexp | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1368 | `aten.logcumsumexp.out` | logcumsumexp | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1369 | `aten.logsumexp.default` | logsumexp | Reduce | reduce | float | same | 1 | 1 |  | 是 |
| 1370 | `aten.logsumexp.names` | logsumexp | Reduce | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1371 | `aten.logsumexp.names_out` | logsumexp | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1372 | `aten.logsumexp.out` | logsumexp | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1373 | `aten.max.default` | max | Reduce | reduce_all | real_bool | same | 1 | 1 |  | 是 |
| 1374 | `aten.max.dim` | max | Reduce | reduce_one | real_bool | same | 1 | 2 | indices | 是 |
| 1375 | `aten.max.dim_max` | max | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1376 | `aten.max.names_dim` | max | Reduce | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1377 | `aten.max.names_dim_max` | max | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1378 | `aten.max.out` | max | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1379 | `aten.max.unary_out` | max | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1380 | `aten.mean.default` | reducemean | Reduce | reduce_all | inexact | same | 1 | 1 |  | 是 |
| 1381 | `aten.mean.dim` | reducemean | Reduce | reduce | inexact | same | 1 | 1 |  | 是 |
| 1382 | `aten.mean.dtype_out` | mean | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1383 | `aten.mean.names_dim` | mean | Reduce | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 1384 | `aten.mean.names_out` | mean | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1385 | `aten.mean.out` | mean | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1386 | `aten.median.default` | median | Reduce | reduce_all | real | same | 1 | 1 |  | 是 |
| 1387 | `aten.median.dim` | median | Reduce | reduce_one | real | same | 1 | 2 | indices | 是 |
| 1388 | `aten.median.dim_values` | median | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1389 | `aten.median.names_dim` | median | Reduce | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1390 | `aten.median.names_dim_values` | median | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1391 | `aten.median.out` | median | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1392 | `aten.min.default` | min | Reduce | reduce_all | real_bool | same | 1 | 1 |  | 是 |
| 1393 | `aten.min.dim` | min | Reduce | reduce_one | real_bool | same | 1 | 2 | indices | 是 |
| 1394 | `aten.min.dim_min` | min | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1395 | `aten.min.names_dim` | min | Reduce | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1396 | `aten.min.names_dim_min` | min | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1397 | `aten.min.out` | min | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1398 | `aten.min.unary_out` | min | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1399 | `aten.mode.default` | mode | Reduce | reduce_one | real | same | 1 | 2 | indices | 是 |
| 1400 | `aten.mode.dimname` | mode | Reduce | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1401 | `aten.mode.dimname_out` | mode | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1402 | `aten.mode.values` | mode | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1403 | `aten.nanmean.default` | nanmean | Reduce | reduce | float | same | 1 | 1 |  | 是 |
| 1404 | `aten.nanmean.out` | nanmean | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1405 | `aten.nanmedian.default` | nanmedian | Reduce | reduce_all | real | same | 1 | 1 |  | 是 |
| 1406 | `aten.nanmedian.dim` | nanmedian | Reduce | reduce_one | real | same | 1 | 2 | indices | 是 |
| 1407 | `aten.nanmedian.dim_values` | nanmedian | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1408 | `aten.nanmedian.names_dim` | nanmedian | Reduce | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1409 | `aten.nanmedian.names_dim_values` | nanmedian | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1410 | `aten.nanmedian.out` | nanmedian | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1411 | `aten.nansum.default` | nansum | Reduce | reduce | real_bool | promote_int | 1 | 1 |  | 是 |
| 1412 | `aten.nansum.out` | nansum | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1413 | `aten.norm.Scalar` | norm | Reduce | reduce_all | inexact | real | 1 | 1 | norm | 是 |
| 1414 | `aten.norm.ScalarOpt_dim` | norm | Reduce | reduce | inexact | real | 1 | 1 | norm | 是 |
| 1415 | `aten.norm.ScalarOpt_dim_dtype` | norm | Reduce | — | 参考 T13（CPU/packet） | — | — | — | — | 否 |
| 1416 | `aten.norm.ScalarOpt_dtype` | norm | Reduce | — | 参考 T13（CPU/packet） | — | — | — | — | 否 |
| 1417 | `aten.norm.ScalarOpt_dtype_out` | norm | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1418 | `aten.norm.Scalar_out` | norm | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1419 | `aten.norm.dtype_out` | norm | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1420 | `aten.norm.names_ScalarOpt_dim` | norm | Reduce | — | 参考 T13（CPU/packet） | — | — | — | — | 否 |
| 1421 | `aten.norm.names_ScalarOpt_dim_dtype` | norm | Reduce | — | 参考 T13（CPU/packet） | — | — | — | — | 否 |
| 1422 | `aten.norm.names_dtype_out` | norm | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1423 | `aten.norm.names_out` | norm | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1424 | `aten.norm.out` | norm | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1425 | `aten.prod.Dimname_out` | prod | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1426 | `aten.prod.default` | prod | Reduce | reduce_all | real_bool | promote_int | 1 | 1 |  | 是 |
| 1427 | `aten.prod.dim_Dimname` | prod | Reduce | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1428 | `aten.prod.dim_int` | prod | Reduce | reduce_one | real_bool | promote_int | 1 | 1 |  | 是 |
| 1429 | `aten.prod.int_out` | prod | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1430 | `aten.prod.out` | prod | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1431 | `aten.segment_reduce.default` | segment_reduce | Reduce | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 1432 | `aten.segment_reduce.out` | segment_reduce | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1433 | `aten.softmax.Dimname` | softmax | Reduce | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1434 | `aten.softmax.int` | softmax | Reduce | scan | float | same | 1 | 1 |  | 是 |
| 1435 | `aten.softmax.int_out` | softmax | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1436 | `aten.special_log_softmax.default` | special_log_softmax | Reduce | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1437 | `aten.special_logsumexp.default` | special_logsumexp | Reduce | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1438 | `aten.special_logsumexp.out` | special_logsumexp | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1439 | `aten.special_softmax.default` | special_softmax | Reduce | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1440 | `aten.std.correction` | std | Reduce | reduce | float | same | 1 | 1 |  | 是 |
| 1441 | `aten.std.correction_names` | std | Reduce | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 1442 | `aten.std.correction_names_out` | std | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1443 | `aten.std.correction_out` | std | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1444 | `aten.std.default` | std | Reduce | reduce_all | float | same | 1 | 1 |  | 是 |
| 1445 | `aten.std.dim` | std | Reduce | reduce | float | same | 1 | 1 |  | 是 |
| 1446 | `aten.std.names_dim` | std | Reduce | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 1447 | `aten.std.names_out` | std | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1448 | `aten.std.out` | std | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1449 | `aten.std_mean.correction` | std_mean | Reduce | reduce | float | same | 1 | 2 |  | 是 |
| 1450 | `aten.std_mean.correction_names` | std_mean | Reduce | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 1451 | `aten.std_mean.correction_out` | std_mean | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1452 | `aten.std_mean.default` | std_mean | Reduce | reduce_all | float | same | 1 | 2 |  | 是 |
| 1453 | `aten.std_mean.dim` | std_mean | Reduce | reduce | float | same | 1 | 2 |  | 是 |
| 1454 | `aten.std_mean.names_dim` | std_mean | Reduce | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 1455 | `aten.sum.DimnameList_out` | sum | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1456 | `aten.sum.IntList_out` | sum | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1457 | `aten.sum.bool` | sum | Reduce | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1458 | `aten.sum.complex` | sum | Reduce | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1459 | `aten.sum.default` | reducesum | Reduce | reduce_all | real_bool | promote_int | 1 | 1 |  | 是 |
| 1460 | `aten.sum.dim_DimnameList` | sum | Reduce | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1461 | `aten.sum.dim_IntList` | reducesum | Reduce | reduce | real_bool | promote_int | 1 | 1 |  | 是 |
| 1462 | `aten.sum.float` | sum | Reduce | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1463 | `aten.sum.int` | sum | Reduce | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1464 | `aten.sum.out` | sum | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1465 | `aten.sum_to_size.default` | sum_to_size | Reduce | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1466 | `aten.topk.default` | topk | Reduce | topk | real | same | 1 | 2 | indices | 是 |
| 1467 | `aten.topk.values` | topk | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1468 | `aten.trapezoid.dx` | trapezoid | Reduce | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1469 | `aten.trapezoid.x` | trapezoid | Reduce | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1470 | `aten.trapz.dx` | trapz | Reduce | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1471 | `aten.trapz.x` | trapz | Reduce | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1472 | `aten.var.correction` | var | Reduce | reduce | float | same | 1 | 1 |  | 是 |
| 1473 | `aten.var.correction_names` | var | Reduce | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 1474 | `aten.var.correction_names_out` | var | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1475 | `aten.var.correction_out` | var | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1476 | `aten.var.default` | var | Reduce | reduce_all | float | same | 1 | 1 |  | 是 |
| 1477 | `aten.var.dim` | var | Reduce | reduce | float | same | 1 | 1 |  | 是 |
| 1478 | `aten.var.names_dim` | var | Reduce | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 1479 | `aten.var.names_out` | var | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1480 | `aten.var.out` | var | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1481 | `aten.var_mean.correction` | var_mean | Reduce | reduce | float | same | 1 | 2 |  | 是 |
| 1482 | `aten.var_mean.correction_names` | var_mean | Reduce | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 1483 | `aten.var_mean.correction_out` | var_mean | Reduce | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1484 | `aten.var_mean.default` | var_mean | Reduce | reduce_all | float | same | 1 | 2 |  | 是 |
| 1485 | `aten.var_mean.dim` | var_mean | Reduce | reduce | float | same | 1 | 2 |  | 是 |
| 1486 | `aten.var_mean.names_dim` | var_mean | Reduce | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |

## Reshape

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1487 | `aten._reshape_alias.default` | _reshape_alias | Reshape | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1488 | `aten._reshape_alias_copy.default` | _reshape_alias_copy | Reshape | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1489 | `aten._reshape_alias_copy.out` | _reshape_alias_copy | Reshape | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1490 | `aten._unsafe_view.default` | reshape | Reshape | view | all | same | 1 | 1 | flatten | 是 |
| 1491 | `aten._unsafe_view.out` | _unsafe_view | Reshape | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1492 | `aten.atleast_1d.Sequence` | atleast_1d | Reshape | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1493 | `aten.atleast_1d.default` | atleast_1d | Reshape | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1494 | `aten.atleast_2d.Sequence` | atleast_2d | Reshape | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1495 | `aten.atleast_2d.default` | atleast_2d | Reshape | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1496 | `aten.atleast_3d.Sequence` | atleast_3d | Reshape | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1497 | `aten.atleast_3d.default` | atleast_3d | Reshape | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1498 | `aten.flatten.DimnameList` | flatten | Reshape | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1499 | `aten.flatten.named_out_dim` | flatten | Reshape | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1500 | `aten.flatten.using_ints` | reshape | Reshape | view | all | same | 1 | 1 | flatten | 是 |
| 1501 | `aten.flatten.using_names` | flatten | Reshape | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1502 | `aten.ravel.default` | reshape | Reshape | view | all | same | 1 | 1 | flatten | 是 |
| 1503 | `aten.reshape.default` | reshape | Reshape | view | all | same | 1 | 1 | flatten | 是 |
| 1504 | `aten.reshape_as.default` | reshape_as | Reshape | view_pair | all | same | 2 | 1 | reshape | 是 |
| 1505 | `aten.unflatten.Dimname` | unflatten | Reshape | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1506 | `aten.unflatten.int` | unflatten | Reshape | view | all | same | 1 | 1 | unflatten | 是 |
| 1507 | `aten.view.default` | reshape | Reshape | view | all | same | 1 | 1 | flatten | 是 |
| 1508 | `aten.view.dtype` | view | Reshape | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1509 | `aten.view_as.default` | view_as | Reshape | view_pair | all | same | 2 | 1 | reshape | 是 |
| 1510 | `aten.view_as_complex_copy.default` | view_as_complex_copy | Reshape | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1511 | `aten.view_as_complex_copy.out` | view_as_complex_copy | Reshape | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1512 | `aten.view_as_real_copy.default` | view_as_real_copy | Reshape | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1513 | `aten.view_as_real_copy.out` | view_as_real_copy | Reshape | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1514 | `aten.view_copy.default` | reshape | Reshape | view | all | same | 1 | 1 | flatten | 是 |
| 1515 | `aten.view_copy.dtype` | view_copy | Reshape | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1516 | `aten.view_copy.dtype_out` | view_copy | Reshape | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1517 | `aten.view_copy.out` | view_copy | Reshape | — | 未知（mutation/out） | — | — | — | — | 否 |

## Transpose

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1518 | `aten.adjoint.default` | adjoint | Transpose | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1519 | `aten.mH.a` | mH | Transpose | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1520 | `aten.mH.default` | mH | Transpose | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1521 | `aten.mT.a` | mT | Transpose | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1522 | `aten.mT.default` | mT | Transpose | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1523 | `aten.matrix_H.a` | matrix_H | Transpose | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1524 | `aten.matrix_H.default` | matrix_H | Transpose | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1525 | `aten.moveaxis.int` | moveaxis | Transpose | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1526 | `aten.moveaxis.intlist` | moveaxis | Transpose | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1527 | `aten.movedim.int` | permute | Transpose | view | all | same | 1 | 1 | movedim | 是 |
| 1528 | `aten.movedim.intlist` | permute | Transpose | view | all | same | 1 | 1 | movedim | 是 |
| 1529 | `aten.numpy_T.a` | numpy_T | Transpose | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1530 | `aten.numpy_T.default` | numpy_T | Transpose | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1531 | `aten.permute.default` | permute | Transpose | view | all | same | 1 | 1 | permute | 是 |
| 1532 | `aten.permute_copy.default` | permute | Transpose | view | all | same | 1 | 1 | permute | 是 |
| 1533 | `aten.permute_copy.out` | permute_copy | Transpose | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1534 | `aten.swapaxes.default` | permute | Transpose | view | all | same | 1 | 1 | transpose | 是 |
| 1535 | `aten.swapaxes_.default` | swapaxes_ | Transpose | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1536 | `aten.swapdims.default` | permute | Transpose | view | all | same | 1 | 1 | transpose | 是 |
| 1537 | `aten.swapdims_.default` | swapdims_ | Transpose | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1538 | `aten.t.default` | permute | Transpose | view | all | same | 1 | 1 | t | 是 |
| 1539 | `aten.t_.default` | t_ | Transpose | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1540 | `aten.t_copy.default` | permute | Transpose | view | all | same | 1 | 1 | t | 是 |
| 1541 | `aten.t_copy.out` | t_copy | Transpose | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1542 | `aten.transpose.Dimname` | transpose | Transpose | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1543 | `aten.transpose.int` | permute | Transpose | view | all | same | 1 | 1 | transpose | 是 |
| 1544 | `aten.transpose_.default` | transpose_ | Transpose | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1545 | `aten.transpose_copy.int` | permute | Transpose | view | all | same | 1 | 1 | transpose | 是 |
| 1546 | `aten.transpose_copy.int_out` | transpose_copy | Transpose | — | 未知（mutation/out） | — | — | — | — | 否 |

## Concat

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1547 | `aten._stack.default` | _stack | Concat | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1548 | `aten._stack.out` | _stack | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1549 | `aten.block_diag.default` | block_diag | Concat | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1550 | `aten.block_diag.out` | block_diag | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1551 | `aten.cat.default` | cat | Concat | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1552 | `aten.cat.names` | cat | Concat | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1553 | `aten.cat.names_out` | cat | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1554 | `aten.cat.out` | cat | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1555 | `aten.column_stack.default` | column_stack | Concat | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1556 | `aten.column_stack.out` | column_stack | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1557 | `aten.concat.default` | concat | Concat | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1558 | `aten.concat.names` | concat | Concat | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1559 | `aten.concat.names_out` | concat | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1560 | `aten.concat.out` | concat | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1561 | `aten.concatenate.default` | concatenate | Concat | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1562 | `aten.concatenate.names` | concatenate | Concat | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1563 | `aten.concatenate.names_out` | concatenate | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1564 | `aten.concatenate.out` | concatenate | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1565 | `aten.dstack.default` | dstack | Concat | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1566 | `aten.dstack.out` | dstack | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1567 | `aten.hstack.default` | hstack | Concat | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1568 | `aten.hstack.out` | hstack | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1569 | `aten.row_stack.default` | row_stack | Concat | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1570 | `aten.row_stack.out` | row_stack | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1571 | `aten.stack.default` | stack | Concat | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1572 | `aten.stack.out` | stack | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1573 | `aten.vstack.default` | vstack | Concat | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1574 | `aten.vstack.out` | vstack | Concat | — | 未知（mutation/out） | — | — | — | — | 否 |

## Split

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1575 | `aten.chunk.default` | split | Split | view | all | same | 1 | 2 | split | 是 |
| 1576 | `aten.dsplit.array` | dsplit | Split | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1577 | `aten.dsplit.int` | dsplit | Split | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1578 | `aten.hsplit.array` | hsplit | Split | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1579 | `aten.hsplit.int` | hsplit | Split | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1580 | `aten.split.Tensor` | split | Split | view | all | same | 1 | 2 | split | 是 |
| 1581 | `aten.split.default` | split | Split | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1582 | `aten.split.sizes` | split | Split | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1583 | `aten.split.str` | split | Split | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1584 | `aten.split_copy.Tensor` | split_copy | Split | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1585 | `aten.split_copy.Tensor_out` | split_copy | Split | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1586 | `aten.split_with_sizes.default` | split | Split | view | all | same | 1 | 2 | split | 是 |
| 1587 | `aten.split_with_sizes_copy.default` | split_with_sizes_copy | Split | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1588 | `aten.split_with_sizes_copy.out` | split_with_sizes_copy | Split | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1589 | `aten.tensor_split.indices` | tensor_split | Split | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1590 | `aten.tensor_split.sections` | tensor_split | Split | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1591 | `aten.tensor_split.tensor_indices_or_sections` | tensor_split | Split | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1592 | `aten.unbind.Dimname` | unbind | Split | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1593 | `aten.unbind.int` | unbind | Split | view | all | same | 1 | 2 | unbind | 是 |
| 1594 | `aten.unbind_copy.int` | unbind_copy | Split | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1595 | `aten.unbind_copy.int_out` | unbind_copy | Split | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1596 | `aten.unsafe_chunk.default` | unsafe_chunk | Split | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1597 | `aten.unsafe_split.Tensor` | unsafe_split | Split | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1598 | `aten.unsafe_split.Tensor_out` | unsafe_split | Split | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1599 | `aten.unsafe_split_with_sizes.default` | unsafe_split_with_sizes | Split | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1600 | `aten.unsafe_split_with_sizes.out` | unsafe_split_with_sizes | Split | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1601 | `aten.vsplit.array` | vsplit | Split | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1602 | `aten.vsplit.int` | vsplit | Split | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |

## Gather

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1603 | `aten._embedding_bag.default` | _embedding_bag | Gather | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1604 | `aten._embedding_bag.out` | _embedding_bag | Gather | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1605 | `aten.embedding.default` | embedding | Gather | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1606 | `aten.embedding.out` | embedding | Gather | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1607 | `aten.embedding_bag.default` | embedding_bag | Gather | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1608 | `aten.embedding_bag.padding_idx` | embedding_bag | Gather | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1609 | `aten.gather.default` | gather | Gather | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1610 | `aten.gather.dimname` | gather | Gather | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1611 | `aten.gather.dimname_out` | gather | Gather | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1612 | `aten.gather.out` | gather | Gather | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1613 | `aten.index.Tensor` | index | Gather | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1614 | `aten.index.Tensor_hacked_twin` | index | Gather | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1615 | `aten.index.Tensor_out` | index | Gather | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1616 | `aten.index.list_Tensor` | index | Gather | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1617 | `aten.index.list_bool` | index | Gather | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1618 | `aten.index.list_float` | index | Gather | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1619 | `aten.index.list_int` | index | Gather | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1620 | `aten.index.list_str` | index | Gather | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1621 | `aten.index.str` | index | Gather | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1622 | `aten.index_select.default` | index_select | Gather | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1623 | `aten.index_select.dimname` | index_select | Gather | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1624 | `aten.index_select.dimname_out` | index_select | Gather | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1625 | `aten.index_select.out` | index_select | Gather | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1626 | `aten.masked_select.default` | masked_select | Gather | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1627 | `aten.masked_select.out` | masked_select | Gather | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1628 | `aten.take.default` | take | Gather | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1629 | `aten.take.out` | take | Gather | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1630 | `aten.take_along_dim.default` | take_along_dim | Gather | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1631 | `aten.take_along_dim.out` | take_along_dim | Gather | — | 未知（mutation/out） | — | — | — | — | 否 |

## Scatter

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1632 | `aten.as_strided_scatter.default` | as_strided_scatter | Scatter | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1633 | `aten.as_strided_scatter.out` | as_strided_scatter | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1634 | `aten.index_add.default` | index_add | Scatter | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1635 | `aten.index_add.dimname` | index_add | Scatter | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1636 | `aten.index_add.out` | index_add | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1637 | `aten.index_add_.default` | index_add_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1638 | `aten.index_copy.default` | index_copy | Scatter | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1639 | `aten.index_copy.dimname` | index_copy | Scatter | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1640 | `aten.index_copy.out` | index_copy | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1641 | `aten.index_copy_.default` | index_copy_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1642 | `aten.index_copy_.dimname` | index_copy_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1643 | `aten.index_fill.Dimname_Scalar` | index_fill | Scatter | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1644 | `aten.index_fill.Dimname_Tensor` | index_fill | Scatter | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1645 | `aten.index_fill.int_Scalar` | index_fill | Scatter | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1646 | `aten.index_fill.int_Scalar_out` | index_fill | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1647 | `aten.index_fill.int_Tensor` | index_fill | Scatter | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1648 | `aten.index_fill.int_Tensor_out` | index_fill | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1649 | `aten.index_fill_.Dimname_Scalar` | index_fill_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1650 | `aten.index_fill_.Dimname_Tensor` | index_fill_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1651 | `aten.index_fill_.int_Scalar` | index_fill_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1652 | `aten.index_fill_.int_Tensor` | index_fill_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1653 | `aten.index_put.default` | index_put | Scatter | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1654 | `aten.index_put.hacked_twin` | index_put | Scatter | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1655 | `aten.index_put.out` | index_put | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1656 | `aten.index_put_.default` | index_put_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1657 | `aten.index_put_.hacked_twin` | index_put_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1658 | `aten.index_reduce.default` | index_reduce | Scatter | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1659 | `aten.index_reduce.out` | index_reduce | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1660 | `aten.index_reduce_.default` | index_reduce_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1661 | `aten.masked_scatter.default` | masked_scatter | Scatter | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1662 | `aten.masked_scatter.out` | masked_scatter | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1663 | `aten.masked_scatter_.default` | masked_scatter_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1664 | `aten.one_hot.default` | one_hot | Scatter | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1665 | `aten.put.default` | put | Scatter | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1666 | `aten.put.out` | put | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1667 | `aten.put_.default` | put_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1668 | `aten.scatter.dimname_src` | scatter | Scatter | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1669 | `aten.scatter.dimname_value` | scatter | Scatter | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1670 | `aten.scatter.reduce` | scatter | Scatter | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1671 | `aten.scatter.reduce_out` | scatter | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1672 | `aten.scatter.src` | scatter | Scatter | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1673 | `aten.scatter.src_out` | scatter | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1674 | `aten.scatter.value` | scatter | Scatter | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1675 | `aten.scatter.value_out` | scatter | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1676 | `aten.scatter.value_reduce` | scatter | Scatter | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1677 | `aten.scatter.value_reduce_out` | scatter | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1678 | `aten.scatter_.reduce` | scatter_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1679 | `aten.scatter_.src` | scatter_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1680 | `aten.scatter_.value` | scatter_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1681 | `aten.scatter_.value_reduce` | scatter_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1682 | `aten.scatter_add.default` | scatter_add | Scatter | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1683 | `aten.scatter_add.dimname` | scatter_add | Scatter | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1684 | `aten.scatter_add.out` | scatter_add | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1685 | `aten.scatter_add_.default` | scatter_add_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1686 | `aten.scatter_reduce.two` | scatter_reduce | Scatter | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1687 | `aten.scatter_reduce.two_out` | scatter_reduce | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1688 | `aten.scatter_reduce_.two` | scatter_reduce_ | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1689 | `aten.select_scatter.default` | select_scatter | Scatter | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1690 | `aten.select_scatter.out` | select_scatter | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1691 | `aten.slice_scatter.default` | slice_scatter | Scatter | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1692 | `aten.slice_scatter.out` | slice_scatter | Scatter | — | 未知（mutation/out） | — | — | — | — | 否 |

## View

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1693 | `aten.alias.default` | alias | View | view | all | same | 1 | 1 | identity | 是 |
| 1694 | `aten.alias_copy.default` | alias_copy | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1695 | `aten.alias_copy.out` | alias_copy | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1696 | `aten.as_strided.default` | as_strided | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1697 | `aten.as_strided_.default` | as_strided_ | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1698 | `aten.as_strided_copy.default` | as_strided_copy | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1699 | `aten.as_strided_copy.out` | as_strided_copy | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1700 | `aten.clone.default` | clone | View | view | all | same | 1 | 1 | identity | 是 |
| 1701 | `aten.clone.out` | clone | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1702 | `aten.contiguous.default` | contiguous | View | view | all | same | 1 | 1 | identity | 是 |
| 1703 | `aten.detach.default` | detach | View | view | all | same | 1 | 1 | identity | 是 |
| 1704 | `aten.detach_.default` | detach_ | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1705 | `aten.detach_copy.default` | detach_copy | View | view | all | same | 1 | 1 | identity | 是 |
| 1706 | `aten.detach_copy.out` | detach_copy | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1707 | `aten.diag.default` | diag | View | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1708 | `aten.diag.out` | diag | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1709 | `aten.diag_embed.default` | diag_embed | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1710 | `aten.diag_embed.out` | diag_embed | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1711 | `aten.diagflat.default` | diagflat | View | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1712 | `aten.diagonal.Dimname` | diagonal | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1713 | `aten.diagonal.default` | diagonal | View | view | all | same | 1 | 1 | diagonal | 是 |
| 1714 | `aten.diagonal_copy.default` | diagonal_copy | View | view | all | same | 1 | 1 | diagonal | 是 |
| 1715 | `aten.diagonal_copy.out` | diagonal_copy | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1716 | `aten.diff.default` | diff | View | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1717 | `aten.diff.out` | diff | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1718 | `aten.flip.default` | flip | View | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1719 | `aten.flip.out` | flip | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1720 | `aten.fliplr.default` | fliplr | View | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1721 | `aten.flipud.default` | flipud | View | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1722 | `aten.narrow.Tensor` | narrow | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1723 | `aten.narrow.default` | narrow | View | view | all | same | 1 | 1 | narrow | 是 |
| 1724 | `aten.narrow_copy.default` | narrow_copy | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1725 | `aten.narrow_copy.out` | narrow_copy | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1726 | `aten.repeat.default` | repeat | View | view | all | same | 1 | 1 | repeat | 是 |
| 1727 | `aten.repeat.out` | repeat | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1728 | `aten.repeat_interleave.Tensor` | repeat_interleave | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1729 | `aten.repeat_interleave.Tensor_out` | repeat_interleave | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1730 | `aten.repeat_interleave.self_Tensor` | repeat_interleave | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1731 | `aten.repeat_interleave.self_int` | repeat_interleave | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1732 | `aten.roll.default` | roll | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1733 | `aten.roll.out` | roll | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1734 | `aten.rot90.default` | rot90 | View | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1735 | `aten.rot90.out` | rot90 | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1736 | `aten.select.Dimname` | select | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1737 | `aten.select.int` | select | View | view | all | same | 1 | 1 | select | 是 |
| 1738 | `aten.select.t` | select | View | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1739 | `aten.select_copy.int` | select_copy | View | view | all | same | 1 | 1 | select | 是 |
| 1740 | `aten.select_copy.int_out` | select_copy | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1741 | `aten.slice.Tensor` | slice | View | view | all | same | 1 | 1 | slice | 是 |
| 1742 | `aten.slice.str` | slice | View | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1743 | `aten.slice.t` | slice | View | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1744 | `aten.slice_copy.Tensor` | slice_copy | View | view | all | same | 1 | 1 | slice | 是 |
| 1745 | `aten.slice_copy.Tensor_out` | slice_copy | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1746 | `aten.slice_inverse.default` | slice_inverse | View | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1747 | `aten.squeeze.default` | squeeze | View | view | all | same | 1 | 1 | squeeze_all | 是 |
| 1748 | `aten.squeeze.dim` | squeeze | View | view | all | same | 1 | 1 | squeeze | 是 |
| 1749 | `aten.squeeze.dimname` | squeeze | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1750 | `aten.squeeze.dims` | squeeze | View | view | all | same | 1 | 1 | squeeze | 是 |
| 1751 | `aten.squeeze_.default` | squeeze_ | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1752 | `aten.squeeze_.dim` | squeeze_ | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1753 | `aten.squeeze_.dimname` | squeeze_ | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1754 | `aten.squeeze_.dims` | squeeze_ | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1755 | `aten.squeeze_copy.default` | squeeze_copy | View | view | all | same | 1 | 1 | squeeze_all | 是 |
| 1756 | `aten.squeeze_copy.dim` | squeeze_copy | View | view | all | same | 1 | 1 | squeeze | 是 |
| 1757 | `aten.squeeze_copy.dim_out` | squeeze_copy | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1758 | `aten.squeeze_copy.dims` | squeeze_copy | View | view | all | same | 1 | 1 | squeeze | 是 |
| 1759 | `aten.squeeze_copy.dims_out` | squeeze_copy | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1760 | `aten.squeeze_copy.out` | squeeze_copy | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1761 | `aten.tile.default` | tile | View | view | all | same | 1 | 1 | repeat | 是 |
| 1762 | `aten.tril.default` | tril | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1763 | `aten.tril.out` | tril | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1764 | `aten.tril_.default` | tril_ | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1765 | `aten.triu.default` | triu | View | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1766 | `aten.triu.out` | triu | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1767 | `aten.triu_.default` | triu_ | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1768 | `aten.unfold.default` | unfold | View | view | all | same | 1 | 1 | unfold | 是 |
| 1769 | `aten.unfold_copy.default` | unfold_copy | View | view | all | same | 1 | 1 | unfold | 是 |
| 1770 | `aten.unfold_copy.out` | unfold_copy | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1771 | `aten.unsqueeze.default` | unsqueeze | View | view | all | same | 1 | 1 | unsqueeze | 是 |
| 1772 | `aten.unsqueeze_.default` | unsqueeze_ | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1773 | `aten.unsqueeze_copy.default` | unsqueeze_copy | View | view | all | same | 1 | 1 | unsqueeze | 是 |
| 1774 | `aten.unsqueeze_copy.out` | unsqueeze_copy | View | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1775 | `aten.view_as_complex.default` | view_as_complex | View | view | float_complex_view | complex | 1 | 1 | real_complex | 是 |
| 1776 | `aten.view_as_real.default` | view_as_real | View | view | complex | real | 1 | 1 | complex_real | 是 |

## Sort

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1777 | `aten._unique.default` | _unique | Sort | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1778 | `aten._unique.out` | _unique | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1779 | `aten._unique2.default` | _unique2 | Sort | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1780 | `aten._unique2.out` | _unique2 | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1781 | `aten.argsort.default` | argsort | Sort | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1782 | `aten.argsort.dimname` | argsort | Sort | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1783 | `aten.argsort.stable` | argsort | Sort | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1784 | `aten.argsort.stable_out` | argsort | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1785 | `aten.argwhere.default` | argwhere | Sort | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1786 | `aten.bincount.default` | bincount | Sort | — | 参考 T25（CPU/packet） | — | — | — | — | 否 |
| 1787 | `aten.bincount.out` | bincount | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1788 | `aten.bucketize.Scalar` | bucketize | Sort | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1789 | `aten.bucketize.Scalar_out` | bucketize | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1790 | `aten.bucketize.Tensor` | bucketize | Sort | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1791 | `aten.bucketize.Tensor_out` | bucketize | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1792 | `aten.histc.default` | histc | Sort | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 1793 | `aten.histc.out` | histc | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1794 | `aten.histogram.bin_ct` | histogram | Sort | — | 参考 T16（CPU/packet） | — | — | — | — | 否 |
| 1795 | `aten.histogram.bin_ct_out` | histogram | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1796 | `aten.histogram.bins_tensor` | histogram | Sort | — | 参考 T16（CPU/packet） | — | — | — | — | 否 |
| 1797 | `aten.histogram.bins_tensor_out` | histogram | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1798 | `aten.histogramdd.TensorList_bins` | histogramdd | Sort | — | 参考 T16（CPU/packet） | — | — | — | — | 否 |
| 1799 | `aten.histogramdd.default` | histogramdd | Sort | — | 参考 T16（CPU/packet） | — | — | — | — | 否 |
| 1800 | `aten.histogramdd.int_bins` | histogramdd | Sort | — | 参考 T16（CPU/packet） | — | — | — | — | 否 |
| 1801 | `aten.isin.Scalar_Tensor` | isin | Sort | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1802 | `aten.isin.Scalar_Tensor_out` | isin | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1803 | `aten.isin.Tensor_Scalar` | isin | Sort | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1804 | `aten.isin.Tensor_Scalar_out` | isin | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1805 | `aten.isin.Tensor_Tensor` | isin | Sort | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1806 | `aten.isin.Tensor_Tensor_out` | isin | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1807 | `aten.msort.default` | msort | Sort | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1808 | `aten.msort.out` | msort | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1809 | `aten.nanquantile.default` | nanquantile | Sort | — | 参考 T16（CPU/packet） | — | — | — | — | 否 |
| 1810 | `aten.nanquantile.out` | nanquantile | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1811 | `aten.nanquantile.scalar` | nanquantile | Sort | — | 参考 T16（CPU/packet） | — | — | — | — | 否 |
| 1812 | `aten.nanquantile.scalar_out` | nanquantile | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1813 | `aten.nonzero.default` | nonzero | Sort | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1814 | `aten.nonzero.out` | nonzero | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1815 | `aten.nonzero_static.default` | nonzero_static | Sort | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1816 | `aten.nonzero_static.out` | nonzero_static | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1817 | `aten.quantile.default` | quantile | Sort | — | 参考 T16（CPU/packet） | — | — | — | — | 否 |
| 1818 | `aten.quantile.out` | quantile | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1819 | `aten.quantile.scalar` | quantile | Sort | — | 参考 T16（CPU/packet） | — | — | — | — | 否 |
| 1820 | `aten.quantile.scalar_out` | quantile | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1821 | `aten.searchsorted.Scalar` | searchsorted | Sort | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1822 | `aten.searchsorted.Scalar_out` | searchsorted | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1823 | `aten.searchsorted.Tensor` | searchsorted | Sort | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1824 | `aten.searchsorted.Tensor_out` | searchsorted | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1825 | `aten.sort.Tensor` | sort | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1826 | `aten.sort.any` | sort | Sort | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1827 | `aten.sort.bool` | sort | Sort | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1828 | `aten.sort.default` | sort | Sort | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1829 | `aten.sort.dimname` | sort | Sort | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1830 | `aten.sort.dimname_stable` | sort | Sort | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1831 | `aten.sort.dimname_values` | sort | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1832 | `aten.sort.dimname_values_stable` | sort | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1833 | `aten.sort.float` | sort | Sort | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1834 | `aten.sort.int` | sort | Sort | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1835 | `aten.sort.stable` | sort | Sort | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1836 | `aten.sort.str` | sort | Sort | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 1837 | `aten.sort.values` | sort | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1838 | `aten.sort.values_stable` | sort | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1839 | `aten.unique_consecutive.default` | unique_consecutive | Sort | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 1840 | `aten.unique_consecutive.out` | unique_consecutive | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1841 | `aten.unique_dim.default` | unique_dim | Sort | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1842 | `aten.unique_dim.out` | unique_dim | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1843 | `aten.unique_dim_consecutive.default` | unique_dim_consecutive | Sort | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1844 | `aten.unique_dim_consecutive.out` | unique_dim_consecutive | Sort | — | 未知（mutation/out） | — | — | — | — | 否 |

## Norm

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1845 | `aten._batch_norm_impl_index.default` | _batch_norm_impl_index | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1846 | `aten._batch_norm_no_update.default` | _batch_norm_no_update | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1847 | `aten._batch_norm_no_update.out` | _batch_norm_no_update | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1848 | `aten._batch_norm_with_update.default` | _batch_norm_with_update | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1849 | `aten._batch_norm_with_update.out` | _batch_norm_with_update | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1850 | `aten._batch_norm_with_update_functional.default` | _batch_norm_with_update_functional | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1851 | `aten._native_batch_norm_legit.default` | _native_batch_norm_legit | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1852 | `aten._native_batch_norm_legit.no_stats` | _native_batch_norm_legit | Norm | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 1853 | `aten._native_batch_norm_legit.no_stats_out` | _native_batch_norm_legit | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1854 | `aten._native_batch_norm_legit.out` | _native_batch_norm_legit | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1855 | `aten._native_batch_norm_legit_functional.default` | _native_batch_norm_legit_functional | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1856 | `aten._native_batch_norm_legit_no_training.default` | _native_batch_norm_legit_no_training | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1857 | `aten._native_batch_norm_legit_no_training.out` | _native_batch_norm_legit_no_training | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1858 | `aten._weight_norm.default` | _weight_norm | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1859 | `aten._weight_norm_interface.default` | _weight_norm_interface | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1860 | `aten._weight_norm_interface.out` | _weight_norm_interface | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1861 | `aten.batch_norm.default` | batch_norm | Norm | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 1862 | `aten.batch_norm_elemt.default` | batch_norm_elemt | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1863 | `aten.batch_norm_elemt.out` | batch_norm_elemt | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1864 | `aten.batch_norm_gather_stats.default` | batch_norm_gather_stats | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1865 | `aten.batch_norm_gather_stats.out` | batch_norm_gather_stats | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1866 | `aten.batch_norm_gather_stats_with_counts.default` | batch_norm_gather_stats_with_counts | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1867 | `aten.batch_norm_gather_stats_with_counts.out` | batch_norm_gather_stats_with_counts | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1868 | `aten.batch_norm_stats.default` | batch_norm_stats | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1869 | `aten.batch_norm_stats.out` | batch_norm_stats | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1870 | `aten.batch_norm_update_stats.default` | batch_norm_update_stats | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1871 | `aten.batch_norm_update_stats.out` | batch_norm_update_stats | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1872 | `aten.cudnn_batch_norm.default` | cudnn_batch_norm | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1873 | `aten.cudnn_batch_norm.out` | cudnn_batch_norm | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1874 | `aten.group_norm.default` | group_norm | Norm | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 1875 | `aten.instance_norm.default` | instance_norm | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1876 | `aten.layer_norm.default` | layer_norm | Norm | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 1877 | `aten.miopen_batch_norm.default` | miopen_batch_norm | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1878 | `aten.miopen_batch_norm.out` | miopen_batch_norm | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1879 | `aten.native_batch_norm.default` | native_batch_norm | Norm | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 1880 | `aten.native_batch_norm.out` | native_batch_norm | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1881 | `aten.native_group_norm.default` | native_group_norm | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1882 | `aten.native_group_norm.out` | native_group_norm | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1883 | `aten.native_layer_norm.default` | native_layer_norm | Norm | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 1884 | `aten.native_layer_norm.out` | native_layer_norm | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1885 | `aten.norm_except_dim.default` | norm_except_dim | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1886 | `aten.quantized_batch_norm.default` | quantized_batch_norm | Norm | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1887 | `aten.quantized_batch_norm.out` | quantized_batch_norm | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1888 | `aten.renorm.default` | renorm | Norm | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 1889 | `aten.renorm.out` | renorm | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1890 | `aten.renorm_.default` | renorm_ | Norm | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1891 | `aten.rms_norm.default` | rms_norm | Norm | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |

## MatMul

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1892 | `aten._addmm_activation.default` | _addmm_activation | MatMul | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1893 | `aten._addmm_activation.out` | _addmm_activation | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1894 | `aten._prelu_kernel.default` | _prelu_kernel | MatMul | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1895 | `aten._scaled_mm.default` | _scaled_mm | MatMul | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1896 | `aten._scaled_mm.out` | _scaled_mm | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1897 | `aten.addbmm.default` | addbmm | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1898 | `aten.addbmm.out` | addbmm | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1899 | `aten.addbmm_.default` | addbmm_ | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1900 | `aten.addmm.default` | addmm | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1901 | `aten.addmm.dtype` | addmm | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1902 | `aten.addmm.dtype_out` | addmm | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1903 | `aten.addmm.out` | addmm | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1904 | `aten.addmm_.default` | addmm_ | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1905 | `aten.addmv.default` | addmv | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1906 | `aten.addmv.out` | addmv | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1907 | `aten.addmv_.default` | addmv_ | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1908 | `aten.addr.default` | addr | MatMul | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1909 | `aten.addr.out` | addr | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1910 | `aten.addr_.default` | addr_ | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1911 | `aten.baddbmm.default` | baddbmm | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1912 | `aten.baddbmm.dtype` | baddbmm | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1913 | `aten.baddbmm.dtype_out` | baddbmm | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1914 | `aten.baddbmm.out` | baddbmm | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1915 | `aten.baddbmm_.default` | baddbmm_ | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1916 | `aten.bilinear.default` | bilinear | MatMul | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 1917 | `aten.bmm.default` | bmm | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1918 | `aten.bmm.dtype` | bmm | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1919 | `aten.bmm.dtype_out` | bmm | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1920 | `aten.bmm.out` | bmm | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1921 | `aten.dot.default` | dot | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1922 | `aten.dot.out` | dot | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1923 | `aten.einsum.default` | einsum | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1924 | `aten.einsum.sublist` | einsum | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1925 | `aten.ger.default` | ger | MatMul | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1926 | `aten.ger.out` | ger | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1927 | `aten.inner.default` | inner | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1928 | `aten.inner.out` | inner | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1929 | `aten.linear.default` | linear | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1930 | `aten.linear.out` | linear | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1931 | `aten.matmul.default` | matmul | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1932 | `aten.matmul.out` | matmul | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1933 | `aten.mm.default` | mm | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1934 | `aten.mm.dtype` | mm | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1935 | `aten.mm.dtype_out` | mm | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1936 | `aten.mm.out` | mm | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1937 | `aten.mv.default` | mv | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1938 | `aten.mv.out` | mv | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1939 | `aten.outer.default` | outer | MatMul | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1940 | `aten.outer.out` | outer | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1941 | `aten.prelu.default` | prelu | MatMul | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1942 | `aten.vdot.default` | vdot | MatMul | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1943 | `aten.vdot.out` | vdot | MatMul | — | 未知（mutation/out） | — | — | — | — | 否 |

## Linalg

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 1944 | `aten._linalg_check_errors.default` | _linalg_check_errors | Linalg | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1945 | `aten._linalg_det.default` | _linalg_det | Linalg | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1946 | `aten._linalg_det.result` | _linalg_det | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1947 | `aten._linalg_eigh.default` | _linalg_eigh | Linalg | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1948 | `aten._linalg_eigh.eigenvalues` | _linalg_eigh | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1949 | `aten._linalg_eigvals.default` | _linalg_eigvals | Linalg | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1950 | `aten._linalg_slogdet.default` | _linalg_slogdet | Linalg | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1951 | `aten._linalg_slogdet.sign` | _linalg_slogdet | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1952 | `aten._linalg_solve_ex.default` | _linalg_solve_ex | Linalg | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1953 | `aten._linalg_solve_ex.result` | _linalg_solve_ex | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1954 | `aten._linalg_svd.U` | _linalg_svd | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1955 | `aten._linalg_svd.default` | _linalg_svd | Linalg | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 1956 | `aten.cdist.default` | cdist | Linalg | — | 参考 T16（CPU/packet） | — | — | — | — | 否 |
| 1957 | `aten.cholesky.default` | cholesky | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1958 | `aten.cholesky.out` | cholesky | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1959 | `aten.cholesky_inverse.default` | cholesky_inverse | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1960 | `aten.cholesky_inverse.out` | cholesky_inverse | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1961 | `aten.cholesky_solve.default` | cholesky_solve | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1962 | `aten.cholesky_solve.out` | cholesky_solve | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1963 | `aten.combinations.default` | combinations | Linalg | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1964 | `aten.corrcoef.default` | corrcoef | Linalg | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1965 | `aten.cov.default` | cov | Linalg | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1966 | `aten.cross.default` | cross | Linalg | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1967 | `aten.cross.out` | cross | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1968 | `aten.det.default` | det | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1969 | `aten.inverse.default` | inverse | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1970 | `aten.inverse.out` | inverse | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1971 | `aten.kron.default` | kron | Linalg | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 1972 | `aten.kron.out` | kron | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1973 | `aten.linalg_cholesky.default` | linalg_cholesky | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1974 | `aten.linalg_cholesky.out` | linalg_cholesky | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1975 | `aten.linalg_cholesky_ex.L` | linalg_cholesky_ex | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1976 | `aten.linalg_cholesky_ex.default` | linalg_cholesky_ex | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1977 | `aten.linalg_cond.default` | linalg_cond | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1978 | `aten.linalg_cond.out` | linalg_cond | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1979 | `aten.linalg_cond.p_str` | linalg_cond | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1980 | `aten.linalg_cond.p_str_out` | linalg_cond | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1981 | `aten.linalg_cross.default` | linalg_cross | Linalg | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 1982 | `aten.linalg_cross.out` | linalg_cross | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1983 | `aten.linalg_det.default` | linalg_det | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1984 | `aten.linalg_det.out` | linalg_det | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1985 | `aten.linalg_diagonal.default` | linalg_diagonal | Linalg | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 1986 | `aten.linalg_eig.default` | linalg_eig | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1987 | `aten.linalg_eig.out` | linalg_eig | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1988 | `aten.linalg_eigh.default` | linalg_eigh | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1989 | `aten.linalg_eigh.eigvals` | linalg_eigh | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1990 | `aten.linalg_eigvals.default` | linalg_eigvals | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1991 | `aten.linalg_eigvals.out` | linalg_eigvals | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1992 | `aten.linalg_eigvalsh.default` | linalg_eigvalsh | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1993 | `aten.linalg_eigvalsh.out` | linalg_eigvalsh | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1994 | `aten.linalg_householder_product.default` | linalg_householder_product | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1995 | `aten.linalg_householder_product.out` | linalg_householder_product | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1996 | `aten.linalg_inv.default` | linalg_inv | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1997 | `aten.linalg_inv.out` | linalg_inv | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 1998 | `aten.linalg_inv_ex.default` | linalg_inv_ex | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 1999 | `aten.linalg_inv_ex.inverse` | linalg_inv_ex | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2000 | `aten.linalg_ldl_factor.default` | linalg_ldl_factor | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2001 | `aten.linalg_ldl_factor.out` | linalg_ldl_factor | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2002 | `aten.linalg_ldl_factor_ex.default` | linalg_ldl_factor_ex | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2003 | `aten.linalg_ldl_factor_ex.out` | linalg_ldl_factor_ex | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2004 | `aten.linalg_ldl_solve.default` | linalg_ldl_solve | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2005 | `aten.linalg_ldl_solve.out` | linalg_ldl_solve | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2006 | `aten.linalg_lstsq.default` | linalg_lstsq | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2007 | `aten.linalg_lstsq.out` | linalg_lstsq | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2008 | `aten.linalg_lu.default` | linalg_lu | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2009 | `aten.linalg_lu.out` | linalg_lu | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2010 | `aten.linalg_lu_factor.default` | linalg_lu_factor | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2011 | `aten.linalg_lu_factor.out` | linalg_lu_factor | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2012 | `aten.linalg_lu_factor_ex.default` | linalg_lu_factor_ex | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2013 | `aten.linalg_lu_factor_ex.out` | linalg_lu_factor_ex | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2014 | `aten.linalg_lu_solve.default` | linalg_lu_solve | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2015 | `aten.linalg_lu_solve.out` | linalg_lu_solve | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2016 | `aten.linalg_matmul.default` | linalg_matmul | Linalg | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 2017 | `aten.linalg_matmul.out` | linalg_matmul | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2018 | `aten.linalg_matrix_exp.default` | linalg_matrix_exp | Linalg | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 2019 | `aten.linalg_matrix_exp.out` | linalg_matrix_exp | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2020 | `aten.linalg_matrix_norm.default` | linalg_matrix_norm | Linalg | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 2021 | `aten.linalg_matrix_norm.out` | linalg_matrix_norm | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2022 | `aten.linalg_matrix_norm.str_ord` | linalg_matrix_norm | Linalg | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 2023 | `aten.linalg_matrix_norm.str_ord_out` | linalg_matrix_norm | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2024 | `aten.linalg_matrix_power.default` | linalg_matrix_power | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2025 | `aten.linalg_matrix_power.out` | linalg_matrix_power | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2026 | `aten.linalg_matrix_rank.atol_rtol_float` | linalg_matrix_rank | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2027 | `aten.linalg_matrix_rank.atol_rtol_float_out` | linalg_matrix_rank | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2028 | `aten.linalg_matrix_rank.atol_rtol_tensor` | linalg_matrix_rank | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2029 | `aten.linalg_matrix_rank.atol_rtol_tensor_out` | linalg_matrix_rank | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2030 | `aten.linalg_matrix_rank.default` | linalg_matrix_rank | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2031 | `aten.linalg_matrix_rank.out` | linalg_matrix_rank | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2032 | `aten.linalg_matrix_rank.out_tol_tensor` | linalg_matrix_rank | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2033 | `aten.linalg_matrix_rank.tol_tensor` | linalg_matrix_rank | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2034 | `aten.linalg_multi_dot.default` | linalg_multi_dot | Linalg | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 2035 | `aten.linalg_multi_dot.out` | linalg_multi_dot | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2036 | `aten.linalg_norm.default` | linalg_norm | Linalg | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 2037 | `aten.linalg_norm.ord_str` | linalg_norm | Linalg | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 2038 | `aten.linalg_norm.ord_str_out` | linalg_norm | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2039 | `aten.linalg_norm.out` | linalg_norm | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2040 | `aten.linalg_pinv.atol_rtol_float` | linalg_pinv | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2041 | `aten.linalg_pinv.atol_rtol_float_out` | linalg_pinv | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2042 | `aten.linalg_pinv.atol_rtol_tensor` | linalg_pinv | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2043 | `aten.linalg_pinv.atol_rtol_tensor_out` | linalg_pinv | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2044 | `aten.linalg_pinv.default` | linalg_pinv | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2045 | `aten.linalg_pinv.out` | linalg_pinv | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2046 | `aten.linalg_pinv.out_rcond_tensor` | linalg_pinv | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2047 | `aten.linalg_pinv.rcond_tensor` | linalg_pinv | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2048 | `aten.linalg_qr.default` | linalg_qr | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2049 | `aten.linalg_qr.out` | linalg_qr | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2050 | `aten.linalg_slogdet.default` | linalg_slogdet | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2051 | `aten.linalg_slogdet.out` | linalg_slogdet | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2052 | `aten.linalg_solve.default` | linalg_solve | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2053 | `aten.linalg_solve.out` | linalg_solve | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2054 | `aten.linalg_solve_ex.default` | linalg_solve_ex | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2055 | `aten.linalg_solve_ex.out` | linalg_solve_ex | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2056 | `aten.linalg_solve_triangular.default` | linalg_solve_triangular | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2057 | `aten.linalg_solve_triangular.out` | linalg_solve_triangular | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2058 | `aten.linalg_svd.U` | linalg_svd | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2059 | `aten.linalg_svd.default` | linalg_svd | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2060 | `aten.linalg_svdvals.default` | linalg_svdvals | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2061 | `aten.linalg_svdvals.out` | linalg_svdvals | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2062 | `aten.linalg_tensorinv.default` | linalg_tensorinv | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2063 | `aten.linalg_tensorinv.out` | linalg_tensorinv | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2064 | `aten.linalg_tensorsolve.default` | linalg_tensorsolve | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2065 | `aten.linalg_tensorsolve.out` | linalg_tensorsolve | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2066 | `aten.linalg_vander.default` | linalg_vander | Linalg | — | 参考 T29（CPU/packet） | — | — | — | — | 否 |
| 2067 | `aten.linalg_vecdot.default` | linalg_vecdot | Linalg | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 2068 | `aten.linalg_vecdot.out` | linalg_vecdot | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2069 | `aten.logdet.default` | logdet | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2070 | `aten.lu_solve.default` | lu_solve | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2071 | `aten.lu_solve.out` | lu_solve | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2072 | `aten.lu_unpack.default` | lu_unpack | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2073 | `aten.lu_unpack.out` | lu_unpack | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2074 | `aten.matrix_exp.default` | matrix_exp | Linalg | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 2075 | `aten.matrix_power.default` | matrix_power | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2076 | `aten.matrix_power.out` | matrix_power | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2077 | `aten.pdist.default` | pdist | Linalg | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2078 | `aten.pinverse.default` | pinverse | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2079 | `aten.qr.Q` | qr | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2080 | `aten.qr.default` | qr | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2081 | `aten.slogdet.default` | slogdet | Linalg | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2082 | `aten.slogdet.out` | slogdet | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2083 | `aten.svd.U` | svd | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2084 | `aten.svd.default` | svd | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2085 | `aten.trace.default` | trace | Linalg | — | 参考 T29（CPU/packet） | — | — | — | — | 否 |
| 2086 | `aten.trace.out` | trace | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2087 | `aten.triangular_solve.X` | triangular_solve | Linalg | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2088 | `aten.triangular_solve.default` | triangular_solve | Linalg | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2089 | `aten.vander.default` | vander | Linalg | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |

## Conv

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 2090 | `aten._conv_depthwise2d.default` | _conv_depthwise2d | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2091 | `aten._conv_depthwise2d.out` | _conv_depthwise2d | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2092 | `aten._convert_indices_from_coo_to_csr.default` | _convert_indices_from_coo_to_csr | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2093 | `aten._convert_indices_from_coo_to_csr.out` | _convert_indices_from_coo_to_csr | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2094 | `aten._convert_indices_from_csr_to_coo.default` | _convert_indices_from_csr_to_coo | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2095 | `aten._convert_indices_from_csr_to_coo.out` | _convert_indices_from_csr_to_coo | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2096 | `aten._convert_weight_to_int4pack.default` | _convert_weight_to_int4pack | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2097 | `aten._convert_weight_to_int4pack_for_cpu.default` | _convert_weight_to_int4pack_for_cpu | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2098 | `aten._convolution.default` | _convolution | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2099 | `aten._convolution.deprecated` | _convolution | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2100 | `aten._convolution.out` | _convolution | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2101 | `aten._convolution_mode.default` | _convolution_mode | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2102 | `aten._mps_convolution.default` | _mps_convolution | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2103 | `aten._mps_convolution.out` | _mps_convolution | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2104 | `aten._mps_convolution_transpose.default` | _mps_convolution_transpose | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2105 | `aten._mps_convolution_transpose.out` | _mps_convolution_transpose | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2106 | `aten._nnpack_spatial_convolution.default` | _nnpack_spatial_convolution | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2107 | `aten._nnpack_spatial_convolution.out` | _nnpack_spatial_convolution | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2108 | `aten._slow_conv2d_forward.default` | _slow_conv2d_forward | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2109 | `aten._slow_conv2d_forward.output` | _slow_conv2d_forward | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2110 | `aten.conv1d.default` | conv1d | Conv | — | 参考 T20（CPU/packet） | — | — | — | — | 否 |
| 2111 | `aten.conv1d.padding` | conv1d | Conv | — | 参考 T20（CPU/packet） | — | — | — | — | 否 |
| 2112 | `aten.conv2d.default` | conv2d | Conv | — | 参考 T20（CPU/packet） | — | — | — | — | 否 |
| 2113 | `aten.conv2d.padding` | conv2d | Conv | — | 参考 T20（CPU/packet） | — | — | — | — | 否 |
| 2114 | `aten.conv3d.default` | conv3d | Conv | — | 参考 T20（CPU/packet） | — | — | — | — | 否 |
| 2115 | `aten.conv3d.padding` | conv3d | Conv | — | 参考 T20（CPU/packet） | — | — | — | — | 否 |
| 2116 | `aten.conv_depthwise3d.default` | conv_depthwise3d | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2117 | `aten.conv_depthwise3d.out` | conv_depthwise3d | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2118 | `aten.conv_tbc.default` | conv_tbc | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2119 | `aten.conv_tbc.out` | conv_tbc | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2120 | `aten.conv_transpose1d.default` | conv_transpose1d | Conv | — | 参考 T20（CPU/packet） | — | — | — | — | 否 |
| 2121 | `aten.conv_transpose2d.input` | conv_transpose2d | Conv | — | 参考 T20（CPU/packet） | — | — | — | — | 否 |
| 2122 | `aten.conv_transpose3d.input` | conv_transpose3d | Conv | — | 参考 T20（CPU/packet） | — | — | — | — | 否 |
| 2123 | `aten.convolution.default` | convolution | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2124 | `aten.convolution.out` | convolution | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2125 | `aten.convolution_overrideable.default` | convolution_overrideable | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2126 | `aten.convolution_overrideable.out` | convolution_overrideable | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2127 | `aten.cudnn_convolution.default` | cudnn_convolution | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2128 | `aten.cudnn_convolution.out` | cudnn_convolution | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2129 | `aten.cudnn_convolution_add_relu.default` | cudnn_convolution_add_relu | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2130 | `aten.cudnn_convolution_add_relu.out` | cudnn_convolution_add_relu | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2131 | `aten.cudnn_convolution_relu.default` | cudnn_convolution_relu | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2132 | `aten.cudnn_convolution_relu.out` | cudnn_convolution_relu | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2133 | `aten.cudnn_convolution_transpose.default` | cudnn_convolution_transpose | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2134 | `aten.cudnn_convolution_transpose.out` | cudnn_convolution_transpose | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2135 | `aten.miopen_convolution.default` | miopen_convolution | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2136 | `aten.miopen_convolution.out` | miopen_convolution | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2137 | `aten.miopen_convolution_add_relu.default` | miopen_convolution_add_relu | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2138 | `aten.miopen_convolution_relu.default` | miopen_convolution_relu | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2139 | `aten.miopen_convolution_transpose.default` | miopen_convolution_transpose | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2140 | `aten.miopen_convolution_transpose.out` | miopen_convolution_transpose | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2141 | `aten.miopen_depthwise_convolution.default` | miopen_depthwise_convolution | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2142 | `aten.miopen_depthwise_convolution.out` | miopen_depthwise_convolution | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2143 | `aten.mkldnn_convolution.default` | mkldnn_convolution | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2144 | `aten.mkldnn_convolution.out` | mkldnn_convolution | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2145 | `aten.mkldnn_reorder_conv2d_weight.default` | mkldnn_reorder_conv2d_weight | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2146 | `aten.mkldnn_reorder_conv2d_weight.out` | mkldnn_reorder_conv2d_weight | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2147 | `aten.mkldnn_reorder_conv3d_weight.default` | mkldnn_reorder_conv3d_weight | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2148 | `aten.mkldnn_reorder_conv3d_weight.out` | mkldnn_reorder_conv3d_weight | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2149 | `aten.slow_conv3d.default` | slow_conv3d | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2150 | `aten.slow_conv3d.out` | slow_conv3d | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2151 | `aten.slow_conv3d_forward.default` | slow_conv3d_forward | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2152 | `aten.slow_conv3d_forward.output` | slow_conv3d_forward | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2153 | `aten.slow_conv_dilated2d.default` | slow_conv_dilated2d | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2154 | `aten.slow_conv_dilated2d.out` | slow_conv_dilated2d | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2155 | `aten.slow_conv_dilated3d.default` | slow_conv_dilated3d | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2156 | `aten.slow_conv_dilated3d.out` | slow_conv_dilated3d | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2157 | `aten.slow_conv_transpose2d.default` | slow_conv_transpose2d | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2158 | `aten.slow_conv_transpose2d.out` | slow_conv_transpose2d | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2159 | `aten.slow_conv_transpose3d.default` | slow_conv_transpose3d | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2160 | `aten.slow_conv_transpose3d.out` | slow_conv_transpose3d | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2161 | `aten.thnn_conv2d.default` | thnn_conv2d | Conv | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2162 | `aten.thnn_conv2d.out` | thnn_conv2d | Conv | — | 未知（mutation/out） | — | — | — | — | 否 |

## Pool

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 2163 | `aten._adaptive_avg_pool2d.default` | _adaptive_avg_pool2d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2164 | `aten._adaptive_avg_pool2d.out` | _adaptive_avg_pool2d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2165 | `aten._adaptive_avg_pool3d.default` | _adaptive_avg_pool3d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2166 | `aten._adaptive_avg_pool3d.out` | _adaptive_avg_pool3d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2167 | `aten.adaptive_avg_pool1d.default` | adaptive_avg_pool1d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2168 | `aten.adaptive_avg_pool1d.out` | adaptive_avg_pool1d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2169 | `aten.adaptive_avg_pool2d.default` | adaptive_avg_pool2d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2170 | `aten.adaptive_avg_pool2d.out` | adaptive_avg_pool2d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2171 | `aten.adaptive_avg_pool3d.default` | adaptive_avg_pool3d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2172 | `aten.adaptive_avg_pool3d.out` | adaptive_avg_pool3d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2173 | `aten.adaptive_max_pool1d.default` | adaptive_max_pool1d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2174 | `aten.adaptive_max_pool2d.default` | adaptive_max_pool2d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2175 | `aten.adaptive_max_pool2d.out` | adaptive_max_pool2d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2176 | `aten.adaptive_max_pool3d.default` | adaptive_max_pool3d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2177 | `aten.adaptive_max_pool3d.out` | adaptive_max_pool3d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2178 | `aten.avg_pool1d.default` | avg_pool1d | Pool | — | 参考 T19（CPU/packet） | — | — | — | — | 否 |
| 2179 | `aten.avg_pool1d.out` | avg_pool1d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2180 | `aten.avg_pool2d.default` | avg_pool2d | Pool | — | 参考 T19（CPU/packet） | — | — | — | — | 否 |
| 2181 | `aten.avg_pool2d.out` | avg_pool2d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2182 | `aten.avg_pool3d.default` | avg_pool3d | Pool | — | 参考 T21（CPU/packet） | — | — | — | — | 否 |
| 2183 | `aten.avg_pool3d.out` | avg_pool3d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2184 | `aten.fractional_max_pool2d.default` | fractional_max_pool2d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2185 | `aten.fractional_max_pool2d.output` | fractional_max_pool2d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2186 | `aten.fractional_max_pool3d.default` | fractional_max_pool3d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2187 | `aten.fractional_max_pool3d.output` | fractional_max_pool3d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2188 | `aten.max_pool1d.default` | max_pool1d | Pool | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2189 | `aten.max_pool1d_with_indices.default` | max_pool1d_with_indices | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2190 | `aten.max_pool2d.default` | max_pool2d | Pool | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 2191 | `aten.max_pool2d_with_indices.default` | max_pool2d_with_indices | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2192 | `aten.max_pool2d_with_indices.out` | max_pool2d_with_indices | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2193 | `aten.max_pool3d.default` | max_pool3d | Pool | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 2194 | `aten.max_pool3d_with_indices.default` | max_pool3d_with_indices | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2195 | `aten.max_pool3d_with_indices.out` | max_pool3d_with_indices | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2196 | `aten.max_unpool2d.default` | max_unpool2d | Pool | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2197 | `aten.max_unpool2d.out` | max_unpool2d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2198 | `aten.max_unpool3d.default` | max_unpool3d | Pool | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2199 | `aten.max_unpool3d.out` | max_unpool3d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2200 | `aten.mkldnn_adaptive_avg_pool2d.default` | mkldnn_adaptive_avg_pool2d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2201 | `aten.mkldnn_adaptive_avg_pool2d.out` | mkldnn_adaptive_avg_pool2d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2202 | `aten.mkldnn_max_pool2d.default` | mkldnn_max_pool2d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2203 | `aten.mkldnn_max_pool2d.out` | mkldnn_max_pool2d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2204 | `aten.mkldnn_max_pool3d.default` | mkldnn_max_pool3d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2205 | `aten.mkldnn_max_pool3d.out` | mkldnn_max_pool3d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2206 | `aten.quantized_max_pool1d.default` | quantized_max_pool1d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2207 | `aten.quantized_max_pool1d.out` | quantized_max_pool1d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2208 | `aten.quantized_max_pool2d.default` | quantized_max_pool2d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2209 | `aten.quantized_max_pool2d.out` | quantized_max_pool2d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2210 | `aten.quantized_max_pool3d.default` | quantized_max_pool3d | Pool | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2211 | `aten.quantized_max_pool3d.out` | quantized_max_pool3d | Pool | — | 未知（mutation/out） | — | — | — | — | 否 |

## Upsample

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 2212 | `aten.__upsample.default` | __upsample | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2213 | `aten.__upsample.size_list` | __upsample | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2214 | `aten.__upsample_bilinear.default` | __upsample_bilinear | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2215 | `aten.__upsample_bilinear.scale_list` | __upsample_bilinear | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2216 | `aten.__upsample_bilinear.size_list` | __upsample_bilinear | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2217 | `aten.__upsample_bilinear.size_list_scale_list` | __upsample_bilinear | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2218 | `aten.__upsample_nearest.default` | __upsample_nearest | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2219 | `aten.__upsample_nearest.size_list` | __upsample_nearest | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2220 | `aten._upsample_bicubic2d_aa.default` | _upsample_bicubic2d_aa | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2221 | `aten._upsample_bicubic2d_aa.out` | _upsample_bicubic2d_aa | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2222 | `aten._upsample_bicubic2d_aa.vec` | _upsample_bicubic2d_aa | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2223 | `aten._upsample_bilinear2d_aa.default` | _upsample_bilinear2d_aa | Upsample | — | 参考 T24（CPU/packet） | — | — | — | — | 否 |
| 2224 | `aten._upsample_bilinear2d_aa.out` | _upsample_bilinear2d_aa | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2225 | `aten._upsample_bilinear2d_aa.vec` | _upsample_bilinear2d_aa | Upsample | — | 参考 T24（CPU/packet） | — | — | — | — | 否 |
| 2226 | `aten._upsample_nearest_exact1d.default` | _upsample_nearest_exact1d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2227 | `aten._upsample_nearest_exact1d.out` | _upsample_nearest_exact1d | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2228 | `aten._upsample_nearest_exact1d.vec` | _upsample_nearest_exact1d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2229 | `aten._upsample_nearest_exact2d.default` | _upsample_nearest_exact2d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2230 | `aten._upsample_nearest_exact2d.out` | _upsample_nearest_exact2d | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2231 | `aten._upsample_nearest_exact2d.vec` | _upsample_nearest_exact2d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2232 | `aten._upsample_nearest_exact3d.default` | _upsample_nearest_exact3d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2233 | `aten._upsample_nearest_exact3d.out` | _upsample_nearest_exact3d | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2234 | `aten._upsample_nearest_exact3d.vec` | _upsample_nearest_exact3d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2235 | `aten.channel_shuffle.default` | channel_shuffle | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2236 | `aten.channel_shuffle.out` | channel_shuffle | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2237 | `aten.col2im.default` | col2im | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2238 | `aten.col2im.out` | col2im | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2239 | `aten.im2col.default` | im2col | Upsample | — | 参考 T01（CPU/packet） | — | — | — | — | 否 |
| 2240 | `aten.im2col.out` | im2col | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2241 | `aten.native_channel_shuffle.default` | native_channel_shuffle | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2242 | `aten.pixel_shuffle.default` | pixel_shuffle | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2243 | `aten.pixel_shuffle.out` | pixel_shuffle | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2244 | `aten.pixel_unshuffle.default` | pixel_unshuffle | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2245 | `aten.pixel_unshuffle.out` | pixel_unshuffle | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2246 | `aten.upsample_bicubic2d.default` | upsample_bicubic2d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2247 | `aten.upsample_bicubic2d.out` | upsample_bicubic2d | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2248 | `aten.upsample_bicubic2d.vec` | upsample_bicubic2d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2249 | `aten.upsample_bilinear2d.default` | upsample_bilinear2d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2250 | `aten.upsample_bilinear2d.out` | upsample_bilinear2d | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2251 | `aten.upsample_bilinear2d.vec` | upsample_bilinear2d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2252 | `aten.upsample_bilinear2d.vec_out` | upsample_bilinear2d | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2253 | `aten.upsample_linear1d.default` | upsample_linear1d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2254 | `aten.upsample_linear1d.out` | upsample_linear1d | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2255 | `aten.upsample_linear1d.vec` | upsample_linear1d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2256 | `aten.upsample_nearest1d.default` | upsample_nearest1d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2257 | `aten.upsample_nearest1d.out` | upsample_nearest1d | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2258 | `aten.upsample_nearest1d.vec` | upsample_nearest1d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2259 | `aten.upsample_nearest2d.default` | upsample_nearest2d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2260 | `aten.upsample_nearest2d.out` | upsample_nearest2d | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2261 | `aten.upsample_nearest2d.vec` | upsample_nearest2d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2262 | `aten.upsample_nearest2d.vec_out` | upsample_nearest2d | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2263 | `aten.upsample_nearest3d.default` | upsample_nearest3d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2264 | `aten.upsample_nearest3d.out` | upsample_nearest3d | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2265 | `aten.upsample_nearest3d.vec` | upsample_nearest3d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2266 | `aten.upsample_trilinear3d.default` | upsample_trilinear3d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2267 | `aten.upsample_trilinear3d.out` | upsample_trilinear3d | Upsample | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2268 | `aten.upsample_trilinear3d.vec` | upsample_trilinear3d | Upsample | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |

## Pad

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 2269 | `aten._jagged_to_padded_dense_forward.default` | _jagged_to_padded_dense_forward | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2270 | `aten._nested_from_padded.default` | _nested_from_padded | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2271 | `aten._nested_from_padded.out` | _nested_from_padded | Pad | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2272 | `aten._nested_from_padded_and_nested_example.default` | _nested_from_padded_and_nested_example | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2273 | `aten._nested_from_padded_and_nested_example.out` | _nested_from_padded_and_nested_example | Pad | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2274 | `aten._nested_from_padded_tensor.default` | _nested_from_padded_tensor | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2275 | `aten._pack_padded_sequence.default` | _pack_padded_sequence | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2276 | `aten._pack_padded_sequence.out` | _pack_padded_sequence | Pad | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2277 | `aten._pad_circular.default` | _pad_circular | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2278 | `aten._pad_enum.default` | _pad_enum | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2279 | `aten._pad_packed_sequence.default` | _pad_packed_sequence | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2280 | `aten._padded_dense_to_jagged_forward.default` | _padded_dense_to_jagged_forward | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2281 | `aten.constant_pad_nd.default` | constant_pad_nd | Pad | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 2282 | `aten.constant_pad_nd.out` | constant_pad_nd | Pad | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2283 | `aten.nested_to_padded_tensor.default` | nested_to_padded_tensor | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2284 | `aten.pad.default` | pad | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2285 | `aten.pad_sequence.default` | pad_sequence | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2286 | `aten.reflection_pad1d.default` | reflection_pad1d | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2287 | `aten.reflection_pad1d.out` | reflection_pad1d | Pad | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2288 | `aten.reflection_pad2d.default` | reflection_pad2d | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2289 | `aten.reflection_pad2d.out` | reflection_pad2d | Pad | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2290 | `aten.reflection_pad3d.default` | reflection_pad3d | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2291 | `aten.reflection_pad3d.out` | reflection_pad3d | Pad | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2292 | `aten.replication_pad1d.default` | replication_pad1d | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2293 | `aten.replication_pad1d.out` | replication_pad1d | Pad | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2294 | `aten.replication_pad2d.default` | replication_pad2d | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2295 | `aten.replication_pad2d.out` | replication_pad2d | Pad | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2296 | `aten.replication_pad3d.default` | replication_pad3d | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2297 | `aten.replication_pad3d.out` | replication_pad3d | Pad | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2298 | `aten.sspaddmm.default` | sspaddmm | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2299 | `aten.sspaddmm.out` | sspaddmm | Pad | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2300 | `aten.to_padded_tensor.default` | to_padded_tensor | Pad | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2301 | `aten.to_padded_tensor.out` | to_padded_tensor | Pad | — | 未知（mutation/out） | — | — | — | — | 否 |

## Attention

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 2302 | `aten._cudnn_attention_forward.default` | _cudnn_attention_forward | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2303 | `aten._efficient_attention_forward.default` | _efficient_attention_forward | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2304 | `aten._flash_attention_forward.default` | _flash_attention_forward | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2305 | `aten._grid_sampler_2d_cpu_fallback.default` | _grid_sampler_2d_cpu_fallback | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2306 | `aten._grid_sampler_2d_cpu_fallback.out` | _grid_sampler_2d_cpu_fallback | Attention | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2307 | `aten._native_multi_head_attention.default` | _native_multi_head_attention | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2308 | `aten._native_multi_head_attention.out` | _native_multi_head_attention | Attention | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2309 | `aten._scaled_dot_product_attention_math.default` | _scaled_dot_product_attention_math | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2310 | `aten._scaled_dot_product_attention_math_for_mps.default` | _scaled_dot_product_attention_math_for_mps | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2311 | `aten._scaled_dot_product_cudnn_attention.default` | _scaled_dot_product_cudnn_attention | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2312 | `aten._scaled_dot_product_efficient_attention.default` | _scaled_dot_product_efficient_attention | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2313 | `aten._scaled_dot_product_flash_attention.default` | _scaled_dot_product_flash_attention | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2314 | `aten._scaled_dot_product_flash_attention_for_cpu.default` | _scaled_dot_product_flash_attention_for_cpu | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2315 | `aten._scaled_dot_product_fused_attention_overrideable.default` | _scaled_dot_product_fused_attention_overrideable | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2316 | `aten._triton_multi_head_attention.default` | _triton_multi_head_attention | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2317 | `aten._triton_multi_head_attention.out` | _triton_multi_head_attention | Attention | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2318 | `aten._triton_scaled_dot_attention.default` | _triton_scaled_dot_attention | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2319 | `aten._triton_scaled_dot_attention.out` | _triton_scaled_dot_attention | Attention | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2320 | `aten.affine_grid_generator.default` | affine_grid_generator | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2321 | `aten.affine_grid_generator.out` | affine_grid_generator | Attention | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2322 | `aten.cudnn_affine_grid_generator.default` | cudnn_affine_grid_generator | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2323 | `aten.cudnn_affine_grid_generator.out` | cudnn_affine_grid_generator | Attention | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2324 | `aten.cudnn_grid_sampler.default` | cudnn_grid_sampler | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2325 | `aten.cudnn_grid_sampler.out` | cudnn_grid_sampler | Attention | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2326 | `aten.grid_sampler.default` | grid_sampler | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2327 | `aten.grid_sampler_2d.default` | grid_sampler_2d | Attention | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2328 | `aten.grid_sampler_2d.out` | grid_sampler_2d | Attention | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2329 | `aten.grid_sampler_3d.default` | grid_sampler_3d | Attention | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2330 | `aten.grid_sampler_3d.out` | grid_sampler_3d | Attention | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2331 | `aten.scaled_dot_product_attention.default` | scaled_dot_product_attention | Attention | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |

## FFT

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 2332 | `aten._cufft_clear_plan_cache.default` | _cufft_clear_plan_cache | FFT | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 2333 | `aten._cufft_get_plan_cache_max_size.default` | _cufft_get_plan_cache_max_size | FFT | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 2334 | `aten._cufft_get_plan_cache_size.default` | _cufft_get_plan_cache_size | FFT | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 2335 | `aten._cufft_set_plan_cache_max_size.default` | _cufft_set_plan_cache_max_size | FFT | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 2336 | `aten._fft_c2c.default` | _fft_c2c | FFT | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2337 | `aten._fft_c2c.out` | _fft_c2c | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2338 | `aten._fft_c2r.default` | _fft_c2r | FFT | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2339 | `aten._fft_c2r.out` | _fft_c2r | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2340 | `aten._fft_r2c.default` | _fft_r2c | FFT | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2341 | `aten._fft_r2c.out` | _fft_r2c | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2342 | `aten.fft_fft.default` | fft_fft | FFT | — | 参考 T08（CPU/packet） | — | — | — | — | 否 |
| 2343 | `aten.fft_fft.out` | fft_fft | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2344 | `aten.fft_fft2.default` | fft_fft2 | FFT | — | 参考 T08（CPU/packet） | — | — | — | — | 否 |
| 2345 | `aten.fft_fft2.out` | fft_fft2 | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2346 | `aten.fft_fftfreq.default` | fft_fftfreq | FFT | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2347 | `aten.fft_fftfreq.out` | fft_fftfreq | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2348 | `aten.fft_fftn.default` | fft_fftn | FFT | — | 参考 T08（CPU/packet） | — | — | — | — | 否 |
| 2349 | `aten.fft_fftn.out` | fft_fftn | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2350 | `aten.fft_fftshift.default` | fft_fftshift | FFT | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2351 | `aten.fft_hfft.default` | fft_hfft | FFT | — | 参考 T08（CPU/packet） | — | — | — | — | 否 |
| 2352 | `aten.fft_hfft.out` | fft_hfft | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2353 | `aten.fft_hfft2.default` | fft_hfft2 | FFT | — | 参考 T08（CPU/packet） | — | — | — | — | 否 |
| 2354 | `aten.fft_hfft2.out` | fft_hfft2 | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2355 | `aten.fft_hfftn.default` | fft_hfftn | FFT | — | 参考 T08（CPU/packet） | — | — | — | — | 否 |
| 2356 | `aten.fft_hfftn.out` | fft_hfftn | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2357 | `aten.fft_ifft.default` | fft_ifft | FFT | — | 参考 T08（CPU/packet） | — | — | — | — | 否 |
| 2358 | `aten.fft_ifft.out` | fft_ifft | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2359 | `aten.fft_ifft2.default` | fft_ifft2 | FFT | — | 参考 T08（CPU/packet） | — | — | — | — | 否 |
| 2360 | `aten.fft_ifft2.out` | fft_ifft2 | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2361 | `aten.fft_ifftn.default` | fft_ifftn | FFT | — | 参考 T08（CPU/packet） | — | — | — | — | 否 |
| 2362 | `aten.fft_ifftn.out` | fft_ifftn | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2363 | `aten.fft_ifftshift.default` | fft_ifftshift | FFT | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2364 | `aten.fft_ihfft.default` | fft_ihfft | FFT | — | 参考 T07（CPU/packet） | — | — | — | — | 否 |
| 2365 | `aten.fft_ihfft.out` | fft_ihfft | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2366 | `aten.fft_ihfft2.default` | fft_ihfft2 | FFT | — | 参考 T07（CPU/packet） | — | — | — | — | 否 |
| 2367 | `aten.fft_ihfft2.out` | fft_ihfft2 | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2368 | `aten.fft_ihfftn.default` | fft_ihfftn | FFT | — | 参考 T07（CPU/packet） | — | — | — | — | 否 |
| 2369 | `aten.fft_ihfftn.out` | fft_ihfftn | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2370 | `aten.fft_irfft.default` | fft_irfft | FFT | — | 参考 T08（CPU/packet） | — | — | — | — | 否 |
| 2371 | `aten.fft_irfft.out` | fft_irfft | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2372 | `aten.fft_irfft2.default` | fft_irfft2 | FFT | — | 参考 T08（CPU/packet） | — | — | — | — | 否 |
| 2373 | `aten.fft_irfft2.out` | fft_irfft2 | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2374 | `aten.fft_irfftn.default` | fft_irfftn | FFT | — | 参考 T08（CPU/packet） | — | — | — | — | 否 |
| 2375 | `aten.fft_irfftn.out` | fft_irfftn | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2376 | `aten.fft_rfft.default` | fft_rfft | FFT | — | 参考 T07（CPU/packet） | — | — | — | — | 否 |
| 2377 | `aten.fft_rfft.out` | fft_rfft | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2378 | `aten.fft_rfft2.default` | fft_rfft2 | FFT | — | 参考 T07（CPU/packet） | — | — | — | — | 否 |
| 2379 | `aten.fft_rfft2.out` | fft_rfft2 | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2380 | `aten.fft_rfftfreq.default` | fft_rfftfreq | FFT | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2381 | `aten.fft_rfftfreq.out` | fft_rfftfreq | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2382 | `aten.fft_rfftn.default` | fft_rfftn | FFT | — | 参考 T07（CPU/packet） | — | — | — | — | 否 |
| 2383 | `aten.fft_rfftn.out` | fft_rfftn | FFT | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2384 | `aten.istft.default` | istft | FFT | — | 参考 T11（CPU/packet） | — | — | — | — | 否 |
| 2385 | `aten.stft.center` | stft | FFT | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2386 | `aten.stft.default` | stft | FFT | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |

## Loss

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 2387 | `aten._ctc_loss.Tensor` | _ctc_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2388 | `aten._ctc_loss.Tensor_out` | _ctc_loss | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2389 | `aten._ctc_loss.default` | _ctc_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2390 | `aten._ctc_loss.out` | _ctc_loss | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2391 | `aten._cudnn_ctc_loss.Tensor` | _cudnn_ctc_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2392 | `aten._cudnn_ctc_loss.default` | _cudnn_ctc_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2393 | `aten._cudnn_ctc_loss.out` | _cudnn_ctc_loss | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2394 | `aten._use_cudnn_ctc_loss.Tensor` | _use_cudnn_ctc_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2395 | `aten._use_cudnn_ctc_loss.default` | _use_cudnn_ctc_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2396 | `aten.binary_cross_entropy.default` | binary_cross_entropy | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2397 | `aten.binary_cross_entropy.out` | binary_cross_entropy | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2398 | `aten.binary_cross_entropy_with_logits.default` | binary_cross_entropy_with_logits | Loss | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2399 | `aten.binary_cross_entropy_with_logits.out` | binary_cross_entropy_with_logits | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2400 | `aten.cosine_embedding_loss.default` | cosine_embedding_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2401 | `aten.cross_entropy_loss.default` | cross_entropy_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2402 | `aten.ctc_loss.IntList` | ctc_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2403 | `aten.ctc_loss.Tensor` | ctc_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2404 | `aten.hinge_embedding_loss.default` | hinge_embedding_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2405 | `aten.huber_loss.default` | huber_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2406 | `aten.huber_loss.out` | huber_loss | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2407 | `aten.kl_div.default` | kl_div | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2408 | `aten.l1_loss.default` | l1_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2409 | `aten.margin_ranking_loss.default` | margin_ranking_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2410 | `aten.mse_loss.default` | mse_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2411 | `aten.mse_loss.out` | mse_loss | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2412 | `aten.multi_margin_loss.default` | multi_margin_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2413 | `aten.multi_margin_loss.out` | multi_margin_loss | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2414 | `aten.multilabel_margin_loss.default` | multilabel_margin_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2415 | `aten.multilabel_margin_loss.out` | multilabel_margin_loss | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2416 | `aten.multilabel_margin_loss_forward.default` | multilabel_margin_loss_forward | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2417 | `aten.multilabel_margin_loss_forward.output` | multilabel_margin_loss_forward | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2418 | `aten.nll_loss.default` | nll_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2419 | `aten.nll_loss.out` | nll_loss | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2420 | `aten.nll_loss2d.default` | nll_loss2d | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2421 | `aten.nll_loss2d.out` | nll_loss2d | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2422 | `aten.nll_loss2d_forward.default` | nll_loss2d_forward | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2423 | `aten.nll_loss2d_forward.output` | nll_loss2d_forward | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2424 | `aten.nll_loss_forward.default` | nll_loss_forward | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2425 | `aten.nll_loss_forward.output` | nll_loss_forward | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2426 | `aten.nll_loss_nd.default` | nll_loss_nd | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2427 | `aten.poisson_nll_loss.default` | poisson_nll_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2428 | `aten.smooth_l1_loss.default` | smooth_l1_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2429 | `aten.smooth_l1_loss.out` | smooth_l1_loss | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2430 | `aten.soft_margin_loss.default` | soft_margin_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2431 | `aten.soft_margin_loss.out` | soft_margin_loss | Loss | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2432 | `aten.triplet_margin_loss.default` | triplet_margin_loss | Loss | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |

## RNN

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 2433 | `aten._cudnn_rnn.default` | _cudnn_rnn | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2434 | `aten._cudnn_rnn.out` | _cudnn_rnn | RNN | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2435 | `aten._cudnn_rnn_flatten_weight.default` | _cudnn_rnn_flatten_weight | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2436 | `aten._cudnn_rnn_flatten_weight.out` | _cudnn_rnn_flatten_weight | RNN | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2437 | `aten._lstm_mps.default` | _lstm_mps | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2438 | `aten._lstm_mps.out` | _lstm_mps | RNN | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2439 | `aten._thnn_fused_gru_cell.default` | _thnn_fused_gru_cell | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2440 | `aten._thnn_fused_gru_cell.out` | _thnn_fused_gru_cell | RNN | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2441 | `aten._thnn_fused_lstm_cell.default` | _thnn_fused_lstm_cell | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2442 | `aten._thnn_fused_lstm_cell.out` | _thnn_fused_lstm_cell | RNN | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2443 | `aten._use_cudnn_rnn_flatten_weight.default` | _use_cudnn_rnn_flatten_weight | RNN | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 2444 | `aten.gru.data` | gru | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2445 | `aten.gru.input` | gru | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2446 | `aten.gru_cell.default` | gru_cell | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2447 | `aten.lstm.data` | lstm | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2448 | `aten.lstm.input` | lstm | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2449 | `aten.lstm_cell.default` | lstm_cell | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2450 | `aten.miopen_rnn.default` | miopen_rnn | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2451 | `aten.miopen_rnn.out` | miopen_rnn | RNN | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2452 | `aten.mkldnn_rnn_layer.default` | mkldnn_rnn_layer | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2453 | `aten.mkldnn_rnn_layer.out` | mkldnn_rnn_layer | RNN | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2454 | `aten.quantized_gru.data` | quantized_gru | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2455 | `aten.quantized_gru.data_legacy` | quantized_gru | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2456 | `aten.quantized_gru.input` | quantized_gru | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2457 | `aten.quantized_gru.input_legacy` | quantized_gru | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2458 | `aten.quantized_gru_cell.default` | quantized_gru_cell | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2459 | `aten.quantized_lstm.data` | quantized_lstm | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2460 | `aten.quantized_lstm.data_legacy` | quantized_lstm | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2461 | `aten.quantized_lstm.input` | quantized_lstm | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2462 | `aten.quantized_lstm.input_legacy` | quantized_lstm | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2463 | `aten.quantized_lstm_cell.default` | quantized_lstm_cell | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2464 | `aten.quantized_rnn_relu_cell.default` | quantized_rnn_relu_cell | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2465 | `aten.quantized_rnn_tanh_cell.default` | quantized_rnn_tanh_cell | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2466 | `aten.rnn_relu.data` | rnn_relu | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2467 | `aten.rnn_relu.input` | rnn_relu | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2468 | `aten.rnn_relu_cell.default` | rnn_relu_cell | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2469 | `aten.rnn_tanh.data` | rnn_tanh | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2470 | `aten.rnn_tanh.input` | rnn_tanh | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2471 | `aten.rnn_tanh_cell.default` | rnn_tanh_cell | RNN | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |

## Random

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 2472 | `aten.alpha_dropout.default` | alpha_dropout | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2473 | `aten.alpha_dropout_.default` | alpha_dropout_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2474 | `aten.bernoulli.Tensor` | bernoulli | Random | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2475 | `aten.bernoulli.Tensor_out` | bernoulli | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2476 | `aten.bernoulli.default` | bernoulli | Random | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2477 | `aten.bernoulli.float_out` | bernoulli | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2478 | `aten.bernoulli.out` | bernoulli | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2479 | `aten.bernoulli.p` | bernoulli | Random | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2480 | `aten.bernoulli_.Tensor` | bernoulli_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2481 | `aten.bernoulli_.float` | bernoulli_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2482 | `aten.binomial.default` | binomial | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2483 | `aten.binomial.out` | binomial | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2484 | `aten.cauchy.default` | cauchy | Random | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2485 | `aten.cauchy.out` | cauchy | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2486 | `aten.cauchy_.default` | cauchy_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2487 | `aten.dropout.default` | dropout | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2488 | `aten.dropout_.default` | dropout_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2489 | `aten.exponential.default` | exponential | Random | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2490 | `aten.exponential.out` | exponential | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2491 | `aten.exponential_.default` | exponential_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2492 | `aten.feature_alpha_dropout.default` | feature_alpha_dropout | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2493 | `aten.feature_alpha_dropout_.default` | feature_alpha_dropout_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2494 | `aten.feature_dropout.default` | feature_dropout | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2495 | `aten.feature_dropout_.default` | feature_dropout_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2496 | `aten.geometric.default` | geometric | Random | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 2497 | `aten.geometric.out` | geometric | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2498 | `aten.geometric_.default` | geometric_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2499 | `aten.log_normal.default` | log_normal | Random | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2500 | `aten.log_normal.out` | log_normal | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2501 | `aten.log_normal_.default` | log_normal_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2502 | `aten.multinomial.default` | multinomial | Random | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2503 | `aten.multinomial.out` | multinomial | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2504 | `aten.native_dropout.default` | native_dropout | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2505 | `aten.native_dropout.out` | native_dropout | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2506 | `aten.normal.Tensor_Tensor` | normal | Random | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 2507 | `aten.normal.Tensor_Tensor_out` | normal | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2508 | `aten.normal.Tensor_float` | normal | Random | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 2509 | `aten.normal.Tensor_float_out` | normal | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2510 | `aten.normal.float_Tensor` | normal | Random | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 2511 | `aten.normal.float_Tensor_out` | normal | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2512 | `aten.normal.float_float` | normal | Random | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 2513 | `aten.normal.float_float_out` | normal | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2514 | `aten.normal.out` | normal | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2515 | `aten.normal_.default` | normal_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2516 | `aten.normal_functional.default` | normal_functional | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2517 | `aten.poisson.default` | poisson | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2518 | `aten.poisson.out` | poisson | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2519 | `aten.rand.default` | rand | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2520 | `aten.rand.generator` | rand | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2521 | `aten.rand.generator_out` | rand | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2522 | `aten.rand.generator_with_names` | rand | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2523 | `aten.rand.generator_with_names_out` | rand | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2524 | `aten.rand.names` | rand | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2525 | `aten.rand.names_out` | rand | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2526 | `aten.rand.out` | rand | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2527 | `aten.rand_like.default` | rand_like | Random | — | 参考 T13（CPU/packet） | — | — | — | — | 否 |
| 2528 | `aten.rand_like.out` | rand_like | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2529 | `aten.randint.default` | randint | Random | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 2530 | `aten.randint.generator` | randint | Random | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 2531 | `aten.randint.generator_out` | randint | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2532 | `aten.randint.low` | randint | Random | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 2533 | `aten.randint.low_generator` | randint | Random | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 2534 | `aten.randint.low_generator_out` | randint | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2535 | `aten.randint.low_out` | randint | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2536 | `aten.randint.out` | randint | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2537 | `aten.randint_like.Tensor` | randint_like | Random | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 2538 | `aten.randint_like.Tensor_out` | randint_like | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2539 | `aten.randint_like.default` | randint_like | Random | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 2540 | `aten.randint_like.low_dtype` | randint_like | Random | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 2541 | `aten.randint_like.low_dtype_out` | randint_like | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2542 | `aten.randint_like.out` | randint_like | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2543 | `aten.randn.default` | randn | Random | — | 参考 T13（CPU/packet） | — | — | — | — | 否 |
| 2544 | `aten.randn.generator` | randn | Random | — | 参考 T13（CPU/packet） | — | — | — | — | 否 |
| 2545 | `aten.randn.generator_out` | randn | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2546 | `aten.randn.generator_with_names` | randn | Random | — | 参考 T13（CPU/packet） | — | — | — | — | 否 |
| 2547 | `aten.randn.generator_with_names_out` | randn | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2548 | `aten.randn.names` | randn | Random | — | 参考 T13（CPU/packet） | — | — | — | — | 否 |
| 2549 | `aten.randn.names_out` | randn | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2550 | `aten.randn.out` | randn | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2551 | `aten.randn_like.default` | randn_like | Random | — | 参考 T13（CPU/packet） | — | — | — | — | 否 |
| 2552 | `aten.randn_like.out` | randn_like | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2553 | `aten.random.default` | random | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2554 | `aten.random.from` | random | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2555 | `aten.random.from_out` | random | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2556 | `aten.random.out` | random | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2557 | `aten.random.to` | random | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2558 | `aten.random.to_out` | random | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2559 | `aten.random_.default` | random_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2560 | `aten.random_.from` | random_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2561 | `aten.random_.to` | random_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2562 | `aten.randperm.default` | randperm | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2563 | `aten.randperm.generator` | randperm | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2564 | `aten.randperm.generator_out` | randperm | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2565 | `aten.randperm.out` | randperm | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2566 | `aten.rrelu_with_noise.default` | rrelu_with_noise | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2567 | `aten.rrelu_with_noise.out` | rrelu_with_noise | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2568 | `aten.rrelu_with_noise_.default` | rrelu_with_noise_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2569 | `aten.rrelu_with_noise_functional.default` | rrelu_with_noise_functional | Random | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2570 | `aten.uniform.default` | uniform | Random | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 2571 | `aten.uniform.out` | uniform | Random | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2572 | `aten.uniform_.default` | uniform_ | Random | — | 未知（mutation/out） | — | — | — | — | 否 |

## Factory

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 2573 | `aten.arange.default` | arange | Factory | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 2574 | `aten.arange.out` | arange | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2575 | `aten.arange.start` | arange | Factory | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 2576 | `aten.arange.start_out` | arange | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2577 | `aten.arange.start_step` | arange | Factory | — | 参考 T26（CPU/packet） | — | — | — | — | 否 |
| 2578 | `aten.as_tensor.bool` | as_tensor | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2579 | `aten.as_tensor.complex` | as_tensor | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2580 | `aten.as_tensor.default` | as_tensor | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2581 | `aten.as_tensor.float` | as_tensor | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2582 | `aten.as_tensor.int` | as_tensor | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2583 | `aten.as_tensor.list` | as_tensor | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2584 | `aten.empty.memory_format` | empty | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2585 | `aten.empty.names` | empty | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2586 | `aten.empty.names_out` | empty | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2587 | `aten.empty.out` | empty | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2588 | `aten.empty_like.default` | empty_like | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2589 | `aten.empty_like.out` | empty_like | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2590 | `aten.empty_strided.default` | empty_strided | Factory | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 2591 | `aten.empty_strided.out` | empty_strided | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2592 | `aten.eye.default` | eye | Factory | — | 参考 T06（CPU/packet） | — | — | — | — | 否 |
| 2593 | `aten.eye.m` | eye | Factory | — | 参考 T06（CPU/packet） | — | — | — | — | 否 |
| 2594 | `aten.eye.m_out` | eye | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2595 | `aten.eye.out` | eye | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2596 | `aten.from_file.default` | from_file | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2597 | `aten.from_file.out` | from_file | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2598 | `aten.full.default` | full | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2599 | `aten.full.names` | full | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2600 | `aten.full.names_out` | full | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2601 | `aten.full.out` | full | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2602 | `aten.full_like.default` | full_like | Factory | — | 参考 T09（CPU/packet） | — | — | — | — | 否 |
| 2603 | `aten.full_like.out` | full_like | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2604 | `aten.linspace.Scalar_Tensor` | linspace | Factory | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 2605 | `aten.linspace.Scalar_Tensor_out` | linspace | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2606 | `aten.linspace.Tensor_Scalar` | linspace | Factory | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 2607 | `aten.linspace.Tensor_Scalar_out` | linspace | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2608 | `aten.linspace.Tensor_Tensor` | linspace | Factory | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 2609 | `aten.linspace.Tensor_Tensor_out` | linspace | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2610 | `aten.linspace.default` | linspace | Factory | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 2611 | `aten.linspace.out` | linspace | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2612 | `aten.logspace.Scalar_Tensor` | logspace | Factory | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 2613 | `aten.logspace.Scalar_Tensor_out` | logspace | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2614 | `aten.logspace.Tensor_Scalar` | logspace | Factory | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 2615 | `aten.logspace.Tensor_Scalar_out` | logspace | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2616 | `aten.logspace.Tensor_Tensor` | logspace | Factory | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 2617 | `aten.logspace.Tensor_Tensor_out` | logspace | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2618 | `aten.logspace.default` | logspace | Factory | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 2619 | `aten.logspace.out` | logspace | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2620 | `aten.new_empty.default` | new_empty | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2621 | `aten.new_empty.out` | new_empty | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2622 | `aten.new_empty_strided.default` | new_empty_strided | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2623 | `aten.new_empty_strided.out` | new_empty_strided | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2624 | `aten.new_full.default` | new_full | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2625 | `aten.new_full.out` | new_full | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2626 | `aten.new_ones.default` | new_ones | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2627 | `aten.new_ones.out` | new_ones | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2628 | `aten.new_zeros.default` | new_zeros | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2629 | `aten.new_zeros.out` | new_zeros | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2630 | `aten.ones.default` | ones | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2631 | `aten.ones.names` | ones | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2632 | `aten.ones.names_out` | ones | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2633 | `aten.ones.out` | ones | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2634 | `aten.ones_like.default` | ones_like | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2635 | `aten.ones_like.out` | ones_like | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2636 | `aten.range.default` | range | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2637 | `aten.range.out` | range | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2638 | `aten.range.out_` | range | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2639 | `aten.range.step` | range | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2640 | `aten.scalar_tensor.default` | scalar_tensor | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2641 | `aten.scalar_tensor.out` | scalar_tensor | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2642 | `aten.tensor.bool` | tensor | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2643 | `aten.tensor.complex` | tensor | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2644 | `aten.tensor.default` | tensor | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2645 | `aten.tensor.float` | tensor | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2646 | `aten.tensor.int` | tensor | Factory | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2647 | `aten.zeros.default` | zeros | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2648 | `aten.zeros.names` | zeros | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2649 | `aten.zeros.names_out` | zeros | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2650 | `aten.zeros.out` | zeros | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2651 | `aten.zeros_like.default` | zeros_like | Factory | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 2652 | `aten.zeros_like.out` | zeros_like | Factory | — | 未知（mutation/out） | — | — | — | — | 否 |

## Quantized

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 2653 | `aten._dyn_quant_matmul_4bit.default` | _dyn_quant_matmul_4bit | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2654 | `aten._dyn_quant_pack_4bit_weight.default` | _dyn_quant_pack_4bit_weight | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2655 | `aten._empty_affine_quantized.default` | _empty_affine_quantized | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2656 | `aten._empty_affine_quantized.out` | _empty_affine_quantized | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2657 | `aten._empty_per_channel_affine_quantized.default` | _empty_per_channel_affine_quantized | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2658 | `aten._empty_per_channel_affine_quantized.out` | _empty_per_channel_affine_quantized | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2659 | `aten._fake_quantize_learnable_per_channel_affine.default` | _fake_quantize_learnable_per_channel_affine | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2660 | `aten._fake_quantize_learnable_per_channel_affine.out` | _fake_quantize_learnable_per_channel_affine | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2661 | `aten._fake_quantize_learnable_per_tensor_affine.default` | _fake_quantize_learnable_per_tensor_affine | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2662 | `aten._fake_quantize_learnable_per_tensor_affine.out` | _fake_quantize_learnable_per_tensor_affine | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2663 | `aten._fake_quantize_per_tensor_affine_cachemask_tensor_qparams.default` | _fake_quantize_per_tensor_affine_cachemask_tensor_qparams | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2664 | `aten._fake_quantize_per_tensor_affine_cachemask_tensor_qparams.out` | _fake_quantize_per_tensor_affine_cachemask_tensor_qparams | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2665 | `aten._make_per_channel_quantized_tensor.default` | _make_per_channel_quantized_tensor | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2666 | `aten._make_per_channel_quantized_tensor.out` | _make_per_channel_quantized_tensor | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2667 | `aten._make_per_tensor_quantized_tensor.default` | _make_per_tensor_quantized_tensor | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2668 | `aten._make_per_tensor_quantized_tensor.out` | _make_per_tensor_quantized_tensor | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2669 | `aten._wrapped_quantized_linear_prepacked.default` | _wrapped_quantized_linear_prepacked | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2670 | `aten.choose_qparams_optimized.default` | choose_qparams_optimized | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2671 | `aten.dequantize.any` | dequantize | Quantized | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 2672 | `aten.dequantize.list` | dequantize | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2673 | `aten.dequantize.self` | dequantize | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2674 | `aten.dequantize.self_out` | dequantize | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2675 | `aten.dequantize.tensor` | dequantize | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2676 | `aten.dequantize.tensors` | dequantize | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2677 | `aten.dequantize.tensors_out` | dequantize | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2678 | `aten.empty_quantized.default` | empty_quantized | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2679 | `aten.empty_quantized.out` | empty_quantized | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2680 | `aten.fake_quantize_per_channel_affine.default` | fake_quantize_per_channel_affine | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2681 | `aten.fake_quantize_per_channel_affine_cachemask.default` | fake_quantize_per_channel_affine_cachemask | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2682 | `aten.fake_quantize_per_channel_affine_cachemask.out` | fake_quantize_per_channel_affine_cachemask | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2683 | `aten.fake_quantize_per_tensor_affine.default` | fake_quantize_per_tensor_affine | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2684 | `aten.fake_quantize_per_tensor_affine.tensor_qparams` | fake_quantize_per_tensor_affine | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2685 | `aten.fake_quantize_per_tensor_affine_cachemask.default` | fake_quantize_per_tensor_affine_cachemask | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2686 | `aten.fake_quantize_per_tensor_affine_cachemask.out` | fake_quantize_per_tensor_affine_cachemask | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2687 | `aten.fbgemm_linear_fp16_weight.default` | fbgemm_linear_fp16_weight | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2688 | `aten.fbgemm_linear_fp16_weight.out` | fbgemm_linear_fp16_weight | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2689 | `aten.fbgemm_linear_fp16_weight_fp32_activation.default` | fbgemm_linear_fp16_weight_fp32_activation | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2690 | `aten.fbgemm_linear_fp16_weight_fp32_activation.out` | fbgemm_linear_fp16_weight_fp32_activation | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2691 | `aten.fbgemm_linear_int8_weight.default` | fbgemm_linear_int8_weight | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2692 | `aten.fbgemm_linear_int8_weight_fp32_activation.default` | fbgemm_linear_int8_weight_fp32_activation | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2693 | `aten.fbgemm_linear_quantize_weight.default` | fbgemm_linear_quantize_weight | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2694 | `aten.fbgemm_pack_gemm_matrix_fp16.default` | fbgemm_pack_gemm_matrix_fp16 | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2695 | `aten.fbgemm_pack_quantized_matrix.KN` | fbgemm_pack_quantized_matrix | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2696 | `aten.fbgemm_pack_quantized_matrix.default` | fbgemm_pack_quantized_matrix | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2697 | `aten.fused_moving_avg_obs_fake_quant.default` | fused_moving_avg_obs_fake_quant | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2698 | `aten.int_repr.default` | int_repr | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2699 | `aten.int_repr.out` | int_repr | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2700 | `aten.q_per_channel_axis.default` | q_per_channel_axis | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2701 | `aten.q_per_channel_scales.default` | q_per_channel_scales | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2702 | `aten.q_per_channel_scales.out` | q_per_channel_scales | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2703 | `aten.q_per_channel_zero_points.default` | q_per_channel_zero_points | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2704 | `aten.q_per_channel_zero_points.out` | q_per_channel_zero_points | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2705 | `aten.quantize_per_channel.default` | quantize_per_channel | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2706 | `aten.quantize_per_channel.out` | quantize_per_channel | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2707 | `aten.quantize_per_tensor.default` | quantize_per_tensor | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2708 | `aten.quantize_per_tensor.out` | quantize_per_tensor | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2709 | `aten.quantize_per_tensor.tensor_qparams` | quantize_per_tensor | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2710 | `aten.quantize_per_tensor.tensor_qparams_out` | quantize_per_tensor | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2711 | `aten.quantize_per_tensor.tensors` | quantize_per_tensor | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2712 | `aten.quantize_per_tensor.tensors_out` | quantize_per_tensor | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2713 | `aten.quantize_per_tensor_dynamic.default` | quantize_per_tensor_dynamic | Quantized | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2714 | `aten.quantize_per_tensor_dynamic.out` | quantize_per_tensor_dynamic | Quantized | — | 未知（mutation/out） | — | — | — | — | 否 |

## Sparse

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 2715 | `aten._cslt_sparse_mm.default` | _cslt_sparse_mm | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2716 | `aten._cslt_sparse_mm_search.default` | _cslt_sparse_mm_search | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2717 | `aten._sparse_addmm.default` | _sparse_addmm | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2718 | `aten._sparse_addmm.out` | _sparse_addmm | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2719 | `aten._sparse_broadcast_to.default` | _sparse_broadcast_to | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2720 | `aten._sparse_broadcast_to_copy.default` | _sparse_broadcast_to_copy | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2721 | `aten._sparse_broadcast_to_copy.out` | _sparse_broadcast_to_copy | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2722 | `aten._sparse_bsc_tensor_unsafe.default` | _sparse_bsc_tensor_unsafe | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2723 | `aten._sparse_bsr_tensor_unsafe.default` | _sparse_bsr_tensor_unsafe | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2724 | `aten._sparse_compressed_tensor_unsafe.default` | _sparse_compressed_tensor_unsafe | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2725 | `aten._sparse_compressed_tensor_with_dims.default` | _sparse_compressed_tensor_with_dims | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2726 | `aten._sparse_coo_tensor_unsafe.default` | _sparse_coo_tensor_unsafe | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2727 | `aten._sparse_coo_tensor_with_dims.default` | _sparse_coo_tensor_with_dims | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2728 | `aten._sparse_coo_tensor_with_dims.out` | _sparse_coo_tensor_with_dims | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2729 | `aten._sparse_coo_tensor_with_dims_and_tensors.default` | _sparse_coo_tensor_with_dims_and_tensors | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2730 | `aten._sparse_coo_tensor_with_dims_and_tensors.out` | _sparse_coo_tensor_with_dims_and_tensors | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2731 | `aten._sparse_csc_tensor_unsafe.default` | _sparse_csc_tensor_unsafe | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2732 | `aten._sparse_csr_prod.dim_dtype` | _sparse_csr_prod | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2733 | `aten._sparse_csr_prod.dim_dtype_out` | _sparse_csr_prod | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2734 | `aten._sparse_csr_sum.dim_dtype` | _sparse_csr_sum | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2735 | `aten._sparse_csr_sum.dim_dtype_out` | _sparse_csr_sum | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2736 | `aten._sparse_csr_tensor_unsafe.default` | _sparse_csr_tensor_unsafe | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2737 | `aten._sparse_log_softmax.Dimname` | _sparse_log_softmax | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2738 | `aten._sparse_log_softmax.default` | _sparse_log_softmax | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2739 | `aten._sparse_log_softmax.int` | _sparse_log_softmax | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2740 | `aten._sparse_log_softmax.out` | _sparse_log_softmax | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2741 | `aten._sparse_mask_projection.default` | _sparse_mask_projection | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2742 | `aten._sparse_mask_projection.out` | _sparse_mask_projection | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2743 | `aten._sparse_mm.default` | _sparse_mm | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2744 | `aten._sparse_mm.reduce` | _sparse_mm | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2745 | `aten._sparse_mm_reduce_impl.default` | _sparse_mm_reduce_impl | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2746 | `aten._sparse_semi_structured_addmm.default` | _sparse_semi_structured_addmm | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2747 | `aten._sparse_semi_structured_apply.default` | _sparse_semi_structured_apply | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2748 | `aten._sparse_semi_structured_apply_dense.default` | _sparse_semi_structured_apply_dense | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2749 | `aten._sparse_semi_structured_linear.default` | _sparse_semi_structured_linear | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2750 | `aten._sparse_semi_structured_mm.default` | _sparse_semi_structured_mm | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2751 | `aten._sparse_semi_structured_tile.default` | _sparse_semi_structured_tile | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2752 | `aten._sparse_softmax.Dimname` | _sparse_softmax | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2753 | `aten._sparse_softmax.default` | _sparse_softmax | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2754 | `aten._sparse_softmax.int` | _sparse_softmax | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2755 | `aten._sparse_softmax.out` | _sparse_softmax | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2756 | `aten._sparse_sparse_matmul.default` | _sparse_sparse_matmul | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2757 | `aten._sparse_sparse_matmul.out` | _sparse_sparse_matmul | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2758 | `aten._sparse_sum.default` | _sparse_sum | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2759 | `aten._sparse_sum.dim` | _sparse_sum | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2760 | `aten._sparse_sum.dim_dtype` | _sparse_sum | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2761 | `aten._sparse_sum.dim_out` | _sparse_sum | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2762 | `aten._sparse_sum.dtype` | _sparse_sum | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2763 | `aten._to_sparse.default` | _to_sparse | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2764 | `aten._to_sparse.out` | _to_sparse | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2765 | `aten._to_sparse.sparse_dim` | _to_sparse | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2766 | `aten._to_sparse.sparse_dim_out` | _to_sparse | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2767 | `aten._to_sparse_bsc.default` | _to_sparse_bsc | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2768 | `aten._to_sparse_bsc.out` | _to_sparse_bsc | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2769 | `aten._to_sparse_bsr.default` | _to_sparse_bsr | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2770 | `aten._to_sparse_bsr.out` | _to_sparse_bsr | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2771 | `aten._to_sparse_csc.default` | _to_sparse_csc | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2772 | `aten._to_sparse_csc.out` | _to_sparse_csc | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2773 | `aten._to_sparse_csr.default` | _to_sparse_csr | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2774 | `aten._to_sparse_csr.out` | _to_sparse_csr | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2775 | `aten._to_sparse_semi_structured.default` | _to_sparse_semi_structured | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2776 | `aten._validate_compressed_sparse_indices.default` | _validate_compressed_sparse_indices | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2777 | `aten._validate_sparse_bsc_tensor_args.default` | _validate_sparse_bsc_tensor_args | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2778 | `aten._validate_sparse_bsr_tensor_args.default` | _validate_sparse_bsr_tensor_args | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2779 | `aten._validate_sparse_compressed_tensor_args.default` | _validate_sparse_compressed_tensor_args | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2780 | `aten._validate_sparse_coo_tensor_args.default` | _validate_sparse_coo_tensor_args | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2781 | `aten._validate_sparse_csc_tensor_args.default` | _validate_sparse_csc_tensor_args | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2782 | `aten._validate_sparse_csr_tensor_args.default` | _validate_sparse_csr_tensor_args | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2783 | `aten.ccol_indices.default` | ccol_indices | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2784 | `aten.ccol_indices_copy.default` | ccol_indices_copy | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2785 | `aten.ccol_indices_copy.out` | ccol_indices_copy | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2786 | `aten.coalesce.default` | coalesce | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2787 | `aten.col_indices.default` | col_indices | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2788 | `aten.col_indices_copy.default` | col_indices_copy | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2789 | `aten.col_indices_copy.out` | col_indices_copy | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2790 | `aten.copy_sparse_to_sparse.default` | copy_sparse_to_sparse | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2791 | `aten.copy_sparse_to_sparse.out` | copy_sparse_to_sparse | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2792 | `aten.copy_sparse_to_sparse_.default` | copy_sparse_to_sparse_ | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2793 | `aten.crow_indices.default` | crow_indices | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2794 | `aten.crow_indices_copy.default` | crow_indices_copy | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2795 | `aten.crow_indices_copy.out` | crow_indices_copy | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2796 | `aten.hspmm.default` | hspmm | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2797 | `aten.hspmm.out` | hspmm | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2798 | `aten.indices.default` | indices | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2799 | `aten.indices_copy.default` | indices_copy | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2800 | `aten.indices_copy.out` | indices_copy | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2801 | `aten.resize_as_sparse.default` | resize_as_sparse | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2802 | `aten.resize_as_sparse.out` | resize_as_sparse | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2803 | `aten.resize_as_sparse_.default` | resize_as_sparse_ | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2804 | `aten.row_indices.default` | row_indices | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2805 | `aten.row_indices_copy.default` | row_indices_copy | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2806 | `aten.row_indices_copy.out` | row_indices_copy | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2807 | `aten.smm.default` | smm | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2808 | `aten.sparse_bsc_tensor.ccol_row_value` | sparse_bsc_tensor | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2809 | `aten.sparse_bsc_tensor.ccol_row_value_size` | sparse_bsc_tensor | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2810 | `aten.sparse_bsr_tensor.crow_col_value` | sparse_bsr_tensor | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2811 | `aten.sparse_bsr_tensor.crow_col_value_size` | sparse_bsr_tensor | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2812 | `aten.sparse_compressed_tensor.comp_plain_value` | sparse_compressed_tensor | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2813 | `aten.sparse_compressed_tensor.comp_plain_value_size` | sparse_compressed_tensor | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2814 | `aten.sparse_coo_tensor.indices` | sparse_coo_tensor | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2815 | `aten.sparse_coo_tensor.indices_size` | sparse_coo_tensor | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2816 | `aten.sparse_coo_tensor.size` | sparse_coo_tensor | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2817 | `aten.sparse_coo_tensor.size_out` | sparse_coo_tensor | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2818 | `aten.sparse_csc_tensor.ccol_row_value` | sparse_csc_tensor | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2819 | `aten.sparse_csc_tensor.ccol_row_value_size` | sparse_csc_tensor | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2820 | `aten.sparse_csr_tensor.crow_col_value` | sparse_csr_tensor | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2821 | `aten.sparse_csr_tensor.crow_col_value_size` | sparse_csr_tensor | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2822 | `aten.sparse_dim.default` | sparse_dim | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2823 | `aten.sparse_mask.default` | sparse_mask | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2824 | `aten.sparse_mask.out` | sparse_mask | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2825 | `aten.sparse_resize.default` | sparse_resize | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2826 | `aten.sparse_resize.out` | sparse_resize | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2827 | `aten.sparse_resize_.default` | sparse_resize_ | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2828 | `aten.sparse_resize_and_clear.default` | sparse_resize_and_clear | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2829 | `aten.sparse_resize_and_clear.out` | sparse_resize_and_clear | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2830 | `aten.sparse_resize_and_clear_.default` | sparse_resize_and_clear_ | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2831 | `aten.sparse_sampled_addmm.default` | sparse_sampled_addmm | Sparse | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 2832 | `aten.sparse_sampled_addmm.out` | sparse_sampled_addmm | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2833 | `aten.to_sparse.default` | to_sparse | Sparse | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 2834 | `aten.to_sparse.sparse_dim` | to_sparse | Sparse | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 2835 | `aten.to_sparse_bsc.default` | to_sparse_bsc | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2836 | `aten.to_sparse_bsr.default` | to_sparse_bsr | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2837 | `aten.to_sparse_csc.default` | to_sparse_csc | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2838 | `aten.to_sparse_csr.default` | to_sparse_csr | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2839 | `aten.values.Tensor` | values | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2840 | `aten.values.bool` | values | Sparse | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 2841 | `aten.values.complex` | values | Sparse | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 2842 | `aten.values.default` | values | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2843 | `aten.values.float` | values | Sparse | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 2844 | `aten.values.int` | values | Sparse | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 2845 | `aten.values.str` | values | Sparse | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 2846 | `aten.values_copy.default` | values_copy | Sparse | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2847 | `aten.values_copy.out` | values_copy | Sparse | — | 未知（mutation/out） | — | — | — | — | 否 |

## Backward

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 2848 | `aten._adaptive_avg_pool2d_backward.default` | _adaptive_avg_pool2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2849 | `aten._adaptive_avg_pool2d_backward.out` | _adaptive_avg_pool2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2850 | `aten._adaptive_avg_pool3d_backward.default` | _adaptive_avg_pool3d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2851 | `aten._adaptive_avg_pool3d_backward.out` | _adaptive_avg_pool3d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2852 | `aten._backward.default` | _backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2853 | `aten._batch_norm_impl_index_backward.default` | _batch_norm_impl_index_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2854 | `aten._cdist_backward.default` | _cdist_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2855 | `aten._cdist_backward.out` | _cdist_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2856 | `aten._convolution_double_backward.default` | _convolution_double_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2857 | `aten._ctc_loss_backward.Tensor` | _ctc_loss_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2858 | `aten._ctc_loss_backward.default` | _ctc_loss_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2859 | `aten._ctc_loss_backward.out` | _ctc_loss_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2860 | `aten._cudnn_attention_backward.default` | _cudnn_attention_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2861 | `aten._cudnn_rnn_backward.default` | _cudnn_rnn_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2862 | `aten._cudnn_rnn_backward.out` | _cudnn_rnn_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2863 | `aten._efficient_attention_backward.default` | _efficient_attention_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2864 | `aten._embedding_bag_backward.default` | _embedding_bag_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2865 | `aten._embedding_bag_dense_backward.default` | _embedding_bag_dense_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2866 | `aten._embedding_bag_dense_backward.out` | _embedding_bag_dense_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2867 | `aten._embedding_bag_per_sample_weights_backward.default` | _embedding_bag_per_sample_weights_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2868 | `aten._embedding_bag_per_sample_weights_backward.out` | _embedding_bag_per_sample_weights_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2869 | `aten._embedding_bag_sparse_backward.default` | _embedding_bag_sparse_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2870 | `aten._fake_quantize_learnable_per_channel_affine_backward.default` | _fake_quantize_learnable_per_channel_affine_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2871 | `aten._fake_quantize_learnable_per_tensor_affine_backward.default` | _fake_quantize_learnable_per_tensor_affine_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2872 | `aten._flash_attention_backward.default` | _flash_attention_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2873 | `aten._fused_rms_norm_backward.default` | _fused_rms_norm_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2874 | `aten._gather_sparse_backward.default` | _gather_sparse_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2875 | `aten._grid_sampler_2d_cpu_fallback_backward.default` | _grid_sampler_2d_cpu_fallback_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2876 | `aten._log_softmax_backward_data.default` | _log_softmax_backward_data | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2877 | `aten._log_softmax_backward_data.out` | _log_softmax_backward_data | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2878 | `aten._masked_softmax_backward.default` | _masked_softmax_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2879 | `aten._masked_softmax_backward.out` | _masked_softmax_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2880 | `aten._nested_select_backward.default` | _nested_select_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2881 | `aten._nested_sum_backward.default` | _nested_sum_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2882 | `aten._pack_padded_sequence_backward.default` | _pack_padded_sequence_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2883 | `aten._pdist_backward.default` | _pdist_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2884 | `aten._pdist_backward.out` | _pdist_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2885 | `aten._prelu_kernel_backward.default` | _prelu_kernel_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2886 | `aten._scaled_dot_product_cudnn_attention_backward.default` | _scaled_dot_product_cudnn_attention_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2887 | `aten._scaled_dot_product_efficient_attention_backward.default` | _scaled_dot_product_efficient_attention_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2888 | `aten._scaled_dot_product_flash_attention_backward.default` | _scaled_dot_product_flash_attention_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2889 | `aten._scaled_dot_product_flash_attention_for_cpu_backward.default` | _scaled_dot_product_flash_attention_for_cpu_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2890 | `aten._scaled_dot_product_fused_attention_overrideable_backward.default` | _scaled_dot_product_fused_attention_overrideable_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2891 | `aten._segment_reduce_backward.default` | _segment_reduce_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2892 | `aten._segment_reduce_backward.out` | _segment_reduce_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2893 | `aten._slow_conv2d_backward.grad_input` | _slow_conv2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2894 | `aten._slow_conv2d_backward.output_mask` | _slow_conv2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2895 | `aten._slow_conv2d_backward.output_mask_out` | _slow_conv2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2896 | `aten._softmax_backward_data.default` | _softmax_backward_data | Backward | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 2897 | `aten._softmax_backward_data.out` | _softmax_backward_data | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2898 | `aten._sparse_log_softmax_backward_data.default` | _sparse_log_softmax_backward_data | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2899 | `aten._sparse_log_softmax_backward_data.out` | _sparse_log_softmax_backward_data | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2900 | `aten._sparse_mm_reduce_impl_backward.default` | _sparse_mm_reduce_impl_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2901 | `aten._sparse_softmax_backward_data.default` | _sparse_softmax_backward_data | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2902 | `aten._sparse_softmax_backward_data.out` | _sparse_softmax_backward_data | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2903 | `aten._sparse_sum_backward.default` | _sparse_sum_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2904 | `aten._sparse_sum_backward.out` | _sparse_sum_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2905 | `aten._thnn_differentiable_gru_cell_backward.default` | _thnn_differentiable_gru_cell_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2906 | `aten._thnn_differentiable_lstm_cell_backward.default` | _thnn_differentiable_lstm_cell_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2907 | `aten._thnn_fused_gru_cell_backward.default` | _thnn_fused_gru_cell_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2908 | `aten._thnn_fused_gru_cell_backward.out` | _thnn_fused_gru_cell_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2909 | `aten._thnn_fused_lstm_cell_backward.default` | _thnn_fused_lstm_cell_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2910 | `aten._thnn_fused_lstm_cell_backward_impl.default` | _thnn_fused_lstm_cell_backward_impl | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2911 | `aten._thnn_fused_lstm_cell_backward_impl.out` | _thnn_fused_lstm_cell_backward_impl | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2912 | `aten._upsample_bicubic2d_aa_backward.default` | _upsample_bicubic2d_aa_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2913 | `aten._upsample_bicubic2d_aa_backward.grad_input` | _upsample_bicubic2d_aa_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2914 | `aten._upsample_bilinear2d_aa_backward.default` | _upsample_bilinear2d_aa_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2915 | `aten._upsample_bilinear2d_aa_backward.grad_input` | _upsample_bilinear2d_aa_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2916 | `aten._upsample_nearest_exact1d_backward.default` | _upsample_nearest_exact1d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2917 | `aten._upsample_nearest_exact1d_backward.grad_input` | _upsample_nearest_exact1d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2918 | `aten._upsample_nearest_exact2d_backward.default` | _upsample_nearest_exact2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2919 | `aten._upsample_nearest_exact2d_backward.grad_input` | _upsample_nearest_exact2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2920 | `aten._upsample_nearest_exact3d_backward.default` | _upsample_nearest_exact3d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2921 | `aten._upsample_nearest_exact3d_backward.grad_input` | _upsample_nearest_exact3d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2922 | `aten._weight_norm_differentiable_backward.default` | _weight_norm_differentiable_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2923 | `aten._weight_norm_interface_backward.default` | _weight_norm_interface_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2924 | `aten._weight_norm_interface_backward.out` | _weight_norm_interface_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2925 | `aten.adaptive_avg_pool3d_backward.grad_input` | adaptive_avg_pool3d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2926 | `aten.adaptive_max_pool2d_backward.default` | adaptive_max_pool2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2927 | `aten.adaptive_max_pool2d_backward.grad_input` | adaptive_max_pool2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2928 | `aten.adaptive_max_pool3d_backward.default` | adaptive_max_pool3d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2929 | `aten.adaptive_max_pool3d_backward.grad_input` | adaptive_max_pool3d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2930 | `aten.affine_grid_generator_backward.default` | affine_grid_generator_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2931 | `aten.avg_pool2d_backward.default` | avg_pool2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2932 | `aten.avg_pool2d_backward.grad_input` | avg_pool2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2933 | `aten.avg_pool3d_backward.default` | avg_pool3d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2934 | `aten.avg_pool3d_backward.grad_input` | avg_pool3d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2935 | `aten.backward.TensorList` | backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2936 | `aten.backward.default` | backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2937 | `aten.batch_norm_backward.default` | batch_norm_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2938 | `aten.batch_norm_backward_elemt.default` | batch_norm_backward_elemt | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2939 | `aten.batch_norm_backward_elemt.out` | batch_norm_backward_elemt | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2940 | `aten.batch_norm_backward_reduce.default` | batch_norm_backward_reduce | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2941 | `aten.batch_norm_backward_reduce.out` | batch_norm_backward_reduce | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2942 | `aten.binary_cross_entropy_backward.default` | binary_cross_entropy_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2943 | `aten.binary_cross_entropy_backward.grad_input` | binary_cross_entropy_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2944 | `aten.conv_tbc_backward.default` | conv_tbc_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2945 | `aten.convolution_backward.default` | convolution_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2946 | `aten.convolution_backward.out` | convolution_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2947 | `aten.convolution_backward_overrideable.default` | convolution_backward_overrideable | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2948 | `aten.convolution_backward_overrideable.out` | convolution_backward_overrideable | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2949 | `aten.cudnn_affine_grid_generator_backward.default` | cudnn_affine_grid_generator_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2950 | `aten.cudnn_affine_grid_generator_backward.out` | cudnn_affine_grid_generator_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2951 | `aten.cudnn_batch_norm_backward.default` | cudnn_batch_norm_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2952 | `aten.cudnn_batch_norm_backward.out` | cudnn_batch_norm_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2953 | `aten.cudnn_grid_sampler_backward.default` | cudnn_grid_sampler_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2954 | `aten.cudnn_grid_sampler_backward.out` | cudnn_grid_sampler_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2955 | `aten.cummaxmin_backward.default` | cummaxmin_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2956 | `aten.cumprod_backward.default` | cumprod_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2957 | `aten.diagonal_backward.default` | diagonal_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2958 | `aten.diagonal_backward.out` | diagonal_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2959 | `aten.dist_backward.default` | dist_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2960 | `aten.elu_backward.default` | elu_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2961 | `aten.elu_backward.grad_input` | elu_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2962 | `aten.embedding_backward.default` | embedding_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2963 | `aten.embedding_dense_backward.default` | embedding_dense_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2964 | `aten.embedding_dense_backward.out` | embedding_dense_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2965 | `aten.embedding_sparse_backward.default` | embedding_sparse_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2966 | `aten.fake_quantize_per_channel_affine_cachemask_backward.default` | fake_quantize_per_channel_affine_cachemask_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2967 | `aten.fake_quantize_per_tensor_affine_cachemask_backward.default` | fake_quantize_per_tensor_affine_cachemask_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2968 | `aten.fractional_max_pool2d_backward.default` | fractional_max_pool2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2969 | `aten.fractional_max_pool2d_backward.grad_input` | fractional_max_pool2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2970 | `aten.fractional_max_pool3d_backward.default` | fractional_max_pool3d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2971 | `aten.fractional_max_pool3d_backward.grad_input` | fractional_max_pool3d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2972 | `aten.gather_backward.default` | gather_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2973 | `aten.gelu_backward.grad_input` | gelu_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2974 | `aten.glu_backward.default` | glu_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2975 | `aten.glu_backward.grad_input` | glu_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2976 | `aten.glu_backward_jvp.default` | glu_backward_jvp | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2977 | `aten.glu_backward_jvp.out` | glu_backward_jvp | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2978 | `aten.glu_jvp.default` | glu_jvp | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2979 | `aten.glu_jvp.out` | glu_jvp | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2980 | `aten.grid_sampler_2d_backward.default` | grid_sampler_2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2981 | `aten.grid_sampler_2d_backward.out` | grid_sampler_2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2982 | `aten.grid_sampler_3d_backward.default` | grid_sampler_3d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2983 | `aten.grid_sampler_3d_backward.out` | grid_sampler_3d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2984 | `aten.hardshrink_backward.default` | hardshrink_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2985 | `aten.hardshrink_backward.grad_input` | hardshrink_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2986 | `aten.hardsigmoid_backward.default` | hardsigmoid_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2987 | `aten.hardsigmoid_backward.grad_input` | hardsigmoid_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2988 | `aten.hardswish_backward.default` | hardswish_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2989 | `aten.hardswish_backward.out` | hardswish_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2990 | `aten.hardtanh_backward.default` | hardtanh_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2991 | `aten.hardtanh_backward.grad_input` | hardtanh_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2992 | `aten.huber_loss_backward.default` | huber_loss_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2993 | `aten.huber_loss_backward.out` | huber_loss_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2994 | `aten.index_select_backward.default` | index_select_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2995 | `aten.infinitely_differentiable_gelu_backward.default` | infinitely_differentiable_gelu_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2996 | `aten.leaky_relu_backward.default` | leaky_relu_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2997 | `aten.leaky_relu_backward.grad_input` | leaky_relu_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 2998 | `aten.linear_backward.default` | linear_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 2999 | `aten.linear_backward.out` | linear_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3000 | `aten.log_sigmoid_backward.default` | log_sigmoid_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3001 | `aten.log_sigmoid_backward.grad_input` | log_sigmoid_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3002 | `aten.logit_backward.grad_input` | logit_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3003 | `aten.lstm_mps_backward.default` | lstm_mps_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3004 | `aten.lstm_mps_backward.out` | lstm_mps_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3005 | `aten.masked_scatter_backward.default` | masked_scatter_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3006 | `aten.masked_select_backward.default` | masked_select_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3007 | `aten.matmul_backward.default` | matmul_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3008 | `aten.matmul_backward.out` | matmul_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3009 | `aten.matrix_exp_backward.default` | matrix_exp_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3010 | `aten.max_pool2d_backward.default` | max_pool2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3011 | `aten.max_pool2d_backward.out` | max_pool2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3012 | `aten.max_pool2d_with_indices_backward.default` | max_pool2d_with_indices_backward | Backward | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 3013 | `aten.max_pool2d_with_indices_backward.grad_input` | max_pool2d_with_indices_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3014 | `aten.max_pool3d_with_indices_backward.default` | max_pool3d_with_indices_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3015 | `aten.max_pool3d_with_indices_backward.grad_input` | max_pool3d_with_indices_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3016 | `aten.miopen_batch_norm_backward.default` | miopen_batch_norm_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3017 | `aten.miopen_batch_norm_backward.out` | miopen_batch_norm_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3018 | `aten.miopen_rnn_backward.default` | miopen_rnn_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3019 | `aten.miopen_rnn_backward.out` | miopen_rnn_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3020 | `aten.mish_backward.default` | mish_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3021 | `aten.mkldnn_adaptive_avg_pool2d_backward.default` | mkldnn_adaptive_avg_pool2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3022 | `aten.mkldnn_adaptive_avg_pool2d_backward.out` | mkldnn_adaptive_avg_pool2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3023 | `aten.mkldnn_linear_backward.default` | mkldnn_linear_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3024 | `aten.mkldnn_linear_backward.out` | mkldnn_linear_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3025 | `aten.mkldnn_linear_backward_input.default` | mkldnn_linear_backward_input | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3026 | `aten.mkldnn_linear_backward_input.out` | mkldnn_linear_backward_input | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3027 | `aten.mkldnn_linear_backward_weights.default` | mkldnn_linear_backward_weights | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3028 | `aten.mkldnn_linear_backward_weights.out` | mkldnn_linear_backward_weights | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3029 | `aten.mkldnn_max_pool2d_backward.default` | mkldnn_max_pool2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3030 | `aten.mkldnn_max_pool2d_backward.out` | mkldnn_max_pool2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3031 | `aten.mkldnn_max_pool3d_backward.default` | mkldnn_max_pool3d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3032 | `aten.mkldnn_max_pool3d_backward.out` | mkldnn_max_pool3d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3033 | `aten.mkldnn_rnn_layer_backward.default` | mkldnn_rnn_layer_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3034 | `aten.mkldnn_rnn_layer_backward.out` | mkldnn_rnn_layer_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3035 | `aten.mps_convolution_backward.default` | mps_convolution_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3036 | `aten.mps_convolution_backward.out` | mps_convolution_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3037 | `aten.mps_convolution_transpose_backward.default` | mps_convolution_transpose_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3038 | `aten.mps_convolution_transpose_backward.out` | mps_convolution_transpose_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3039 | `aten.mse_loss_backward.default` | mse_loss_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3040 | `aten.mse_loss_backward.grad_input` | mse_loss_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3041 | `aten.multi_margin_loss_backward.default` | multi_margin_loss_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3042 | `aten.multi_margin_loss_backward.grad_input` | multi_margin_loss_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3043 | `aten.multilabel_margin_loss_backward.default` | multilabel_margin_loss_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3044 | `aten.multilabel_margin_loss_backward.grad_input` | multilabel_margin_loss_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3045 | `aten.native_batch_norm_backward.default` | native_batch_norm_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3046 | `aten.native_batch_norm_backward.out` | native_batch_norm_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3047 | `aten.native_dropout_backward.out` | native_dropout_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3048 | `aten.native_group_norm_backward.default` | native_group_norm_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3049 | `aten.native_group_norm_backward.out` | native_group_norm_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3050 | `aten.native_layer_norm_backward.default` | native_layer_norm_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3051 | `aten.native_layer_norm_backward.out` | native_layer_norm_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3052 | `aten.nll_loss2d_backward.default` | nll_loss2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3053 | `aten.nll_loss2d_backward.grad_input` | nll_loss2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3054 | `aten.nll_loss_backward.default` | nll_loss_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3055 | `aten.nll_loss_backward.grad_input` | nll_loss_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3056 | `aten.reflection_pad1d_backward.default` | reflection_pad1d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3057 | `aten.reflection_pad1d_backward.grad_input` | reflection_pad1d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3058 | `aten.reflection_pad2d_backward.default` | reflection_pad2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3059 | `aten.reflection_pad2d_backward.grad_input` | reflection_pad2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3060 | `aten.reflection_pad3d_backward.default` | reflection_pad3d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3061 | `aten.reflection_pad3d_backward.grad_input` | reflection_pad3d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3062 | `aten.replication_pad1d_backward.default` | replication_pad1d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3063 | `aten.replication_pad1d_backward.grad_input` | replication_pad1d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3064 | `aten.replication_pad2d_backward.default` | replication_pad2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3065 | `aten.replication_pad2d_backward.grad_input` | replication_pad2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3066 | `aten.replication_pad3d_backward.default` | replication_pad3d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3067 | `aten.replication_pad3d_backward.grad_input` | replication_pad3d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3068 | `aten.rrelu_with_noise_backward.default` | rrelu_with_noise_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3069 | `aten.rrelu_with_noise_backward.out` | rrelu_with_noise_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3070 | `aten.select_backward.default` | select_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3071 | `aten.select_backward.out` | select_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3072 | `aten.sigmoid_backward.grad_input` | sigmoid_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3073 | `aten.silu_backward.grad_input` | silu_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3074 | `aten.slice_backward.default` | slice_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3075 | `aten.slice_backward.out` | slice_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3076 | `aten.smooth_l1_loss_backward.default` | smooth_l1_loss_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3077 | `aten.smooth_l1_loss_backward.grad_input` | smooth_l1_loss_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3078 | `aten.soft_margin_loss_backward.default` | soft_margin_loss_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3079 | `aten.soft_margin_loss_backward.grad_input` | soft_margin_loss_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3080 | `aten.softplus_backward.default` | softplus_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3081 | `aten.softplus_backward.grad_input` | softplus_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3082 | `aten.softshrink_backward.default` | softshrink_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3083 | `aten.softshrink_backward.grad_input` | softshrink_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3084 | `aten.tanh_backward.grad_input` | tanh_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3085 | `aten.threshold_backward.grad_input` | threshold_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3086 | `aten.to_dense_backward.default` | to_dense_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3087 | `aten.to_mkldnn_backward.default` | to_mkldnn_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3088 | `aten.trace_backward.default` | trace_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3089 | `aten.unfold_backward.default` | unfold_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3090 | `aten.unfold_backward.out` | unfold_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3091 | `aten.upsample_bicubic2d_backward.default` | upsample_bicubic2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3092 | `aten.upsample_bicubic2d_backward.grad_input` | upsample_bicubic2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3093 | `aten.upsample_bilinear2d_backward.default` | upsample_bilinear2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3094 | `aten.upsample_bilinear2d_backward.grad_input` | upsample_bilinear2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3095 | `aten.upsample_linear1d_backward.default` | upsample_linear1d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3096 | `aten.upsample_linear1d_backward.grad_input` | upsample_linear1d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3097 | `aten.upsample_nearest1d_backward.default` | upsample_nearest1d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3098 | `aten.upsample_nearest1d_backward.grad_input` | upsample_nearest1d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3099 | `aten.upsample_nearest2d_backward.default` | upsample_nearest2d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3100 | `aten.upsample_nearest2d_backward.grad_input` | upsample_nearest2d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3101 | `aten.upsample_nearest3d_backward.default` | upsample_nearest3d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3102 | `aten.upsample_nearest3d_backward.grad_input` | upsample_nearest3d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3103 | `aten.upsample_trilinear3d_backward.default` | upsample_trilinear3d_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3104 | `aten.upsample_trilinear3d_backward.grad_input` | upsample_trilinear3d_backward | Backward | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3105 | `aten.value_selecting_reduction_backward.default` | value_selecting_reduction_backward | Backward | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |

## Backend

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 3106 | `aten._cudnn_init_dropout_state.default` | _cudnn_init_dropout_state | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3107 | `aten._cudnn_init_dropout_state.out` | _cudnn_init_dropout_state | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3108 | `aten._mkldnn_reshape.default` | _mkldnn_reshape | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3109 | `aten._mkldnn_reshape.out` | _mkldnn_reshape | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3110 | `aten._mkldnn_transpose.default` | _mkldnn_transpose | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3111 | `aten._mkldnn_transpose.out` | _mkldnn_transpose | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3112 | `aten._mkldnn_transpose_.default` | _mkldnn_transpose_ | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3113 | `aten._nested_compute_contiguous_strides_offsets.default` | _nested_compute_contiguous_strides_offsets | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3114 | `aten._nested_get_jagged_dummy.default` | _nested_get_jagged_dummy | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3115 | `aten._nested_get_lengths.default` | _nested_get_lengths | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3116 | `aten._nested_get_max_seqlen.default` | _nested_get_max_seqlen | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3117 | `aten._nested_get_min_seqlen.default` | _nested_get_min_seqlen | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3118 | `aten._nested_get_offsets.default` | _nested_get_offsets | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3119 | `aten._nested_get_ragged_idx.default` | _nested_get_ragged_idx | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3120 | `aten._nested_get_values.default` | _nested_get_values | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3121 | `aten._nested_get_values_copy.default` | _nested_get_values_copy | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3122 | `aten._nested_get_values_copy.out` | _nested_get_values_copy | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3123 | `aten._nested_tensor_from_mask.default` | _nested_tensor_from_mask | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3124 | `aten._nested_tensor_from_mask.out` | _nested_tensor_from_mask | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3125 | `aten._nested_tensor_from_mask_left_aligned.default` | _nested_tensor_from_mask_left_aligned | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3126 | `aten._nested_tensor_from_tensor_list.default` | _nested_tensor_from_tensor_list | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3127 | `aten._nested_tensor_from_tensor_list.out` | _nested_tensor_from_tensor_list | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3128 | `aten._nested_tensor_size.default` | _nested_tensor_size | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3129 | `aten._nested_tensor_size.out` | _nested_tensor_size | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3130 | `aten._nested_tensor_softmax_with_shape.default` | _nested_tensor_softmax_with_shape | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3131 | `aten._nested_tensor_storage_offsets.default` | _nested_tensor_storage_offsets | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3132 | `aten._nested_tensor_storage_offsets.out` | _nested_tensor_storage_offsets | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3133 | `aten._nested_tensor_strides.default` | _nested_tensor_strides | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3134 | `aten._nested_tensor_strides.out` | _nested_tensor_strides | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3135 | `aten._nested_view_from_buffer.default` | _nested_view_from_buffer | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3136 | `aten._nested_view_from_buffer_copy.default` | _nested_view_from_buffer_copy | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3137 | `aten._nested_view_from_buffer_copy.out` | _nested_view_from_buffer_copy | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3138 | `aten._nested_view_from_jagged.default` | _nested_view_from_jagged | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3139 | `aten._nested_view_from_jagged_copy.default` | _nested_view_from_jagged_copy | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3140 | `aten._nested_view_from_jagged_copy.out` | _nested_view_from_jagged_copy | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3141 | `aten.cudnn_is_acceptable.default` | cudnn_is_acceptable | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3142 | `aten.mkldnn_linear.default` | mkldnn_linear | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3143 | `aten.mkldnn_linear.out` | mkldnn_linear | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3144 | `aten.to_mkldnn.default` | to_mkldnn | Backend | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3145 | `aten.to_mkldnn.out` | to_mkldnn | Backend | — | 未知（mutation/out） | — | — | — | — | 否 |

## Storage

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 3146 | `aten._foreach_copy.default` | _foreach_copy | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3147 | `aten._foreach_copy.out` | _foreach_copy | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3148 | `aten._foreach_copy_.default` | _foreach_copy_ | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3149 | `aten._local_scalar_dense.default` | _local_scalar_dense | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3150 | `aten._pin_memory.default` | _pin_memory | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3151 | `aten._pin_memory.out` | _pin_memory | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3152 | `aten.copy.Dict_Tensor` | copy | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3153 | `aten.copy.Dict_bool` | copy | Storage | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3154 | `aten.copy.Dict_complex` | copy | Storage | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3155 | `aten.copy.Dict_float` | copy | Storage | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3156 | `aten.copy.Dict_int` | copy | Storage | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3157 | `aten.copy.Dict_str` | copy | Storage | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3158 | `aten.copy.default` | copy | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3159 | `aten.copy.out` | copy | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3160 | `aten.copy.t` | copy | Storage | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3161 | `aten.copy_.Tensor` | copy_ | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3162 | `aten.copy_.default` | copy_ | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3163 | `aten.copy_.float` | copy_ | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3164 | `aten.copy_.int` | copy_ | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3165 | `aten.cpu.default` | cpu | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3166 | `aten.cuda.default` | cuda | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3167 | `aten.data.default` | data | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3168 | `aten.dim.default` | dim | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3169 | `aten.is_contiguous.default` | is_contiguous | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3170 | `aten.is_contiguous.memory_format` | is_contiguous | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3171 | `aten.is_pinned.default` | is_pinned | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3172 | `aten.item.default` | item | Storage | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 3173 | `aten.lift.default` | lift | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3174 | `aten.lift.out` | lift | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3175 | `aten.lift_fresh.default` | lift_fresh | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3176 | `aten.lift_fresh_copy.default` | lift_fresh_copy | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3177 | `aten.lift_fresh_copy.out` | lift_fresh_copy | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3178 | `aten.numel.default` | numel | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3179 | `aten.pin_memory.default` | pin_memory | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3180 | `aten.record_stream.default` | record_stream | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3181 | `aten.resize.default` | resize | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3182 | `aten.resize.out` | resize | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3183 | `aten.resize_.default` | resize_ | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3184 | `aten.resize_as.default` | resize_as | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3185 | `aten.resize_as.out` | resize_as | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3186 | `aten.resize_as_.default` | resize_as_ | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3187 | `aten.set.default` | set | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3188 | `aten.set.out` | set | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3189 | `aten.set.source_Storage` | set | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3190 | `aten.set.source_Storage_out` | set | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3191 | `aten.set.source_Storage_storage_offset` | set | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3192 | `aten.set.source_Storage_storage_offset_out` | set | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3193 | `aten.set.source_Tensor` | set | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3194 | `aten.set.source_Tensor_out` | set | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3195 | `aten.set_.default` | set_ | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3196 | `aten.set_.source_Storage` | set_ | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3197 | `aten.set_.source_Storage_storage_offset` | set_ | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3198 | `aten.set_.source_Tensor` | set_ | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3199 | `aten.set_.source_Tensor_storage_offset` | set_ | Storage | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3200 | `aten.size.Dimname` | size | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3201 | `aten.size.default` | size | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3202 | `aten.size.int` | size | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3203 | `aten.storage_offset.default` | storage_offset | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3204 | `aten.stride.Dimname` | stride | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3205 | `aten.stride.default` | stride | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3206 | `aten.stride.int` | stride | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3207 | `aten.to.device` | to | Storage | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 3208 | `aten.to.dtype` | to | Storage | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 3209 | `aten.to.dtype_layout` | to | Storage | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 3210 | `aten.to.other` | to | Storage | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 3211 | `aten.to.prim_Device` | to | Storage | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 3212 | `aten.to.prim_dtype` | to | Storage | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 3213 | `aten.to.prim_other` | to | Storage | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 3214 | `aten.type_as.default` | type_as | Storage | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |

## Scalar

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 3215 | `aten.Bool.float` | Bool | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3216 | `aten.Bool.int` | Bool | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3217 | `aten.Complex.Scalar` | Complex | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3218 | `aten.Complex.bool_bool` | Complex | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3219 | `aten.Complex.bool_float` | Complex | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3220 | `aten.Complex.bool_int` | Complex | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3221 | `aten.Complex.float_bool` | Complex | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3222 | `aten.Complex.float_float` | Complex | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3223 | `aten.Complex.float_int` | Complex | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3224 | `aten.Complex.int_bool` | Complex | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3225 | `aten.Complex.int_float` | Complex | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3226 | `aten.Complex.int_int` | Complex | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3227 | `aten.Delete.Dict_bool` | Delete | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3228 | `aten.Delete.Dict_complex` | Delete | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3229 | `aten.Delete.Dict_float` | Delete | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3230 | `aten.Delete.Dict_int` | Delete | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3231 | `aten.Delete.Dict_str` | Delete | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3232 | `aten.Delete.t` | Delete | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3233 | `aten.Float.Scalar` | Float | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3234 | `aten.Float.bool` | Float | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3235 | `aten.Float.int` | Float | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3236 | `aten.Float.str` | Float | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3237 | `aten.Generator.default` | Generator | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3238 | `aten.Int.Scalar` | Int | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3239 | `aten.Int.bool` | Int | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3240 | `aten.Int.float` | Int | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3241 | `aten.Int.str` | Int | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3242 | `aten.Size.default` | Size | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3243 | `aten._assert_scalar.default` | _assert_scalar | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3244 | `aten._get_cpu_capability.default` | _get_cpu_capability | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3245 | `aten._get_tracing_state.default` | _get_tracing_state | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3246 | `aten._infer_size.default` | _infer_size | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3247 | `aten._nnpack_available.default` | _nnpack_available | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3248 | `aten._print.default` | _print | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3249 | `aten._set_item.bool` | _set_item | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3250 | `aten._set_item.complex` | _set_item | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3251 | `aten._set_item.float` | _set_item | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3252 | `aten._set_item.int` | _set_item | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3253 | `aten._set_item.str` | _set_item | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3254 | `aten._set_item.t` | _set_item | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3255 | `aten._size_if_not_equal.default` | _size_if_not_equal | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3256 | `aten._unwrap_optional.default` | _unwrap_optional | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3257 | `aten.append.t` | append | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3258 | `aten.bin.default` | bin | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3259 | `aten.can_cast.default` | can_cast | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3260 | `aten.capitalize.default` | capitalize | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3261 | `aten.center.default` | center | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3262 | `aten.chr.default` | chr | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3263 | `aten.clear.bool` | clear | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3264 | `aten.clear.complex` | clear | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3265 | `aten.clear.float` | clear | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3266 | `aten.clear.int` | clear | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3267 | `aten.clear.str` | clear | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3268 | `aten.clear.t` | clear | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3269 | `aten.confirmed_by_owner.default` | confirmed_by_owner | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3270 | `aten.count.bool` | count | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3271 | `aten.count.default` | count | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3272 | `aten.count.float` | count | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3273 | `aten.count.int` | count | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3274 | `aten.count.str` | count | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3275 | `aten.degrees.Scalar` | degrees | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3276 | `aten.degrees.float` | degrees | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3277 | `aten.degrees.int` | degrees | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3278 | `aten.device.default` | device | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3279 | `aten.device.with_index` | device | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3280 | `aten.dict.Dict_bool` | dict | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3281 | `aten.dict.Dict_complex` | dict | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3282 | `aten.dict.Dict_float` | dict | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3283 | `aten.dict.Dict_int` | dict | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3284 | `aten.dict.Dict_str` | dict | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3285 | `aten.dict.bool` | dict | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3286 | `aten.dict.complex` | dict | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3287 | `aten.dict.float` | dict | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3288 | `aten.dict.int` | dict | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3289 | `aten.dict.str` | dict | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3290 | `aten.divmod.float` | divmod | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3291 | `aten.divmod.float_int` | divmod | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3292 | `aten.divmod.int` | divmod | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3293 | `aten.divmod.int_float` | divmod | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3294 | `aten.endswith.default` | endswith | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3295 | `aten.expandtabs.default` | expandtabs | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3296 | `aten.extend.t` | extend | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3297 | `aten.fabs.Scalar` | fabs | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3298 | `aten.fabs.float` | fabs | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3299 | `aten.fabs.int` | fabs | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3300 | `aten.factorial.int` | factorial | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3301 | `aten.find.default` | find | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3302 | `aten.floordiv.default` | floordiv | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3303 | `aten.floordiv.float` | floordiv | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3304 | `aten.floordiv.float_int` | floordiv | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3305 | `aten.floordiv.int` | floordiv | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3306 | `aten.floordiv.int_float` | floordiv | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3307 | `aten.format.default` | format | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3308 | `aten.gamma.Scalar` | gamma | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3309 | `aten.gamma.float` | gamma | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3310 | `aten.gamma.int` | gamma | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3311 | `aten.get.bool` | get | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3312 | `aten.get.complex` | get | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3313 | `aten.get.default_bool` | get | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3314 | `aten.get.default_complex` | get | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3315 | `aten.get.default_float` | get | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3316 | `aten.get.default_int` | get | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3317 | `aten.get.default_str` | get | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3318 | `aten.get.float` | get | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3319 | `aten.get.int` | get | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3320 | `aten.get.str` | get | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3321 | `aten.get_autocast_dtype.default` | get_autocast_dtype | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3322 | `aten.has_torch_function.default` | has_torch_function | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3323 | `aten.hash.generic` | hash | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3324 | `aten.hex.default` | hex | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3325 | `aten.initial_seed.default` | initial_seed | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3326 | `aten.insert.t` | insert | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3327 | `aten.is_autocast_cpu_enabled.default` | is_autocast_cpu_enabled | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3328 | `aten.is_autocast_enabled.default` | is_autocast_enabled | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3329 | `aten.is_grad_enabled.default` | is_grad_enabled | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3330 | `aten.is_owner.default` | is_owner | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3331 | `aten.is_scripting.default` | is_scripting | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3332 | `aten.is_vulkan_available.default` | is_vulkan_available | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3333 | `aten.isalnum.default` | isalnum | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3334 | `aten.isalpha.default` | isalpha | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3335 | `aten.isdecimal.default` | isdecimal | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3336 | `aten.isdigit.default` | isdigit | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3337 | `aten.isidentifier.default` | isidentifier | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3338 | `aten.islower.default` | islower | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3339 | `aten.isnumeric.default` | isnumeric | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3340 | `aten.isprintable.default` | isprintable | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3341 | `aten.isspace.default` | isspace | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3342 | `aten.istitle.default` | istitle | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3343 | `aten.isupper.default` | isupper | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3344 | `aten.items.bool` | items | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3345 | `aten.items.complex` | items | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3346 | `aten.items.float` | items | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3347 | `aten.items.int` | items | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3348 | `aten.items.str` | items | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3349 | `aten.join.default` | join | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3350 | `aten.keys.bool` | keys | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3351 | `aten.keys.complex` | keys | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3352 | `aten.keys.float` | keys | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3353 | `aten.keys.int` | keys | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3354 | `aten.keys.str` | keys | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3355 | `aten.len.Dict_bool` | len | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3356 | `aten.len.Dict_complex` | len | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3357 | `aten.len.Dict_float` | len | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3358 | `aten.len.Dict_int` | len | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3359 | `aten.len.Dict_str` | len | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3360 | `aten.len.any` | len | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3361 | `aten.len.str` | len | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3362 | `aten.len.t` | len | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3363 | `aten.list.default` | list | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3364 | `aten.list.t` | list | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3365 | `aten.ljust.default` | ljust | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3366 | `aten.local_value.default` | local_value | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3367 | `aten.lower.default` | lower | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3368 | `aten.lstrip.default` | lstrip | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3369 | `aten.manual_seed.default` | manual_seed | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3370 | `aten.manual_seed.generator` | manual_seed | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3371 | `aten.mathremainder.default` | mathremainder | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3372 | `aten.mathremainder.float` | mathremainder | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3373 | `aten.mathremainder.float_int` | mathremainder | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3374 | `aten.mathremainder.int` | mathremainder | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3375 | `aten.mathremainder.int_float` | mathremainder | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3376 | `aten.modf.default` | modf | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3377 | `aten.oct.default` | oct | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3378 | `aten.ord.default` | ord | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3379 | `aten.owner.default` | owner | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3380 | `aten.owner_name.default` | owner_name | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3381 | `aten.partition.default` | partition | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3382 | `aten.percentFormat.default` | percentFormat | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3383 | `aten.pop.Dict_bool` | pop | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3384 | `aten.pop.Dict_complex` | pop | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3385 | `aten.pop.Dict_default_bool` | pop | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3386 | `aten.pop.Dict_default_complex` | pop | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3387 | `aten.pop.Dict_default_float` | pop | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3388 | `aten.pop.Dict_default_int` | pop | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3389 | `aten.pop.Dict_default_str` | pop | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3390 | `aten.pop.Dict_float` | pop | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3391 | `aten.pop.Dict_int` | pop | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3392 | `aten.pop.Dict_str` | pop | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3393 | `aten.pop.t` | pop | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3394 | `aten.popitem.bool` | popitem | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3395 | `aten.popitem.complex` | popitem | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3396 | `aten.popitem.float` | popitem | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3397 | `aten.popitem.int` | popitem | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3398 | `aten.popitem.str` | popitem | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3399 | `aten.promote_types.default` | promote_types | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3400 | `aten.radians.Scalar` | radians | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3401 | `aten.radians.float` | radians | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3402 | `aten.radians.int` | radians | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3403 | `aten.remove.bool` | remove | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3404 | `aten.remove.float` | remove | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3405 | `aten.remove.int` | remove | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3406 | `aten.remove.str` | remove | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3407 | `aten.replace.default` | replace | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3408 | `aten.result_type.Scalar_Scalar` | result_type | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3409 | `aten.reverse.t` | reverse | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3410 | `aten.rfind.default` | rfind | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3411 | `aten.rindex.default` | rindex | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3412 | `aten.rjust.default` | rjust | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3413 | `aten.rpartition.default` | rpartition | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3414 | `aten.rsplit.default` | rsplit | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3415 | `aten.rstrip.default` | rstrip | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3416 | `aten.save.default` | save | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3417 | `aten.seed.default` | seed | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3418 | `aten.set_grad_enabled.default` | set_grad_enabled | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3419 | `aten.setdefault.bool` | setdefault | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3420 | `aten.setdefault.complex` | setdefault | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3421 | `aten.setdefault.float` | setdefault | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3422 | `aten.setdefault.int` | setdefault | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3423 | `aten.setdefault.str` | setdefault | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3424 | `aten.sorted.any` | sorted | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3425 | `aten.sorted.bool` | sorted | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3426 | `aten.sorted.float` | sorted | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3427 | `aten.sorted.int` | sorted | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3428 | `aten.sorted.str` | sorted | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3429 | `aten.splitlines.default` | splitlines | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3430 | `aten.startswith.default` | startswith | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3431 | `aten.str.default` | str | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3432 | `aten.strip.default` | strip | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3433 | `aten.swapcase.default` | swapcase | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3434 | `aten.sym_constrain_range.default` | sym_constrain_range | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3435 | `aten.sym_constrain_range_for_size.default` | sym_constrain_range_for_size | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3436 | `aten.title.default` | title | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3437 | `aten.to_here.default` | to_here | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3438 | `aten.update.bool` | update | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3439 | `aten.update.complex` | update | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3440 | `aten.update.float` | update | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3441 | `aten.update.int` | update | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3442 | `aten.update.str` | update | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3443 | `aten.upper.default` | upper | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3444 | `aten.wait.default` | wait | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3445 | `aten.warn.default` | warn | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |
| 3446 | `aten.zfill.default` | zfill | Scalar | — | 不适用（无 Tensor） | — | — | — | — | 否 |

## Other

| # | ATen target | display name | category | family (original type) | dtype | result | arity | outputs | mode | 是否支持 |
|---:|---|---|---|---|---|---|---:|---:|---|---|
| 3447 | `aten.Bool.Tensor` | Bool | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3448 | `aten.Complex.Tensor_Tensor` | Complex | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3449 | `aten.Complex.Tensor_bool` | Complex | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3450 | `aten.Complex.Tensor_float` | Complex | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3451 | `aten.Complex.Tensor_int` | Complex | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3452 | `aten.Complex.bool_Tensor` | Complex | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3453 | `aten.Complex.float_Tensor` | Complex | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3454 | `aten.Complex.int_Tensor` | Complex | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3455 | `aten.ComplexImplicit.default` | ComplexImplicit | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3456 | `aten.Delete.Dict_Tensor` | Delete | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3457 | `aten.Float.Tensor` | Float | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3458 | `aten.FloatImplicit.default` | FloatImplicit | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3459 | `aten.Int.Tensor` | Int | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3460 | `aten.IntImplicit.default` | IntImplicit | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3461 | `aten.ScalarImplicit.default` | ScalarImplicit | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3462 | `aten._add_batch_dim.default` | _add_batch_dim | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3463 | `aten._add_relu.Scalar` | _add_relu | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3464 | `aten._add_relu.Scalar_out` | _add_relu | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3465 | `aten._add_relu.Tensor` | _add_relu | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3466 | `aten._add_relu.out` | _add_relu | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3467 | `aten._add_relu_.Scalar` | _add_relu_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3468 | `aten._add_relu_.Tensor` | _add_relu_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3469 | `aten._amp_foreach_non_finite_check_and_unscale.default` | _amp_foreach_non_finite_check_and_unscale | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3470 | `aten._amp_foreach_non_finite_check_and_unscale.out` | _amp_foreach_non_finite_check_and_unscale | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3471 | `aten._amp_foreach_non_finite_check_and_unscale_.default` | _amp_foreach_non_finite_check_and_unscale_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3472 | `aten._amp_update_scale.default` | _amp_update_scale | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3473 | `aten._amp_update_scale.out` | _amp_update_scale | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3474 | `aten._amp_update_scale_.default` | _amp_update_scale_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3475 | `aten._assert_async.default` | _assert_async | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3476 | `aten._assert_async.msg` | _assert_async | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3477 | `aten._assert_tensor_metadata.default` | _assert_tensor_metadata | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3478 | `aten._autocast_to_full_precision.default` | _autocast_to_full_precision | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3479 | `aten._autocast_to_reduced_precision.default` | _autocast_to_reduced_precision | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3480 | `aten._cast_Byte.default` | _cast_Byte | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3481 | `aten._cast_Char.default` | _cast_Char | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3482 | `aten._cast_Double.default` | _cast_Double | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3483 | `aten._cast_Float.default` | _cast_Float | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3484 | `aten._cast_Half.default` | _cast_Half | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3485 | `aten._cast_Int.default` | _cast_Int | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3486 | `aten._cast_Long.default` | _cast_Long | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3487 | `aten._cast_Short.default` | _cast_Short | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3488 | `aten._cdist_forward.default` | _cdist_forward | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3489 | `aten._cdist_forward.out` | _cdist_forward | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3490 | `aten._cholesky_solve_helper.default` | _cholesky_solve_helper | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3491 | `aten._cholesky_solve_helper.out` | _cholesky_solve_helper | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3492 | `aten._choose_qparams_per_tensor.default` | _choose_qparams_per_tensor | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3493 | `aten._chunk_cat.default` | _chunk_cat | Other | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 3494 | `aten._chunk_cat.out` | _chunk_cat | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3495 | `aten._coalesce.default` | _coalesce | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3496 | `aten._coalesce.out` | _coalesce | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3497 | `aten._coalesced.default` | _coalesced | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3498 | `aten._coalesced.out` | _coalesced | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3499 | `aten._coalesced_.default` | _coalesced_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3500 | `aten._compute_linear_combination.default` | _compute_linear_combination | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3501 | `aten._compute_linear_combination.out` | _compute_linear_combination | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3502 | `aten._conj_copy.default` | _conj_copy | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3503 | `aten._conj_copy.out` | _conj_copy | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3504 | `aten._copy_from.default` | _copy_from | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3505 | `aten._copy_from.out` | _copy_from | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3506 | `aten._copy_from_and_resize.default` | _copy_from_and_resize | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3507 | `aten._copy_from_and_resize.out` | _copy_from_and_resize | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3508 | `aten._cslt_compress.default` | _cslt_compress | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3509 | `aten._cummax_helper.default` | _cummax_helper | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3510 | `aten._cummin_helper.default` | _cummin_helper | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3511 | `aten._debug_has_internal_overlap.default` | _debug_has_internal_overlap | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3512 | `aten._dimI.default` | _dimI | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3513 | `aten._dimV.default` | _dimV | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3514 | `aten._dim_arange.default` | _dim_arange | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3515 | `aten._dirichlet_grad.default` | _dirichlet_grad | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3516 | `aten._dirichlet_grad.out` | _dirichlet_grad | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3517 | `aten._efficientzerotensor.default` | _efficientzerotensor | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3518 | `aten._efficientzerotensor.out` | _efficientzerotensor | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3519 | `aten._embedding_bag_forward_only.default` | _embedding_bag_forward_only | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3520 | `aten._embedding_bag_forward_only.out` | _embedding_bag_forward_only | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3521 | `aten._euclidean_dist.default` | _euclidean_dist | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3522 | `aten._euclidean_dist.out` | _euclidean_dist | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3523 | `aten._fill_mem_eff_dropout_mask_.default` | _fill_mem_eff_dropout_mask_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3524 | `aten._foobar.default` | _foobar | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3525 | `aten._foobar.out` | _foobar | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3526 | `aten._functional_assert_async.msg` | _functional_assert_async | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3527 | `aten._functional_assert_scalar.default` | _functional_assert_scalar | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3528 | `aten._functional_sym_constrain_range.default` | _functional_sym_constrain_range | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3529 | `aten._functional_sym_constrain_range_for_size.default` | _functional_sym_constrain_range_for_size | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3530 | `aten._fused_adagrad.default` | _fused_adagrad | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3531 | `aten._fused_adagrad.out` | _fused_adagrad | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3532 | `aten._fused_adagrad.tensor_lr` | _fused_adagrad | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3533 | `aten._fused_adagrad.tensor_lr_out` | _fused_adagrad | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3534 | `aten._fused_adagrad_.default` | _fused_adagrad_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3535 | `aten._fused_adagrad_.tensor_lr` | _fused_adagrad_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3536 | `aten._fused_adam.default` | _fused_adam | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3537 | `aten._fused_adam.out` | _fused_adam | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3538 | `aten._fused_adam.tensor_lr` | _fused_adam | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3539 | `aten._fused_adam.tensor_lr_out` | _fused_adam | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3540 | `aten._fused_adam_.default` | _fused_adam_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3541 | `aten._fused_adam_.tensor_lr` | _fused_adam_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3542 | `aten._fused_adamw.default` | _fused_adamw | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3543 | `aten._fused_adamw.out` | _fused_adamw | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3544 | `aten._fused_adamw.tensor_lr` | _fused_adamw | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3545 | `aten._fused_adamw.tensor_lr_out` | _fused_adamw | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3546 | `aten._fused_adamw_.default` | _fused_adamw_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3547 | `aten._fused_adamw_.tensor_lr` | _fused_adamw_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3548 | `aten._fused_dropout.default` | _fused_dropout | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3549 | `aten._fused_dropout.out` | _fused_dropout | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3550 | `aten._fused_moving_avg_obs_fq_helper.default` | _fused_moving_avg_obs_fq_helper | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3551 | `aten._fused_moving_avg_obs_fq_helper.out` | _fused_moving_avg_obs_fq_helper | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3552 | `aten._fused_moving_avg_obs_fq_helper_functional.default` | _fused_moving_avg_obs_fq_helper_functional | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3553 | `aten._fused_rms_norm.default` | _fused_rms_norm | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3554 | `aten._fused_sdp_choice.default` | _fused_sdp_choice | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3555 | `aten._fused_sgd.default` | _fused_sgd | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3556 | `aten._fused_sgd.out` | _fused_sgd | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3557 | `aten._fused_sgd.tensor_lr` | _fused_sgd | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3558 | `aten._fused_sgd.tensor_lr_out` | _fused_sgd | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3559 | `aten._fused_sgd_.default` | _fused_sgd_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3560 | `aten._fused_sgd_.tensor_lr` | _fused_sgd_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3561 | `aten._fw_primal.default` | _fw_primal | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3562 | `aten._fw_primal_copy.default` | _fw_primal_copy | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3563 | `aten._fw_primal_copy.out` | _fw_primal_copy | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3564 | `aten._grad_sum_to_size.default` | _grad_sum_to_size | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3565 | `aten._grouped_mm.default` | _grouped_mm | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3566 | `aten._has_compatible_shallow_copy_type.default` | _has_compatible_shallow_copy_type | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3567 | `aten._has_same_storage_numel.default` | _has_same_storage_numel | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3568 | `aten._histogramdd_bin_edges.default` | _histogramdd_bin_edges | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3569 | `aten._histogramdd_bin_edges.out` | _histogramdd_bin_edges | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3570 | `aten._histogramdd_from_bin_cts.default` | _histogramdd_from_bin_cts | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3571 | `aten._histogramdd_from_bin_cts.out` | _histogramdd_from_bin_cts | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3572 | `aten._histogramdd_from_bin_tensors.default` | _histogramdd_from_bin_tensors | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3573 | `aten._histogramdd_from_bin_tensors.out` | _histogramdd_from_bin_tensors | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3574 | `aten._index_put_impl.default` | _index_put_impl | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3575 | `aten._index_put_impl.out` | _index_put_impl | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3576 | `aten._index_put_impl_.default` | _index_put_impl_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3577 | `aten._index_put_impl_.hacked_twin` | _index_put_impl_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3578 | `aten._indices.default` | _indices | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3579 | `aten._indices_copy.default` | _indices_copy | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3580 | `aten._indices_copy.out` | _indices_copy | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3581 | `aten._int_mm.default` | _int_mm | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3582 | `aten._int_mm.out` | _int_mm | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3583 | `aten._is_all_true.default` | _is_all_true | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3584 | `aten._is_any_true.default` | _is_any_true | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3585 | `aten._is_zerotensor.default` | _is_zerotensor | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3586 | `aten._lazy_clone.default` | _lazy_clone | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3587 | `aten._list_to_tensor.default` | _list_to_tensor | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3588 | `aten._lu_with_info.default` | _lu_with_info | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3589 | `aten._make_dep_token.default` | _make_dep_token | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3590 | `aten._make_dual.default` | _make_dual | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3591 | `aten._make_dual_copy.default` | _make_dual_copy | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3592 | `aten._make_dual_copy.out` | _make_dual_copy | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3593 | `aten._masked_scale.default` | _masked_scale | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3594 | `aten._masked_scale.out` | _masked_scale | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3595 | `aten._masked_softmax.default` | _masked_softmax | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3596 | `aten._masked_softmax.out` | _masked_softmax | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3597 | `aten._mixed_dtypes_linear.default` | _mixed_dtypes_linear | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3598 | `aten._ncf_unsqueeze.default` | _ncf_unsqueeze | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3599 | `aten._ncf_view.default` | _ncf_view | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3600 | `aten._neg_view.default` | _neg_view | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3601 | `aten._neg_view_copy.default` | _neg_view_copy | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3602 | `aten._neg_view_copy.out` | _neg_view_copy | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3603 | `aten._new_zeros_with_same_feature_meta.default` | _new_zeros_with_same_feature_meta | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3604 | `aten._new_zeros_with_same_feature_meta.out` | _new_zeros_with_same_feature_meta | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3605 | `aten._nnz.default` | _nnz | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3606 | `aten._no_grad_embedding_renorm_.default` | _no_grad_embedding_renorm_ | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3607 | `aten._no_grad_fill_.default` | _no_grad_fill_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3608 | `aten._no_grad_normal_.default` | _no_grad_normal_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3609 | `aten._no_grad_uniform_.default` | _no_grad_uniform_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3610 | `aten._no_grad_zero_.default` | _no_grad_zero_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3611 | `aten._pack_sequence.default` | _pack_sequence | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3612 | `aten._pdist_forward.default` | _pdist_forward | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3613 | `aten._pdist_forward.out` | _pdist_forward | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3614 | `aten._propagate_xla_data.default` | _propagate_xla_data | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3615 | `aten._remove_batch_dim.default` | _remove_batch_dim | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3616 | `aten._reshape_copy.default` | _reshape_copy | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3617 | `aten._reshape_from_tensor.default` | _reshape_from_tensor | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3618 | `aten._resize_output.default` | _resize_output | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3619 | `aten._resize_output.out` | _resize_output | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3620 | `aten._resize_output_.default` | _resize_output_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3621 | `aten._rowwise_prune.default` | _rowwise_prune | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3622 | `aten._safe_softmax.default` | _safe_softmax | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3623 | `aten._sample_dirichlet.default` | _sample_dirichlet | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3624 | `aten._sample_dirichlet.out` | _sample_dirichlet | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3625 | `aten._saturate_weight_to_fp16.default` | _saturate_weight_to_fp16 | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3626 | `aten._scaled_grouped_mm.default` | _scaled_grouped_mm | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3627 | `aten._set_item.Tensor` | _set_item | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3628 | `aten._shape_as_tensor.default` | _shape_as_tensor | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3629 | `aten._sobol_engine_draw.default` | _sobol_engine_draw | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3630 | `aten._sobol_engine_ff_.default` | _sobol_engine_ff_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3631 | `aten._sobol_engine_initialize_state_.default` | _sobol_engine_initialize_state_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3632 | `aten._sobol_engine_scramble_.default` | _sobol_engine_scramble_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3633 | `aten._spdiags.default` | _spdiags | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3634 | `aten._spdiags.out` | _spdiags | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3635 | `aten._spsolve.default` | _spsolve | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3636 | `aten._standard_gamma.default` | _standard_gamma | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3637 | `aten._standard_gamma.out` | _standard_gamma | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3638 | `aten._standard_gamma_grad.default` | _standard_gamma_grad | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3639 | `aten._standard_gamma_grad.out` | _standard_gamma_grad | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3640 | `aten._tensor_to_list.default` | _tensor_to_list | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3641 | `aten._test_ambiguous_defaults.a` | _test_ambiguous_defaults | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3642 | `aten._test_ambiguous_defaults.b` | _test_ambiguous_defaults | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3643 | `aten._test_autograd_multiple_dispatch.fullcoverage` | _test_autograd_multiple_dispatch | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3644 | `aten._test_autograd_multiple_dispatch.fullcoverage_out` | _test_autograd_multiple_dispatch | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3645 | `aten._test_autograd_multiple_dispatch.ntonly` | _test_autograd_multiple_dispatch | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3646 | `aten._test_autograd_multiple_dispatch_view.default` | _test_autograd_multiple_dispatch_view | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3647 | `aten._test_autograd_multiple_dispatch_view_copy.default` | _test_autograd_multiple_dispatch_view_copy | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3648 | `aten._test_autograd_multiple_dispatch_view_copy.out` | _test_autograd_multiple_dispatch_view_copy | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3649 | `aten._test_check_tensor.default` | _test_check_tensor | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3650 | `aten._test_functorch_fallback.default` | _test_functorch_fallback | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3651 | `aten._test_functorch_fallback.out` | _test_functorch_fallback | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3652 | `aten._test_optional_filled_intlist.default` | _test_optional_filled_intlist | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3653 | `aten._test_optional_filled_intlist.out` | _test_optional_filled_intlist | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3654 | `aten._test_optional_floatlist.default` | _test_optional_floatlist | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3655 | `aten._test_optional_floatlist.out` | _test_optional_floatlist | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3656 | `aten._test_optional_intlist.default` | _test_optional_intlist | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3657 | `aten._test_optional_intlist.out` | _test_optional_intlist | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3658 | `aten._test_parallel_materialize.default` | _test_parallel_materialize | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3659 | `aten._test_serialization_subcmul.default` | _test_serialization_subcmul | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3660 | `aten._test_string_default.default` | _test_string_default | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3661 | `aten._test_warn_in_autograd.default` | _test_warn_in_autograd | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3662 | `aten._test_warn_in_autograd.out` | _test_warn_in_autograd | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3663 | `aten._to_copy.default` | _to_copy | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3664 | `aten._to_copy.out` | _to_copy | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3665 | `aten._to_cpu.default` | _to_cpu | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3666 | `aten._to_dense.default` | _to_dense | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3667 | `aten._to_dense.out` | _to_dense | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3668 | `aten._transform_bias_rescale_qkv.default` | _transform_bias_rescale_qkv | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3669 | `aten._transform_bias_rescale_qkv.out` | _transform_bias_rescale_qkv | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3670 | `aten._transformer_encoder_layer_fwd.default` | _transformer_encoder_layer_fwd | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3671 | `aten._transformer_encoder_layer_fwd.out` | _transformer_encoder_layer_fwd | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3672 | `aten._trilinear.default` | _trilinear | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3673 | `aten._trilinear.out` | _trilinear | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3674 | `aten._unpack_dual.default` | _unpack_dual | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3675 | `aten._unsafe_index.Tensor` | _unsafe_index | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3676 | `aten._unsafe_index.Tensor_hacked_twin` | _unsafe_index | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3677 | `aten._unsafe_index_put.default` | _unsafe_index_put | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3678 | `aten._unsafe_index_put.hacked_twin` | _unsafe_index_put | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3679 | `aten._unsafe_masked_index.default` | _unsafe_masked_index | Other | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 3680 | `aten._unsafe_masked_index_put_accumulate.default` | _unsafe_masked_index_put_accumulate | Other | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 3681 | `aten._values.default` | _values | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3682 | `aten._values_copy.default` | _values_copy | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3683 | `aten._values_copy.out` | _values_copy | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3684 | `aten._version.default` | _version | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3685 | `aten._weight_int4pack_mm.default` | _weight_int4pack_mm | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3686 | `aten._weight_int4pack_mm_for_cpu.default` | _weight_int4pack_mm_for_cpu | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3687 | `aten._weight_int4pack_mm_with_scales_and_zeros.default` | _weight_int4pack_mm_with_scales_and_zeros | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3688 | `aten._weight_int8pack_mm.default` | _weight_int8pack_mm | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3689 | `aten._wrapped_linear_prepack.default` | _wrapped_linear_prepack | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3690 | `aten.align_as.default` | align_as | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3691 | `aten.align_tensors.default` | align_tensors | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3692 | `aten.align_to.default` | align_to | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3693 | `aten.align_to.ellipsis_idx` | align_to | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3694 | `aten.allclose.default` | allclose | Other | — | 参考 T14（CPU/packet） | — | — | — | — | 否 |
| 3695 | `aten.bartlett_window.default` | bartlett_window | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3696 | `aten.bartlett_window.out` | bartlett_window | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3697 | `aten.bartlett_window.periodic` | bartlett_window | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3698 | `aten.bartlett_window.periodic_out` | bartlett_window | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3699 | `aten.blackman_window.default` | blackman_window | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3700 | `aten.blackman_window.out` | blackman_window | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3701 | `aten.blackman_window.periodic` | blackman_window | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3702 | `aten.blackman_window.periodic_out` | blackman_window | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3703 | `aten.chain_matmul.default` | chain_matmul | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3704 | `aten.chain_matmul.out` | chain_matmul | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3705 | `aten.chalf.default` | chalf | Other | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 3706 | `aten.clear.Tensor` | clear | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3707 | `aten.cosine_similarity.default` | cosine_similarity | Other | — | 参考 T12（CPU/packet） | — | — | — | — | 否 |
| 3708 | `aten.count.Tensor` | count | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3709 | `aten.dense_dim.default` | dense_dim | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3710 | `aten.diagonal_scatter.default` | diagonal_scatter | Other | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 3711 | `aten.diagonal_scatter.out` | diagonal_scatter | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3712 | `aten.dict.Dict_Tensor` | dict | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3713 | `aten.dict.Tensor` | dict | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3714 | `aten.dict.default` | dict | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3715 | `aten.element_size.default` | element_size | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3716 | `aten.embedding_renorm.default` | embedding_renorm | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3717 | `aten.embedding_renorm.out` | embedding_renorm | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3718 | `aten.embedding_renorm_.default` | embedding_renorm_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3719 | `aten.empty_permuted.default` | empty_permuted | Other | — | 参考 T04（CPU/packet） | — | — | — | — | 否 |
| 3720 | `aten.empty_permuted.out` | empty_permuted | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3721 | `aten.equal.default` | equal | Other | — | 参考 T05（CPU/packet） | — | — | — | — | 否 |
| 3722 | `aten.fill_diagonal_.default` | fill_diagonal_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3723 | `aten.flatten_dense_tensors.default` | flatten_dense_tensors | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3724 | `aten.frobenius_norm.dim` | frobenius_norm | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3725 | `aten.frobenius_norm.out` | frobenius_norm | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3726 | `aten.geqrf.a` | geqrf | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3727 | `aten.geqrf.default` | geqrf | Other | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 3728 | `aten.get.Tensor` | get | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3729 | `aten.get.default_Tensor` | get | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3730 | `aten.get_device.default` | get_device | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3731 | `aten.get_gradients.default` | get_gradients | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3732 | `aten.grad.default` | grad | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3733 | `aten.gradient.array` | gradient | Other | — | 参考 T23（CPU/packet） | — | — | — | — | 否 |
| 3734 | `aten.gradient.scalararray` | gradient | Other | — | 参考 T23（CPU/packet） | — | — | — | — | 否 |
| 3735 | `aten.gradient.scalarint` | gradient | Other | — | 参考 T23（CPU/packet） | — | — | — | — | 否 |
| 3736 | `aten.gradient.scalarrayarray` | gradient | Other | — | 参考 T23（CPU/packet） | — | — | — | — | 否 |
| 3737 | `aten.gradient.scalarrayint` | gradient | Other | — | 参考 T23（CPU/packet） | — | — | — | — | 否 |
| 3738 | `aten.gradient.tensorarray` | gradient | Other | — | 参考 T23（CPU/packet） | — | — | — | — | 否 |
| 3739 | `aten.gradient.tensorarrayint` | gradient | Other | — | 参考 T23（CPU/packet） | — | — | — | — | 否 |
| 3740 | `aten.hamming_window.default` | hamming_window | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3741 | `aten.hamming_window.out` | hamming_window | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3742 | `aten.hamming_window.periodic` | hamming_window | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3743 | `aten.hamming_window.periodic_alpha` | hamming_window | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3744 | `aten.hamming_window.periodic_alpha_beta` | hamming_window | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3745 | `aten.hamming_window.periodic_alpha_beta_out` | hamming_window | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3746 | `aten.hamming_window.periodic_alpha_out` | hamming_window | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3747 | `aten.hamming_window.periodic_out` | hamming_window | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3748 | `aten.hann_window.default` | hann_window | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3749 | `aten.hann_window.out` | hann_window | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3750 | `aten.hann_window.periodic` | hann_window | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3751 | `aten.hann_window.periodic_out` | hann_window | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3752 | `aten.hash_tensor.default` | hash_tensor | Other | — | 参考 T03（CPU/packet） | — | — | — | — | 否 |
| 3753 | `aten.hash_tensor.out` | hash_tensor | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3754 | `aten.is_coalesced.default` | is_coalesced | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3755 | `aten.is_complex.default` | is_complex | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3756 | `aten.is_conj.default` | is_conj | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3757 | `aten.is_distributed.default` | is_distributed | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3758 | `aten.is_floating_point.default` | is_floating_point | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3759 | `aten.is_inference.default` | is_inference | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3760 | `aten.is_leaf.default` | is_leaf | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3761 | `aten.is_neg.default` | is_neg | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3762 | `aten.is_non_overlapping_and_dense.default` | is_non_overlapping_and_dense | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3763 | `aten.is_nonzero.default` | is_nonzero | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3764 | `aten.is_same_size.default` | is_same_size | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3765 | `aten.is_set_to.default` | is_set_to | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3766 | `aten.is_signed.default` | is_signed | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3767 | `aten.is_strides_like_format.default` | is_strides_like_format | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3768 | `aten.items.Tensor` | items | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3769 | `aten.kaiser_window.beta` | kaiser_window | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3770 | `aten.kaiser_window.beta_out` | kaiser_window | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3771 | `aten.kaiser_window.default` | kaiser_window | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3772 | `aten.kaiser_window.out` | kaiser_window | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3773 | `aten.kaiser_window.periodic` | kaiser_window | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3774 | `aten.kaiser_window.periodic_out` | kaiser_window | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3775 | `aten.keys.Tensor` | keys | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3776 | `aten.len.Dict_Tensor` | len | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3777 | `aten.len.Tensor` | len | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3778 | `aten.log_sigmoid_forward.default` | log_sigmoid_forward | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3779 | `aten.log_sigmoid_forward.output` | log_sigmoid_forward | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3780 | `aten.native_norm.ScalarOpt_dim_dtype` | native_norm | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3781 | `aten.native_norm.ScalarOpt_dim_dtype_out` | native_norm | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3782 | `aten.native_norm.default` | native_norm | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3783 | `aten.native_norm.out` | native_norm | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3784 | `aten.nonzero_numpy.default` | nonzero_numpy | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3785 | `aten.nuclear_norm.default` | nuclear_norm | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3786 | `aten.nuclear_norm.dim` | nuclear_norm | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3787 | `aten.nuclear_norm.dim_out` | nuclear_norm | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3788 | `aten.nuclear_norm.out` | nuclear_norm | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3789 | `aten.orgqr.default` | orgqr | Other | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 3790 | `aten.orgqr.out` | orgqr | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3791 | `aten.ormqr.default` | ormqr | Other | — | 参考 T17（CPU/packet） | — | — | — | — | 否 |
| 3792 | `aten.ormqr.out` | ormqr | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3793 | `aten.output_nr.default` | output_nr | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3794 | `aten.pairwise_distance.default` | pairwise_distance | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3795 | `aten.pop.Dict_Tensor` | pop | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3796 | `aten.pop.Dict_default_Tensor` | pop | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3797 | `aten.popitem.Tensor` | popitem | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3798 | `aten.q_scale.default` | q_scale | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3799 | `aten.q_zero_point.default` | q_zero_point | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3800 | `aten.qscheme.default` | qscheme | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3801 | `aten.refine_names.default` | refine_names | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3802 | `aten.remove.Tensor` | remove | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3803 | `aten.rename.default` | rename | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3804 | `aten.rename_.default` | rename_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3805 | `aten.requires_grad_.default` | requires_grad_ | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3806 | `aten.result_type.Scalar` | result_type | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3807 | `aten.result_type.Scalar_Tensor` | result_type | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3808 | `aten.result_type.Tensor` | result_type | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3809 | `aten.retain_grad.default` | retain_grad | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3810 | `aten.retains_grad.default` | retains_grad | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3811 | `aten.set_data.default` | set_data | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3812 | `aten.setdefault.Tensor` | setdefault | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3813 | `aten.sorted.Tensor` | sorted | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3814 | `aten.sym_is_contiguous.default` | sym_is_contiguous | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3815 | `aten.sym_numel.default` | sym_numel | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3816 | `aten.sym_size.default` | sym_size | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3817 | `aten.sym_size.int` | sym_size | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3818 | `aten.sym_storage_offset.default` | sym_storage_offset | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3819 | `aten.sym_stride.default` | sym_stride | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3820 | `aten.sym_stride.int` | sym_stride | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3821 | `aten.tensordot.default` | tensordot | Other | — | 参考 T28（CPU/packet） | — | — | — | — | 否 |
| 3822 | `aten.tensordot.out` | tensordot | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3823 | `aten.to_dense.default` | to_dense | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3824 | `aten.tril_indices.default` | tril_indices | Other | — | 参考 T18（CPU/packet） | — | — | — | — | 否 |
| 3825 | `aten.tril_indices.out` | tril_indices | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3826 | `aten.triu_indices.default` | triu_indices | Other | — | 参考 T18（CPU/packet） | — | — | — | — | 否 |
| 3827 | `aten.triu_indices.out` | triu_indices | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
| 3828 | `aten.unflatten_dense_tensors.default` | unflatten_dense_tensors | Other | — | 未知（无直接 OpInfo） | — | — | — | — | 否 |
| 3829 | `aten.update.Tensor` | update | Other | — | 未知（mutation/out） | — | — | — | — | 否 |
