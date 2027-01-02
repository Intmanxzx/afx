---
name: kernel问题定位及修复
description: |
  使用替换 kernel 或临时编译 .so 定位 Autofuse kernel 精度、功能和编译问题。
  覆盖 TensorFlow -> GE -> Autofuse 与 PyTorch Inductor -> Autofuse 两条路线，
  并指导将临时验证结果回写到通用源码、基于 develop 推送个人仓库和创建 PR。
  **触发场景**：replace_kernel、Autofuse kernel 精度问题、融合 kernel 调试、
  Inductor kernel 缓存、临时 kernel 编译或修复 PR。
---

# Autofuse Kernel 定位与修复

## 代码仓库

修复问题前，根据问题所在模块拉取对应源码仓库：

- Graph Autofuse：<https://gitcode.com/cann/graph-autofusion>
- GE：<https://gitcode.com/cann/ge>
- TorchAir：<https://gitcode.com/Ascend/torchair>

定位阶段可以使用生成的 kernel 和临时 `.so` 做实验；确认修复方案后，必须回到对应源码仓库修改通用代码，再从目标仓库的最新 `develop` 分支提交 PR。

目标是完成下面的闭环：

```text
保留用户原始配置并复现问题
  -> 找到完整 kernel 源码
  -> 用临时 kernel 或临时 .so 验证修复假设
  -> 删除临时产物
  -> 将方案回写到通用源码并补回归测试
  -> 基于 develop 推送个人仓库并创建 PR
```

临时生成的 kernel、`.so`、cache 和 debug 目录只用于定位验证，不应进入最终 PR。

## 先准备可复现执行脚本

执行任何编译或运行命令前，先询问用户需要 `source` 的 CANN 环境脚本路径，例如 `set_env.sh` 或 `set_env.bash`。确认路径、CANN 版本、SoC 和运行时匹配后，再在复现脚本或执行命令中加载该环境；不要自行猜测或混用已有 CANN 环境。

如果路线是 Inductor + AF，还要先询问用户需要使用的 Conda 环境名称或路径。确认该环境中的 Python、PyTorch、torch_npu/TorchAir 和 graph-autofusion 版本匹配后，再激活 Conda 环境并执行复现；不要使用当前 shell 中未确认的 Python 环境。

Inductor + AF 需要安装与 Python、CANN 和 SoC 匹配的 `torch_npu` 与 `triton_ascend`。当前蓝区推荐包：

```text
torch_npu:
https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com/Triton_Innersource/inductor/20261011191338/torch_npu-2.10.0.post7.dev20261011-cp311-cp311-manylinux_2_28_aarch64.whl

triton_ascend:
https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/triton-ascend/20261011191350/triton_ascend-3.6.0%2Bdev20261011191350-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl
```

下载规则：

1. 以用户给出的最新时间戳作为起点。
2. 如果下载失败，将时间戳向前递减，同时修改 URL 路径和 wheel 文件名中的日期/版本字段，再继续尝试；`torch_npu` 和 `triton_ascend` 必须使用同一兼容构建，不能只回退其中一个包。
3. 根据目标 Python、架构、PyTorch、CANN 和 SoC 调整 wheel 文件名中的版本、Python ABI 和平台标签；不要为了命中 URL 而安装不匹配的包。
4. 持续向前尝试，直到找到一组完整且兼容的 `torch_npu` 与 `triton_ascend`，或者确认没有可用包并报告最后一次尝试的 URL 和错误。
5. 每次回退都记录 HTTP 结果、实际下载文件名、安装版本和 wheel 的 Python/架构标签；最终日志必须反映实际安装成功的版本，不能沿用失败包或旧环境日志。
6. 安装后在目标 Conda 环境中确认：`python --version`、`pip show torch-npu`、`pip show triton-ascend`、PyTorch/torch_npu 导入结果和 CANN 环境路径。

如果需要改造代码或定位生成的 kernel，先将用户脚本改造成明确的一条执行路线：

- **Inductor + AF**：使用用户原有模型和输入，通过 Inductor/NPU backend 触发 Autofuse kernel 生成，并设置 `TORCHINDUCTOR_CACHE_DIR`。
- **GE + AF**：使用 GE Session 或 TensorFlow -> GE 的用户脚本，通过 GE 图编译触发 Autofuse，并沿用用户原有的 `AUTOFUSE_FLAGS`、融合 pass 和精度配置。

改造后的脚本必须能够独立完成构图、编译、运行和结果比较；不要只静态修改生成文件。通过脚本和对应环境变量生成实际 kernel 后，再使用本 skill 的替换、临时编译和验证流程定位问题。

如果原脚本依赖 `libs`、内部测试 runner 或其他当前环境没有的测试框架目录，必须先去除这些依赖，改造成可独立运行的最小复现脚本。改造时保留原始算子链、输入 shape/dtype、用户指定的编译配置和参考结果比较逻辑；不要通过伪造依赖模块或跳过实际 kernel 编译来“复现”。

如果无法从用户脚本或环境判断实际使用的是 Inductor + AF 还是 GE + AF，应先询问用户，不要自行假设路线。

## 开始前确认问题类型

先向用户确认需要复现和修复的问题属于哪一类：

- **精度问题**：结果与参考实现不一致，需要明确误差、首个 mismatch 和参考输出。
- **功能问题**：运行失败、编译失败、kernel 不加载、结果异常或出现崩溃，需要明确错误日志和触发输入。
- **性能问题**：执行时间、吞吐、算子耗时或融合收益异常，需要明确基线、测试 shape、统计指标和比较方式。

如果用户没有说明问题类型，应先询问，不要直接假设为精度问题。后续复现命令、临时 kernel 修改和验证标准必须与问题类型一致。

## 路线选择

| 路线 | 定位方式 | 缓存设置 |
| --- | --- | --- |
| TensorFlow -> GE -> Autofuse | 使用 `AUTOFUSE_DFX_FLAGS` 的 `replace_kernel` 替换完整 device `.cpp`，再由 GE 编译链重新编译 | 沿用用户原始 TF/GE 配置；需要时单独设置 GE/TE cache |
| GE Session -> Autofuse | 与 TensorFlow -> GE 相同 | 沿用用户原始 GE 配置 |
| PyTorch Inductor -> Autofuse | 获取完整 device 源码，调用 AF 编译 API 编译临时 `.so` | 设置 `TORCHINDUCTOR_CACHE_DIR` 为本次实验的独立缓存目录 |

不要把两条路线混用：Inductor 不会因为设置 `--replace_kernel` 自动替换源码；TF/GE 的 `replace_kernel` 也不是 Inductor 的通用替换开关。

## 1. TensorFlow/GE 路线

### 1.1 先复现原始 kernel

保留用户测试脚本中的 `AUTOFUSE_FLAGS`、融合 pass、precision 配置和输入构造，不在 skill 中覆盖这些配置。只增加 debug 和替换所需的 DFX 参数：

```bash
export AUTOFUSE_DFX_FLAGS='--codegen_compile_debug=true;--debug_dir=/absolute/run/original'
python3 <用户原始测试脚本>
```

第一次运行确认：

- 原始 kernel 能稳定复现问题。
- 生成了 Autofuse device kernel 源码。
- 已取得实际 `graph_name` 和对应的 `<graph_name>_op_kernel.cpp`。

### 1.2 使用 `replace_kernel` 验证假设

替换根目录必须是真实目录，device 文件必须在根目录顶层并使用精确文件名：

```text
<replace_root>/<graph_name>_op_kernel.cpp
```

复制完整原始 kernel，只修改一个定位假设：

```bash
mkdir -p /absolute/run/replacement
cp /absolute/run/original/device/<graph_name>_op_kernel.cpp \
   /absolute/run/replacement/<graph_name>_op_kernel.cpp

# 在 replacement 中修改完整 kernel 源码。
# 保持入口、参数顺序、tiling data、workspace 和 ABI 不变。

export AUTOFUSE_DFX_FLAGS='--codegen_compile_debug=true;--debug_dir=/absolute/run/replaced;--replace_kernel=/absolute/run/replacement'
python3 <用户原始测试脚本>
```

用同一输入和同一参考实现比较原始结果与替换结果。必须确认替换真的生效：检查替换日志和实际 device 编译源码，不能只看 kernel 名称。

如果替换 kernel 消除了错误，说明问题位于该 kernel 的对应逻辑。再把最小修改回写到 graph-autofusion 的通用 API、codegen 或调度源码中。

## 2. Inductor 路线

### 2.1 设置主 kernel cache

Inductor 路线使用 `TORCHINDUCTOR_CACHE_DIR` 设置本次实验的独立缓存路径：

```bash
export TORCHINDUCTOR_CACHE_DIR=/absolute/run/cache/torchinductor
```

沿用用户原始的 Inductor/torch_npu/Autofuse 配置，不在 skill 中额外设置融合开关。

### 2.2 获取完整 kernel 并临时编译

从同一次 Inductor 编译结果取得完整 device kernel 源码、tiling header、host 源码和实际编译参数。不要只修改一个函数片段，也不要把扩展 `.so` 当成完整 Autofuse kernel。

使用 AF compiler API 编译临时 `.so`：

```python
from pathlib import Path
from autofuse.compile_adapter import jit_compile

source = Path('/absolute/run/inductor_sources')
output = Path('/absolute/run/temporary')
output.mkdir(parents=True, exist_ok=True)

jit_compile(
    (source / 'autofuse_tiling_data.h').read_text(),
    (source / 'host_impl.cpp').read_text(),
    (source / 'temporary_kernel.cpp').read_text(),
    [
        '--graph_name=actual_graph_name',
        '--soc_version=actual_soc_version',
        f'--output_file={output}/temporary_kernel.so',
    ],
)
```

根据实际交付形式选择 `jit_compile`、`kernel_compile`、`jit_compile_bin`、`jit_compile_v2` 或分阶段编译 API。保持 host/device ABI、tiling、workspace 和 split marker 一致。

使用临时 `.so` 运行同一输入，与原始结果和参考结果比较。独立 API 编译成功不等于已有 `torch.compile` callable 已加载新 `.so`；要按当前 torch_npu 版本重新触发编译或显式加载临时产物。

## 3. 回写通用修复

临时 kernel 或 `.so` 验证通过后：

1. 删除临时 `.so`、替换 kernel 和实验 cache。
2. 将最小修复回写到通用 graph-autofusion 源码。
3. 添加覆盖触发条件和边界布局的回归测试。
4. 重新构建相关 codegen/API/测试目标。
5. 不使用替换产物重新生成并运行，确认原始编译路径通过。
6. 执行 `git diff --check`、clang-format/pre-commit 和必要的 UT/ST。

最终修复不能依赖替换目录或临时 `.so`。

## 4. 基于 Develop 创建跨仓 PR

修复完成后，PR 必须从个人仓发起，目标仓必须是中心仓。这里的“个人仓”是开发者自己的 fork，例如 `Ren_Jie/graph-autofusion`；“中心仓”是上游仓库，例如 `cann/graph-autofusion`。不能在个人仓内部创建一个目标也是个人仓的 PR 来代替中心仓 PR。

### 4.1 创建干净分支

先确认两个仓库的 remote：

```bash
git remote -v
# origin   https://gitcode.com/cann/graph-autofusion.git
# personal https://gitcode.com/<user>/graph-autofusion.git
```

从中心仓最新 `develop` 创建修复分支，确保 PR 不带入其他分支提交：

```bash
git fetch origin develop
git switch -c fix/<short-name>-develop origin/develop

# 将本次通用源码修复和回归测试迁移到该分支。
git diff --check origin/develop...HEAD
git diff --name-only origin/develop...HEAD
```

提交前确认：

- 分支基于中心仓 `origin/develop`。
- 变更只包含通用源码、回归测试和必要文档。
- 不包含 kernel cache、临时 `.so`、设备产物、安装包或 debug dump。
- `git diff --name-only origin/develop...HEAD` 中没有无关文件。

### 4.2 提交并推送到个人仓

只暂存本次修复文件，不要使用 `git add .` 把实验产物带入提交：

```bash
git add <source-file> <regression-test-file>
git diff --cached --check
git diff --cached --stat
git commit -m "fix: <short description>"
git push -u personal fix/<short-name>-develop
```

推送成功后，先确认个人仓分支存在，再创建中心仓 PR。推送目标是个人仓，不能把 `origin` 当成推送目标：

```text
源仓：个人仓，例如 Ren_Jie/graph-autofusion
源分支：fix/<short-name>-develop
目标仓：中心仓，例如 cann/graph-autofusion
目标分支：develop
```

### 4.3 从个人仓创建中心仓 PR

GitCode Web 页面创建时，仓库选择中心仓 `cann/graph-autofusion`，源分支选择个人仓 `Ren_Jie:fix/<short-name>-develop`，目标分支选择 `develop`。

使用 GitCode API 创建时，接口必须调用中心仓的 pulls endpoint，并同时指定个人仓前缀：

```bash
curl --fail-with-body \
  -X POST \
  -H "PRIVATE-TOKEN: ${GITCODE_API_TOKEN}" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  --data-urlencode "title=fix: <short description>" \
  --data-urlencode "body=<PR description>" \
  --data-urlencode "head=<user>:fix/<short-name>-develop" \
  --data-urlencode "base=develop" \
  "https://gitcode.com/api/v5/repos/cann/graph-autofusion/pulls"
```

创建后必须核对返回信息：

- PR URL 的仓库是中心仓，而不是个人仓。
- `base.repo.full_name` 是 `cann/graph-autofusion`。
- `base.ref` 是 `develop`。
- `head.repo.full_name` 是个人仓，例如 `Ren_Jie/graph-autofusion`。
- `head.ref` 是本次修复分支。
- PR 状态为 `open`。

如果误在个人仓创建了 PR，应关闭该个人仓 PR，再创建正确的中心仓 PR，避免维护者误以为变更只提交给个人仓。

PR 描述应说明：原始问题、临时 kernel/`.so` 验证结果、最终源码修复、回归测试、验证命令、源仓、目标仓和目标分支。

### 4.4 PR 描述必须讲清根因和修复

PR 描述不能只罗列提交文件、日志和命令。必须让没有阅读源码的评审者看懂：发生了什么、为什么发生、修复改变了什么、证据如何证明修复有效。

至少包含以下四段：

```markdown
## 问题

说明用户看到的失败现象，并给出触发条件、实际结果和期望结果。
例如：开启 Autofuse 后，输出仍然是正确 shape，但某些位置读取了错误输入，CosSim 从 1 降到 0.22；关闭融合时结果正常。

## 根因

用简单语言说明错误发生在哪一步。需要回答：kernel 原本应该读取什么，实际读取了什么，哪个 stride、offset、索引、同步或缓存状态导致了差异。
例如：切分 Concat 时，代码用新的分段位置覆盖了输入原有的 Slice 偏移，导致第二段输入从错误的序列位置开始读取。

## 解决方式

说明修改了哪个通用仓库、哪个模块和哪条逻辑，并用一句话解释修复后的行为。
例如：保留输入原有的 Slice 偏移，再叠加 Concat 分段偏移，使最终地址重新变成“原 Slice 偏移 + 分段偏移 + tile 偏移”。

## 验证

列出原始 kernel、临时修复和正式源码修复的结果，以及回归测试命令和结果。
```

根因和解决方式应优先使用“读取了哪一段数据”“使用了哪个错误步长”“覆盖了哪个已有偏移”这类具体表达，随后再给出函数名、文件路径和代码符号。不要只写“修复索引问题”“修复精度问题”或“调整 codegen”，这些表述不能说明失败机制。

如果问题是精度问题，必须同时说明：

- 这是数值舍入误差，还是输入地址/布局错误造成的结果错位。
- 首个 mismatch 的位置、实际值和参考值。
- 临时 kernel 或 `.so` 修改如何验证根因。
- 正式源码修改后使用什么测试证明没有依赖临时产物。

如果完整测试存在与本次修改无关的环境失败，也要单独说明失败用例、错误信息和为什么与本次改动无关，不能用“测试基本通过”替代具体结果。

## 按 issue 维度验收（重要）

- `accuracy` issue：必须精度通过且功能正常；`function` issue：必须功能通过且精度通过。功能问题不能以精度失败收尾。
- 非 `performance` issue 出现纯性能失败（如 `SingleOpProfFailed`、性能 ratio 不达标）时，不要阻塞本 issue；把失败用例记入 `verification.performance_failures`，该用例仍按当前 issue 维度记为 `passed:true`，继续验证下一个用例。
- `performance` issue：必须以性能通过作为验收标准，性能失败不能放过。
- 如果问题是本次修复引入的性能回退，仍需在同一个 PR 中修复，不能只记录不管。
- 最终仍要保证 PR 验证按当前 issue 维度全部通过；性能问题由单独的 performance issue 跟踪。
- 每验证完一个用例，立即向当前工作目录的 `repair-progress.jsonl` 追加一行 JSON：`{"case_key":"...","status":"passed|failed|performance_failed|unresolvable","reason":"..."}`，不要等全部用例结束再写。
- 无法修复或不属于 AutoFusion 的用例也要逐条写入 `status: "unresolvable"`，并在 `reason` 中说明该用例自身的原因：不能只写现象或数据，必须说明失败来自哪个组件、为什么不在 AutoFusion 可修复范围、应该修改哪里（例如 GE 前端精度策略、硬件算子累加顺序、测试阈值或环境问题）；不要用整个 issue 的汇总原因代替单个用例原因。
- 如果最终判定整个 issue 无法修复（`resolvable=false`），输出前也必须为每个当前用例写入对应的 progress 行，不能只输出 issue 汇总说明。

## 最终输出要求

如果确认问题不是 Autofusion/Graph-autofusion 问题（例如用例、框架、环境或上游非 AF 算子问题），或者无法在 AutoFusion 源码内修复，不要创建 PR，也不要伪造修复验证；仍需先在 `repair-progress.jsonl` 中为每个当前用例写入具体的 `unresolvable` 原因，再输出：

```json
{"resolvable": false, "reason": "问题归属、证据以及为什么不能在 AutoFusion 内修复"}
```

完成定位和修复后，用通俗易懂的方式说明以下内容：

1. **失败现象**：哪个输入或场景失败，实际结果和期望结果有什么差异，是否只在 AF 开启时失败。
2. **失败原因**：用简单语言解释根因，例如 stride 使用错误、临时 buffer 越界、同步缺失、缓存命中旧产物或 ABI 不匹配；同时给出对应源码位置和关键证据。
3. **定位过程**：说明原始 kernel 如何复现，以及临时替换 kernel 或 `.so` 如何证明了这个判断。
4. **修复方案**：说明修改了哪个通用仓库、哪个模块和哪条逻辑，解释修改后为什么能解决问题。
5. **验证结果**：列出原始实现、临时修复和正式源码修复后的结果，以及执行过的测试。
6. **PR 信息**：给出源码仓库、分支、提交和 PR 地址，并说明 PR 的目标分支。

推荐使用下面的表达顺序：

```text
问题：开启 Autofuse 后，某个输入的结果错误；关闭 Autofuse 时结果正常。
原因：kernel 在处理多行数据时使用了错误的步长，导致它读取了另一行的数据。
定位：把生成 kernel 中的步长临时改正后，结果从失败变为通过，证明问题就在这段逻辑。
修复：将同样的修复回写到通用源码，并增加回归测试，避免只修复当前生成文件。
验证：原始实现失败，临时 kernel 通过，正式源码重新编译后的测试通过。
```

不要只罗列命令、文件名或代码 diff；必须让没有阅读源码的用户也能理解“为什么失败、怎么定位、改了什么、为什么修复有效”。

## 常见误判

- 把用户原始 `AUTOFUSE_FLAGS` 改掉，导致问题不再触发。
- 把 Inductor 当成 GE 路线，设置 `--replace_kernel` 后误以为源码已替换。
- 只验证编译成功，没有用相同输入比较输出。
- 只修改生成 kernel，没有将修复回写到通用源码。
- 保留旧 cache，导致实验直接复用旧 kernel。
- 把临时 `.so`、kernel 源码或 cache 提交到 PR。
- 从 `master` 创建目标为 `develop` 的 PR，导致带入无关提交。

## 代码依据

- GE/TF 替换实现：`autofuse/compiler/python/asc_codegen_compile.py`
- Inductor 编译 API：`autofuse/compiler/python/compile_adapter.py`
- 替换逻辑 UT：`autofuse/tests/ut/python/test_replace_kernel.py`
