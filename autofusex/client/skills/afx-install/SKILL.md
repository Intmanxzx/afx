---
name: afx-install
version: 1.0.0
description: 安装 AFXX、AutofuseX NPU 客户端、CANN/Inductor/TF 环境和 Agent Skill，并完成登录及环境就绪检查。
---

# AFXX / AutofuseX 安装

开始前先向用户确认：平台 endpoint/token、GitCode 用户/fork/目标仓库/token。敏感信息写入 600 权限私有文件，不要贴聊天或日志。目标 NPU 环境、CANN、Inductor、TF 路径均按 afxx 默认/`afxx env init` 处理，是否允许自动建 PR 按默认修复流程启用，均不要向用户确认或自定义。

## 路径规范（严格使用 afxx env init 默认设置）

Inductor、TF、CANN 的安装路径必须严格按 `afxx env init` 的默认设置，不做任何自定义：

- 执行 `afxx config init` 时全部接受默认值：`afxx_root` 使用默认的 `/mnt/workspace/afxx-workspace`，不要修改 `afxx_root`、`cann.install_root` 或其他路径项；
- 执行 `afxx env init` 时严格使用其默认安装位置，不要追加自定义路径参数，也不要把环境指到 `/home/developer/...` 等既有目录；
- 默认路径：
  - Inductor/PyTorch：`/mnt/workspace/afxx-workspace/venv`（Python 基础环境 `/mnt/workspace/afxx-workspace/python`）
  - TF：`/mnt/workspace/afxx-workspace/envs/tf`（Python `/mnt/workspace/afxx-workspace/envs/tf/venv/bin/python`，插件 `/mnt/workspace/afxx-workspace/envs/tf/tfplugin`）
  - CANN：`/mnt/workspace/afxx-workspace/Ascend`（`set_env.sh` / `cann/bin/setenv.bash` 均在该目录下）
- `testdev.json` 中的 `cann_home` / `inductor_python` / `tf_python` 必须与 `afxx env init` 生成的默认路径保持一致；
- 如果机器上已有旧的自定义路径（自定义 `afxx_root`、CANN 或 TF/Inductor 路径），不要继续沿用，应按默认配置重新初始化，避免 `testdev_worker` 找不到 CANN/TF/Inductor。

## 并发配置规范（必须使用默认）

批跑并发参数也必须保持默认，不要自定义 `workers`、`per_device_workers` 或降低内存预算参数：

- `testdev.json` 中确保：`cgroup_reserve_gb = 16`、`task_memory_estimate_gb = 10`；
- 不要通过调小 `cgroup_reserve_gb` / `task_memory_estimate_gb` 或限制 `workers` 来规避内存问题；
- 如果环境并发只有 1，先检查 `~/.local/share/autofusex/testdev/worker.log` 中 `concurrency workers=...` 和 `cgroup memory limit=...`，确认是容器内存上限或配置被改动，再按默认参数恢复并重启 daemon/worker；
- 写入/修改 `testdev.json` 后必须重启 daemon/worker（`afx restart`），否则 worker 仍使用启动时加载的旧配置。

## 1. 安装 afxx 并初始化环境

```bash
python3 -m pip install --upgrade afxx       # 离线可用 pip install /path/afxx-*.whl
# 源码：git clone <afxx-repo> && cd afxx && pip install -e ".[test]"
npussh login && npussh list
afxx config init                             # afxx_root 直接使用默认 /mnt/workspace/afxx-workspace
afxx doctor
afxx env init                                # 所有路径保持默认，不要自定义
```

`env init` 可能沿用旧配置版本，安装后必须更新到最新：

```bash
afxx env update --cann latest --ops
afxx env update --afx latest
afxx env update --torch-npu latest
afxx env update --triton-ascend latest
afxx env check
```

TF 1.15 必须使用独立环境并安装匹配 CANN 的 `npu_bridge`：

```bash
# config: tf_env.enabled=true, tf_env.plugin_whl=<npu_bridge wheel>
# aarch64 还需 tf_env.tensorflow_whl
afxx env update --tf
```

aarch64 上 TF 1.15 使用 `Ren_Jie/TF-1.15-arm-download` Release `v1.15.0` 中的编译包：

```bash
TF_URL=https://gitcode.com/Ren_Jie/TF-1.15-arm-download/releases/download/v1.15.0/tensorflow-1.15.0-cp37-cp37m-linux_aarch64.whl
BRIDGE_URL=https://gitcode.com/Ren_Jie/TF-1.15-arm-download/releases/download/v1.15.0/npu_bridge-1.15.0-py3-none-manylinux2014_aarch64.whl
curl -fL -o /path/tensorflow-1.15.0-cp37-cp37m-linux_aarch64.whl "$TF_URL"
curl -fL -o /path/npu_bridge-1.15.0-py3-none-manylinux2014_aarch64.whl "$BRIDGE_URL"
```

安装前确认兼容关系：

- 架构必须是 aarch64；TensorFlow wheel 为 `cp37-cp37m`，只能用于 Python 3.7
- glibc、libstdc++、HDF5 等运行库需满足该编译包要求；不要在 x86_64 或 Python 3.11 环境使用
- TensorFlow 1.15 对应 `npu_bridge 1.15.0`，`npu_bridge` 还需与 CANN 版本匹配；不要使用 TF 2.x 的 `npu_device-2.6.5`
- 在 `tf_env.tensorflow_whl` / `tf_env.plugin_whl` 指定上述 wheel 后执行：

```bash
afxx env update --tf
```

## 写入 testdev.json（必须执行）

安装/更新完 CANN、Inductor、TF 后，执行以下步骤把默认路径和默认并发参数写入 `~/.local/share/autofusex/testdev.json`（保留 devices 等其他业务配置；删除旧的 `workers` / `per_device_workers` 自定义，恢复默认并发）：

```bash
python3 - <<'PY'
import json
from pathlib import Path

root = Path("/mnt/workspace/afxx-workspace")
home = Path.home() / ".local/share/autofusex"
home.mkdir(parents=True, exist_ok=True)
path = home / "testdev.json"
data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
data.pop("workers", None)
data.pop("per_device_workers", None)
data.update({
    "cann_home": str(root / "Ascend"),
    "inductor_python": str(root / "venv/bin/python"),
    "tf_python": str(root / "envs/tf/venv/bin/python"),
    "tf_plugin": str(root / "envs/tf/tfplugin"),
    "cgroup_reserve_gb": 16,
    "task_memory_estimate_gb": 10,
})
frameworks = data.get("frameworks") if isinstance(data.get("frameworks"), dict) else {}
frameworks["PyTorch"] = {"python": data["inductor_python"]}
frameworks["TF"] = {"python": data["tf_python"], "plugin": data["tf_plugin"]}
data["frameworks"] = frameworks
path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
```

写入后必须重启客户端 daemon/worker 让配置生效：

```bash
afx restart
# 确认新的 testdev_worker 已启动且没有旧进程残留
pgrep -af 'autofusex.client.testdev_worker' || true
grep -E 'concurrency workers|cgroup memory limit' ~/.local/share/autofusex/testdev/worker.log | tail -2
```

## 2. CANNBot 登录与默认模型

不要向用户索要 `vk`。安装后通过授权链接登录：

```bash
afx cannbot login --timeout 600
# 或启动 cannbot TUI 后输入 /login
```

Agent 获取授权 URL 后在用户本地浏览器打开，用户完成授权即可；登录态保存到 NPU 自己的 `~/.cannbot-tui/db/cannbot.db`。

默认模型使用 DeepSeek-V4.1-Flash（`agent.json`）：

```json
{"provider": "cannbot", "model": "cannbot/deepseek-v4.1-flash"}
```

## 3. Skill 与 GitCode

```bash
afxx skills install                  # ~/.agents/skills/；支持 --agent claude-code/opencode
python3 -m pip install 'afxx[mcp]'   # 可选
afxx mcp upgrade --agent codex
```

自动修复需要 GitCode token（目标仓库读写+PR 权限），放在私有文件 `~/.config/autofusex/gitcode.env`（600）：

```bash
export GITCODE_USER=<用户名>
export GITCODE_API_TOKEN=<token>
export GITCODE_FORK_REPO=<用户名>/graph-autofusion
export GITCODE_TARGET_REPO=cann/graph-autofusion
export GITCODE_BASE_BRANCH=develop
```

## 4. 环境就绪检查

不通过视为未安装完成：

```bash
# 客户端与保活
afx --version && afx status
pgrep -af 'npu-keepalive.sh' || true
# /tmp/npu_last_use_time 应在最近 180 秒内更新

# CANN / NPU
source /mnt/workspace/afxx-workspace/Ascend/cann/set_env.sh
npu-smi info

# TF 1.15（路径来自 testdev.json frameworks.TF）
/mnt/workspace/afxx-workspace/envs/tf/venv/bin/python -c "import tensorflow as tf; print(tf.__version__)"
test -d /mnt/workspace/afxx-workspace/envs/tf/tfplugin
# CANN 9.3 的 te_ascbackend 需要 GLIBCXX_3.4.32；TF conda 环境自带的 libstdc++ 可能过旧
grep -aq 'GLIBCXX_3.4.32' /mnt/workspace/afxx-workspace/envs/tf/python/lib/libstdc++.so.6

# Inductor/PyTorch
/mnt/workspace/afxx-workspace/venv/bin/python -c "import torch, torch_npu, triton; print(torch.__version__, torch_npu.__version__, triton.__version__)"

# PCH 缓存与清理进程
pgrep -af 'autofusex.client.pch_cleanup'
test -f /tmp/npu_pch_last_cleanup
readlink -f ~/.cache/torchair_wrapper_pch_cache   # 应位于 /mnt/workspace

# Agent / CANNBot
curl -sS -m 3 http://127.0.0.1:9100/
/home/developer/bin/cannbot-agent.sh models

# Skill
ls ~/.agents/skills/afx-issue-repair/SKILL.md
```

就绪标准：客户端在线且用例执行开启；Agent ready、模型可用；保活和 PCH 清理进程存在且时间戳新鲜；CANN/TF/Inductor 可导入；GitCode token 可用；所需 Skill 已安装。
