---
name: afx-install
version: 1.0.0
description: 安装 AFXX、AutofuseX NPU 客户端、CANN/Inductor/TF 环境和 Agent Skill，并完成登录及环境就绪检查。
---

# AFXX / AutofuseX 安装

开始前先向用户确认：目标 NPU 环境、CANN `set_env.sh`、Inductor/TF Python 路径、平台 endpoint/token、GitCode 用户/fork/目标仓库/token、是否允许自动建 PR。敏感信息写入 600 权限私有文件，不要贴聊天或日志。

## 1. 安装 afxx 并初始化环境

```bash
python3 -m pip install --upgrade afxx       # 离线可用 pip install /path/afxx-*.whl
# 源码：git clone <afxx-repo> && cd afxx && pip install -e ".[test]"
npussh login && npussh list
afxx config init
afxx doctor
afxx env init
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
source <cann>/set_env.sh
npu-smi info

# TF 1.15（路径来自 testdev.json frameworks.TF）
"$TF_PY" -c "import tensorflow as tf; print(tf.__version__)"
test -d "$TF_PLUGIN_DIR"

# Inductor/PyTorch
"$PT_PY" -c "import torch, torch_npu, triton; print(torch.__version__, torch_npu.__version__, triton.__version__)"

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
