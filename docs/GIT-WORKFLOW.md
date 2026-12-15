# gdn-backward-spike Git 与协作速查手册

> 配套规范见根目录 [AGENTS.md](../AGENTS.md) 与 [ARTIFACT-MANAGEMENT.md](ARTIFACT-MANAGEMENT.md)。

## 1. 首次初始化与推上 GitHub Public 仓库

```bash
cd /c/MyData\Development\ZCode\gdn-backward-spike
git init -b main
git status --short                     # 确认 *.gguf / *.exe / *.f32 / al_*.log / models/ / recover/ 均已被忽略
git add .
git commit -m "chore: initial clean experiment & docs import"

# 使用 gh 创建 Public 仓库并推送
gh repo create gdn-backward-spike --public --source=. --remote=origin --push
```

## 2. 日常实验与 Bug 修复工作流

```bash
# 从干净的 main 开分支
git checkout main
git pull --ff-only
git checkout -b exp/round26-topic

# 修改脚本/分析并跑完实验后，检查改动再提交
git status --short
git add night1210/*.py night1210/*.sh night1210/*.json night1210/round*.log docs/ *.md
git commit -m "exp(round26): <summary>"
git push -u origin exp/round26-topic
```

## 3. 与 `llama.cpp` 联动开发约定

`llama.cpp` 源码位于 `C:/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp`：

```bash
# 查看 llama.cpp 当前分支与改动
git -C /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp status --short
git -C /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp rev-parse --short HEAD

# 同步最近修改的 C++/shader diff 作为本仓库参考（如有需要）
git -C /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp diff > /tmp/llama-cpp-local.patch
```

## 4. 与在线 Gemini 协作的导出 / 打补丁命令

```bash
# 1) 打包当前 HEAD 纯代码与报告给 Gemini（不含大文件与未跟踪临时文件）
git archive -o /tmp/gdn-code-$(git rev-parse --short HEAD).zip HEAD

# 2) 仅导出当前实验分支相对 main 的改动
git diff main...HEAD > /tmp/gdn-branch.patch

# 3) 安全验证并应用 Gemini 给出的 .patch
git apply --check /tmp/gemini.patch && git apply /tmp/gemini.patch
```
