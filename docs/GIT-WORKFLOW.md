# gdn-backward-spike 本地 Git 与协作速查手册

> 配套规范见根目录 [AGENTS.md](../AGENTS.md) 与 [ARTIFACT-MANAGEMENT.md](ARTIFACT-MANAGEMENT.md)。
> 本仓库采用**纯本地 Git + Google Drive `ai-sync/`** 协作模式（不推 GitHub）。

## 1. 日常实验与 Bug 修复工作流

```bash
cd /c/MyData/Development/ZCode/gdn-backward-spike

# 从干净的 main 开分支
git checkout main
git checkout -b exp/round26-topic

# 修改脚本/分析并跑完实验后，检查改动再提交
git status --short
git add night1210/*.py night1210/*.sh night1210/*.json night1210/round*.log docs/ *.md
git commit -m "exp(round26): <summary>"
```

## 2. 与 `llama.cpp` 联动开发约定

`llama.cpp` 源码位于 `C:/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp`：

```bash
# 查看 llama.cpp 当前分支与改动
git -C /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp status --short
git -C /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp rev-parse --short HEAD

# 同步最近修改的 C++/shader diff 作为参考或发给 Gemini
git -C /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp diff > "/g/我的云端硬盘/ai-sync/gdn-backward/patches/llama_cpp_local.patch"
```

## 3. 与在线 Gemini 协作（通过 `G:\我的云端硬盘\ai-sync\gdn-backward\`）

```bash
# 1) 打包当前 HEAD 纯代码与报告给 Gemini（不含大文件与未跟踪临时文件）
git archive -o "/g/我的云端硬盘/ai-sync/gdn-backward/snapshots/code_$(git rev-parse --short HEAD).zip" HEAD

# 2) 仅导出当前实验分支相对 main 的改动
git diff main...HEAD > "/g/我的云端硬盘/ai-sync/gdn-backward/patches/branch_$(git rev-parse --short HEAD).patch"

# 3) 安全验证并应用 Gemini 放在 patches/ 里的 .patch
git checkout -b gemini/fixes
git apply --check "/g/我的云端硬盘/ai-sync/gdn-backward/patches/<name>.patch"
git apply "/g/我的云端硬盘/ai-sync/gdn-backward/patches/<name>.patch"
```
