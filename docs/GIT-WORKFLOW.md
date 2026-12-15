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

> Gemini Web 不支持直接读取 `.zip`，全仓审计请使用展开的纯代码目录 `snapshots\latest\`。

```powershell
# 1) 将当前 HEAD 纯代码树增量同步到 G:\我的云端硬盘\ai-sync\gdn-backward\snapshots\latest\
powershell -ExecutionPolicy Bypass -File tools\sync_gemini_snapshot.ps1
```

```bash
# 2) 仅导出相对基线的增量 .patch（纯文本，Gemini Web 可直接读取）
git diff main...HEAD > "/g/我的云端硬盘/ai-sync/gdn-backward/patches/branch_$(git rev-parse --short HEAD).patch"

# 3) 一键验冲突、打补丁、语法检查并提交（自动从 patches/ 取最新 .patch；含 C++/shader 时先不加 -MergeToMain，待重建验证后再合并）
powershell -ExecutionPolicy Bypass -File tools\apply_gemini_patch.ps1

# 或手动逐步合入 Gemini 放在 patches/ 里的 .patch：
git checkout -b gemini/fixes
git apply --check "/g/我的云端硬盘/ai-sync/gdn-backward/patches/<name>.patch"
git apply "/g/我的云端硬盘/ai-sync/gdn-backward/patches/<name>.patch"
```
