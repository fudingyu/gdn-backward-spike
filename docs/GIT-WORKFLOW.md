# gdn-backward-spike 本地 Git 速查手册

> 配套规范见根目录 [AGENTS.md](../AGENTS.md) 与 [ARTIFACT-MANAGEMENT.md](ARTIFACT-MANAGEMENT.md)。
> 本仓库采用**纯本地 Git + MCP 直连**模式（不推 GitHub）。

## 1. 日常实验与 Bug 修复工作流

```powershell
cd C:\MyData\Development\ZCode\gdn-backward-spike

# 1) 查看当前分支与工作区状态
git branch
git status --short

# 2) 从 main 开分支修改
git checkout -b exp/round26-topic

# 3) 跑完实验并检查后，仅暂存本次相关文件并提交
git add night1210/*.py night1210/*.sh night1210/*.json night1210/round*.log docs/ *.md
git commit -m "exp(round26): <summary>"

# 4) 验证通过后合回 main
git checkout main
git merge --no-ff exp/round26-topic
```

## 2. 与 `llama.cpp` 联动开发约定

`llama.cpp` 源码位于 `C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp`：

```powershell
# 查看 llama.cpp 当前分支、改动与 commit hash
git -C C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp status --short
git -C C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp rev-parse --short HEAD
```

## 3. 安全回滚与外置补丁校验

```powershell
git restore <file>
git revert <commit_sha>
git revert -m 1 <merge_sha>

# 若偶尔收到 .patch 文件，必须先校验再合入
git apply --check <file.patch>
git apply <file.patch>
```
