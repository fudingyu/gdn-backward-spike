# AGENTS.md — gdn-backward-spike 项目协作与本地 Git 规范

本文件是对上级 [ZCode/AGENTS.md](../AGENTS.md) 通用纪律的补充，约束 `gdn-backward-spike` 在 **纯本地 Git + MCP 直连** 模式下的代码修改、与 `llama.cpp` 联动、实验记录与多 Agent 协作流程。

---

## 1. 继承的通用纪律（不可跳过）

- 仍须严格遵守上级 `../AGENTS.md` 全部条款：
  - **任务账本**：[docs/TASK-LEDGER.md](docs/TASK-LEDGER.md) 只增不删，未完成或被搁置的分支必须在账本留档；
  - **实验编号**：Round / 实验编号一经使用永不复用；
  - **产物管理**：先读 [docs/ARTIFACT-MANAGEMENT.md](docs/ARTIFACT-MANAGEMENT.md)，严禁读取或提交 `.gguf` / `.exe` / `.f32` / `.bin` / 巨型 `.log` 等二进制与原始转储。
- **安全红线**：严禁读取 `C:\MyData\Development\ZCode\4090D VPS.txt`；严禁把仓库放进 Google Drive 同步。

---

## 2. 双仓库结构与资产边界

本项目实际涉及两个本地目录：
1. **本仓库（`gdn-backward-spike`）**：负责实验脚本与核心语料（`night1210/`）、C++ 探针（`tools/`、根目录 `*.cpp`）、结构化评测结果（`night1210/*.json` / `*.jsonl`）、轮次摘要日志（`night1210/round*.log`）与实验文档（`*.md`、`docs/`）。
2. **`llama.cpp` 源码与编译树**：位于 `C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp`（已有独立 `.git`、`build-vk/`、`build-cpu/`）。

- **严禁提交进本仓库 Git**：
  - `*.gguf` 模型与 LoRA 权重、`*.bin`、`*.f32`、`*.npy`、`*.raw`
  - `*.exe` / `*.dll`、`build-vk/`、`build-cpu/`、`models/`、`gdn_dump/`、`tmp/`、`p0tmp/`
  - 原始长日志（`al_*.log`、`srv_*.log`、`ga_*.log`、顶层 `*.log`）与 `nodes_*.txt` / `tokce_*.txt` / 百万字节语料
  - 历史 `recover/` 备份目录（本地保留不删，Git 已全部排除）
- 提交前必须执行 `git status --short` 与 `git diff --stat`，确认仓库体积保持轻量。

---

## 3. 分支与提交约定（纯本地 Git）

- **仓库性质**：纯本地 Git 仓库（不连 GitHub 远端）。
- **`main` 分支（受保护基线）**：
  - 仅合入已通过回归验证的状态（例如 `llama.cpp` 重建 `rc=0` 且 1-epoch 基准 loss 回归一致）；
  - **禁止**在 `main` 上直接做未经验证的改动。
- **工作分支命名**：
  - 新实验轮次 / 配方：`exp/<round-or-topic>`（例如 `exp/round25-uniq200`）
  - Bug 修复 / 算子改动：`fix/<short-desc>`（例如 `fix/ce-row-weight`）
  - Gemini MCP 修改：`gemini/<topic>`
  - 文档 / 汇报：`docs/<short-desc>`
- **替代手动 `recover/` 备份**：
  - 修改本仓库内脚本或源码直接建分支 + `git commit`，不再靠手动建 `recover/state-xxxx/` 或 `.before-*` / `.pre*` 副本留底；
  - 若在 `llama.cpp` 仓库修改了 C++ / `.comp` 着色器：同步在 `llama.cpp` 的本地分支（如 `gdn-dev` / `fix/*`）提交，在 `docs/TASK-LEDGER.md` 与 `docs/SFT-ROUND-RESULTS-*.md` 中同时记录两边 commit hash。
- **Commit 溯源**：每轮正式实验（`round*.log` / `sng_*.json` / `docs/SFT-ROUND-RESULTS-*.md`）应记录 `git rev-parse --short HEAD`（及 `llama.cpp` commit hash）。
- **收尾提交门禁（每次改完必 commit）**：任何 Agent 修改代码、脚本或文档后、交付前必须：① `git status --short` 核对并**仅暂存自己本轮改动的文件**（禁盲目 `git add -A` 误带其他会话草稿）；② 做对应语法/回归检查；③ 在当前分支执行 `git commit`。

---

## 4. 多端 MCP 直连协作规范（ZCode / Antigravity / Gemini Web）

- Gemini Web 通过本地 `gemini-workspace` MCP（默认工作区 `C:\MyData\Development\ZCode`）直接读写本地仓库，无需再通过 Google Drive 中转 `.patch` 或快照。
- **并发与平台注意**：
  1. 开始修改前先执行 `git status --short` 和 `git branch`，避免覆盖其他会话正在跑的实验日志或草稿；
  2. 多文件修改优先用精确局部编辑，禁止整文件盲目重写；若收到 `.patch` 须先 `git apply --check`（必要时 `--3way`）再合入；
  3. Windows 下 MCP `run_command` 底层为 `cmd.exe`（且 `kill` 不递归杀子进程树），跑训练脚本或语法检查请显式调用 `bash` / `python` / `powershell`（注意不要用 `kill` 去杀训练进程树，且同块 780M iGPU 同一时刻只跑一个 `llama-*` 进程）；
  4. 如改动了 `llama.cpp` C++/shader，务必重建 `build-vk` / `build-cpu` 并跑通探针及 1-epoch 回归后再提交并合回 `main`。
