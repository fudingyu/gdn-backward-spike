# AGENTS.md — gdn-backward-spike 项目协作与本地 Git 规范

本文件是对上级 [ZCode/AGENTS.md](../AGENTS.md) 通用纪律的补充，约束 `gdn-backward-spike` 在本地 Git + Google Drive（`ai-sync/`）模式下的代码修改、与 `llama.cpp` 联动、实验记录及在线 Gemini 协作流程。

> **目录边界注意**：本仓库根目录是 `C:\MyData\Development\ZCode\gdn-backward-spike`。
> 同级的 `../gdn-backward-spike-gemini` 是**专供 Google Drive 上传的精简镜像**，不要把开发修改或 Git 操作做在那个镜像目录里。

---

## 1. 继承的通用纪律（不可跳过）

- 仍须严格遵守上级 `../AGENTS.md` 全部条款：
  - **任务账本**：[docs/TASK-LEDGER.md](docs/TASK-LEDGER.md) 只增不删，未完成或被搁置的分支必须在账本留档；
  - **实验编号**：Round / 实验编号一经使用永不复用；
  - **产物管理**：先读 [docs/ARTIFACT-MANAGEMENT.md](docs/ARTIFACT-MANAGEMENT.md)，严禁读取或提交 `.gguf` / `.exe` / `.f32` / `.bin` / 巨型 `.log` 等二进制与原始转储。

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
  - Gemini 补丁合入：`gemini/<topic>`
  - 文档 / 汇报：`docs/<short-desc>`
- **替代手动 `recover/` 备份**：
  - 今后修改本仓库内脚本或源码，直接建分支 + `git commit`，不再靠手动建 `recover/state-xxxx/` 或 `.before-*` / `.pre*` 副本留底；
  - 若在 `llama.cpp` 仓库修改了 C++ / `.comp` 着色器：同步在 `llama.cpp` 的本地分支（如 `gdn-dev` / `fix/*`）提交，在 `docs/TASK-LEDGER.md` 与 `docs/SFT-ROUND-RESULTS-*.md` 中同时记录两边 commit hash。
- **Commit 溯源**：每轮正式实验（`round*.log` / `sng_*.json` / `docs/SFT-ROUND-RESULTS-*.md`）应记录 `git rev-parse --short HEAD`（及 `llama.cpp` commit hash）。
- **收尾提交门禁（每次改完必 commit）**：任何 Agent 修改代码、脚本或文档后、结束交付前，必须：① `git status --short` 核对并**仅暂存自己本轮改动的文件**（禁止盲目 `git add -A` 误带其他会话草稿）；② 做对应语法/回归检查；③ 在当前工作分支执行 `git commit`（未 commit 不算收尾）；④ 若需同步给 Gemini Web，再执行 `tools\sync_gemini_snapshot.ps1`。

---

## 4. 与 Gemini 协作规范（本地 Git + Google Drive `ai-sync/`）

- **交换目录边界**：Google Drive 桌面版同步交换目录固定为 `G:\我的云端硬盘\ai-sync\gdn-backward\{patches,snapshots,reports}\`（Git Bash 下为 `/g/我的云端硬盘/ai-sync/gdn-backward/...`），本地真实代码仓库保持在原硬盘路径，**严禁**将代码仓库放进 Google Drive 同步。
- **发起审查前**：
  1. 确保改动已本地 `git commit`；
  2. 将当前分支名和 commit hash（`git rev-parse --short HEAD`）提供给 Gemini；
  3. 因 Gemini Web 不能直接读取 `.zip`，请运行同步脚本将当前 `HEAD` 的纯净源码树（只含 Git 跟踪文件、不含 `.git`）增量同步到展开目录 `G:\我的云端硬盘\ai-sync\gdn-backward\snapshots\latest\`：
     ```powershell
     powershell -ExecutionPolicy Bypass -File tools\sync_gemini_snapshot.ps1
     ```
     或仅导出增量补丁给 Gemini：`git diff <base>..HEAD > "/g/我的云端硬盘/ai-sync/gdn-backward/patches/diff_$(git rev-parse --short HEAD).patch"`。
- **处理从 Web Gemini 返回的数据**（位于 `G:\我的云端硬盘\ai-sync\gdn-backward\`）：
  1. **`patches\*.patch`（代码/文档补丁）**：
     - 优先使用一键脚本：`powershell -ExecutionPolicy Bypass -File tools\apply_gemini_patch.ps1`（自动校验冲突、切 `gemini/*` 分支、做 `.py`/`.sh` 语法检查并提交；若含 C++/shader 改动请先不加 `-MergeToMain`，待重建 `llama.cpp` 并跑探针/1-epoch 回归后再合并回 `main` 并刷新 `snapshots\latest\`）；
     - 手动操作时：先切新分支（如 `git checkout -b gemini/<topic>`）→ 必须先执行 `git apply --check <patch>`（必要时 `--3way`），**禁止整包覆盖源文件** → 按既有流程构建 `llama.cpp`（如 `build-vk` / `build-cpu`）并跑探针及 1-epoch 回归，全通后再仅暂存补丁改动文件 `git commit` 并合并回 `main`。
  2. **`reports\*.md` 与 `reports\*.gdoc`（设计/审计报告）**：
     - 普通 `.md` 可直接读取，先核对文首 `Based on commit:` 与本地当前 `HEAD` 是否一致，再对照本地真实代码验证；
     - **若遇到 `.gdoc`（如 `xxx.md.gdoc`）**：这是 Web Gemini 误用 Google Docs 生成的网页快捷方式，本地 Agent 无法读取正文。有 `gdrive` CLI 权限时先 `gdrive readonly ls 1lE6TUlneGyfhBgHdaLYqs2gi8OVKjYmA` 查到 ID 再执行 `gdrive readonly export <FILE_ID> "<reports目录>\xxx.md" --format md` 导出后读取；无 `gdrive` 权限时**立刻提示用户**在浏览器点「文件 → 下载 → Markdown (.md)」存回同目录或请 Antigravity 导出，**严禁猜测 `.gdoc` 内容**。
  3. **`reports\SYNC_HISTORY.md` 与 `snapshots\`**：
     - `SYNC_HISTORY.md` 由 `sync_gemini_snapshot.ps1` / `apply_gemini_patch.ps1` 自动追加（只增不删，用于核对提交版本和回滚点）；
     - `snapshots\latest\`（以及旧 Drive 镜像 `../gdn-backward-spike-gemini`）仅作单向镜像，禁止反向拷回本仓库覆盖源文件。
