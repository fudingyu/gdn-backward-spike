# 执行手册：Round 30（`prog` 纯直线基线校准 + 1000 题扩容 vs 逐句状态 Trace 对照）

> 交付给：**ZCode（本地执行 Agent）**
> 关联分析：`docs/ANALYSIS-ROUND30-PROG-GENERALIZATION-2026-12-17.md`
> 配套脚本（已落盘）：`night1210/make_prog1000.py`、`night1210/score_prog_trace.py`
> 前置已就绪：`build-vk` / `build-cpu` 已于 14:50 重建（含 `GGML_OPT_REVERT_ABS_TOL`），1-epoch 回归 `1.86282` 已通过；新版 token-level `eval_sng.py` 已实测通过。

---

## 0. 执行前检查（0 GPU，~2 分钟）

1. **修复 `eval_sng.py:105` 隐藏字符（如存在）**：
   检查 `night1210/eval_sng.py` 第 105 行 `'stop': ['<|im_end|>']` 是否含有零宽空格 `U+200B`，若有则替换为干净的 `'<|im_end|>'`，并跑 `python -I -m py_compile night1210/eval_sng.py`。
2. **锁定基线提交（推荐）**：
   当前工作区有 ~32 个未提交变更；按 `AGENTS.md` §3 检查 `git status --short`，把 Round 28–29 稳定改动（新版 `eval_sng.py`、日志、总账）以及本次新增脚本分门别类 commit，避免后续长跑中断丢状态（**严禁** `git add -A` 带入 `.gguf`/`.bin`/大日志）。
3. **确认 GPU 空闲**：确认无残留 `llama-finetune` / `llama-server` 进程。

---

## 1. Step 0：生成配对语料并校验定长（~10 秒）

```bash
cd /c/MyData/Development/ZCode/gdn-backward-spike
python -I night1210/make_prog1000.py
```

**必须核对的输出闸门**：
- `prog100_unseen_sl.txt`：100 条纯直线未见题（0 条 `重复`、0 条 `若x`，与 `prog100_al.txt` 及 `prog100_unseen.txt` 严格互斥）；记录打印出的 `copy-queried-init baseline`（预期 ~30–40/100）。
- `prog100_unseen_sl_trace.txt`：与 `prog100_unseen_sl.txt` 完全相同的 100 条 prompt，答案为 `[-1,6] [-1,4] [4,4] ; {"value": 4}` 形式。
- `prog1000_sl_al.txt`：1003 条，`RECLEN=96`，总 token `96288`，确认 `MASK=1` 监督占比 ~7.4%。
- `prog1000_sl_trace_al.txt`：1003 条，`RECLEN=128`，总 token `128384`；**若报 `max record len > 128`**，把脚本里 `RECLEN_TRACE` 改为 `160`（对应下步 `CTX=320, CTX_PAD=64`）重跑即可。

---

## 2. Step 1：零训练校准 Round 28 纯直线同分布基线（~3 分钟）

拿已有的 Round 28 适配器在真正同分布的 `prog100_unseen_sl.txt` 上重评一次：

```bash
bash night1210/eval_adapter.sh \
  out_al_prog100_al_96ep_mask_prompt.gguf \
  night1210/prog100_unseen_sl.txt \
  r28_prog100_unseen_sl 100
```

**记录**：exact / 100、constant baseline、answer NLL（新 token-level 口径）、stop types。
这一步直接回答“Round 28 在去掉循环/分支 OOD 后的真实同分布泛化到底是多少”。

---

## 3. Step 2：Round 30a — `prog1000` 纯扩容（Answer-only，~2.8h + 评测 ~6 分钟）

**核心设定**：
- 总步数 `10 ep × 1000 steps/ep = 10,000 steps`（与 Round 28 的 9,600 步同量级）；
- `-decay-epochs 2`（按步数对齐原 16ep = 1,600 步，避免 10ep 内 lr 衰减过慢）；
- `GGML_OPT_REVERT_ABS_TOL=0.002`（按 7.4% 监督占比定标，验证能否消除低 loss 误回滚）。

```bash
# 训练
env GUARDS=1 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 \
    GGML_OPT_REVERT_RESET_T=1 GGML_OPT_REVERT_ABS_TOL=0.002 \
    EXTRA="-lr-min 2e-6 -decay-epochs 2" \
    bash night1210/run_aligned.sh \
    night1210/prog1000_sl_al.txt 10 2e-5 prog1000_sl_10ep_mask_prompt 192

# 评测 1（主判据）：纯直线未见 100 题
bash night1210/eval_adapter.sh \
    out_al_prog1000_sl_10ep_mask_prompt.gguf \
    night1210/prog100_unseen_sl.txt \
    prog1000_sl_10ep_unseen_sl 100

# 评测 2（拟合对照）：训练集前 100 题
bash night1210/eval_adapter.sh \
    out_al_prog1000_sl_10ep_mask_prompt.gguf \
    night1210/prog1000_sl_al.txt \
    prog1000_sl_10ep_train100 100
```

---

## 4. Step 3：Round 30b — 同 1000 题 + 逐句状态快照 Trace（~3.6h + 评测 ~8 分钟）

**核心设定**：
- 与 30a **完全相同的 1000 条训练题面与 100 条测试题面**，唯一变量是答案带 2–4 步状态快照；
- `RECLEN=128, CTX=256, CTX_PAD=128`（若 Step 0 改成了 160，则用 `RECLEN=160, CTX=320, CTX_PAD=64`）；
- `GGML_OPT_REVERT_ABS_TOL=0.005`（按 ~25–30% 监督占比定标）；
- 评测务必传 **`NPRED=64`**，防止 4 步 trace 被默认 32 截断。

```bash
# 训练
env GUARDS=1 TOKCE=0 MASK=1 RECLEN=128 CTX_PAD=128 \
    GGML_OPT_REVERT_RESET_T=1 GGML_OPT_REVERT_ABS_TOL=0.005 \
    EXTRA="-lr-min 2e-6 -decay-epochs 2" \
    bash night1210/run_aligned.sh \
    night1210/prog1000_sl_trace_al.txt 10 2e-5 prog1000_sl_trace_10ep_mask_prompt 256

# 评测 1（主判据）：纯直线未见 100 题（trace 口径）
env NPRED=64 bash night1210/eval_adapter.sh \
    out_al_prog1000_sl_trace_10ep_mask_prompt.gguf \
    night1210/prog100_unseen_sl_trace.txt \
    prog1000_sl_trace_10ep_unseen_sl 100

# 评测 2（拟合对照）：训练集前 100 题
env NPRED=64 bash night1210/eval_adapter.sh \
    out_al_prog1000_sl_trace_10ep_mask_prompt.gguf \
    night1210/prog1000_sl_trace_al.txt \
    prog1000_sl_trace_10ep_train100 100

# 双口径打分（拆出 full_trace_exact vs final_value_exact）
python -I night1210/score_prog_trace.py night1210/sng_prog1000_sl_trace_10ep_unseen_sl.json
python -I night1210/score_prog_trace.py night1210/sng_prog1000_sl_trace_10ep_train100.json
```

> 建议把 Step 1 → Step 2 → Step 3 封装进 `night1210/run_round30.sh`（沿用 `run_round29.sh` 的 `keepawake.ps1` + 哨兵 + `== round30 end` 结构），挂后台一次性跑完（总计约 6.7 小时）。

---

## 5. 验收与分支决策矩阵

跑完后按以下判据汇报结果并决定下一步（均以 `prog100_unseen_sl.txt` 的 `final_value_exact` 为主指标）：

| 观测结果 | 归因 | 下一步建议 |
|---|---|---|
| **30b `final_value_exact` 显著高于 30a（如 ≥70% vs ≤45%）且 `full_trace_exact` 高** | 证实 GDN 静默状态追踪是主瓶颈，显式短 trace 直接打通执行泛化 | 扩展到含 `重复` + `若...则...否则...` 的完整 `prog` + trace（并测长度 OOD：`n_stmt=5..6`, `nv=4`） |
| **30a 与 30b 双双突破 ≥70%** | 数据覆盖本身（100→1000）就是主杠杆，纯直线 2–4 步可在隐状态内学会 | 在更难的 `n_stmt=5..6` / 含循环分支上继续对比 30a vs 30b 的分化点 |
| **30a、30b 均停在 ≤45%（且 train100 也低）** | 10ep（每题 10 次曝光）对 1000 题曝光不足，或 lr 衰减过快 | 续训/拉长到 20ep，或试 **LoRA+（`lr_B = 4×~8× lr_A`）** 提速特征学习 |
| **30a、30b train100 很高（≥80%）但 unseen 仍 ≤45%** | 仍在背题面指纹，需进一步扩题量（2000–3000）或检查错误集中在哪些算子（如负数/跨变量拷贝） | 按 `sng_*.json` 做错误分桶（拷贝 vs 加减、正数 vs 负数、变量改写次数）后再定靶点 |

### 收尾纪律
1. 把 Step 1、30a、30b 的 exact、constant baseline、answer NLL、REVERT 计数（验证 `ABS_TOL` 效果）写入 `docs/TASK-LEDGER.md`；
2. 仅提交脚本、日志摘要（`round30.log`）、结构化结果（`sng_*.json`）与文档更新（严禁提交 `.gguf` 和 `al_*.log`）。
