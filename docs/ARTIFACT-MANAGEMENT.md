# 实验产物管理规范（gdn-backward-spike）

> **目的**：让每次会话不必重新扫描全盘判断"哪个能删"。先读这份文件，按表决策，直接执行删除命令。
> **生成**：2026-12-11 20:05，基于实测（`du -sh .` = **12 GB**）。
> **纪律依据**：`AGENTS.md` §7。删除前必须 `ls` 确认；禁止对未核对的路径直接 `rm -rf`。

## 快速决策表

| 产物类型 | 位置 | 可删? | 前置条件 |
|---|---|---|---|
| 为单次测量临时转出的模型 | `qwen35-08b-f32.gguf` | ✅ **随时可删** | 已验证 3.4 s 可从 f16 重建（`llama-quantize ... F32`） |
| 单步探针 adapter | `night1210/gradcmp/*.gguf` | ✅ 可删 | 对应的 `.log` 必须保留（那是证据） |
| lr=1e-9 评测跑出的 adapter | `out_eval_*.gguf` | ✅ 可删 | 语义就是"零更新产物"，从未被引用 |
| 非 `.best` 的最终 adapter | `out_n1210_*.gguf`（不含 `.best.`） | ⚠️ **分两类** | 见下方 **12-11 夜新增**：`r32slow / digit / prog100 / grid100` 是**没有开 best-ckpt 的终态证据，必须保留**；其余（`memo_prod/memo_r8_nog/memo_wide/memo_x5norv`）可删 |
| 旧训练/评测日志 | 顶层 `*.log`（11-17 ~ 11-23） | ⚠️ **先 grep 报告** | 结论已进 REPORT/HANDOFF 的才可删 |
| 可重编译探针 | `tools/*.exe` | ⚠️ 谨慎 | 源码 `tools/*.cpp` 在，可重编译 |
| **正本基座模型** | `qwen35-08b-f16.gguf` | ❌ **不要删** | 所有实验的输入 |
| **交付/证据 adapter** | 见下方 md5 审计表 | ❌ 不要删 | 报告里的数字靠它们复现 |
| **语料与工具脚本** | `night1210/*.txt/*.py/*.sh` | ❌ 不要删 | 复现与交接的唯一载体 |
| **文档** | 顶层 `*.md`、`docs/` | ❌ 不要删 | 唯一知识载体 |
| **回滚备份** | `recover/` | ❌ 不要删 | 13.8 MB，源码回滚唯一依据 |

## 逐项核查（2026-12-11 实测）

| 路径 | 实测大小 | 结论 | 核查依据 |
|---|---|---|---|
| `qwen35-08b-f32.gguf` | **2880.6 MB** | ✅ 删 | 今天为"精度四角对照"临时转出；`llama-quantize F16→F32` 实测 3.4 s |
| `night1210/gradcmp/*.gguf` | **360.7 MB** | ✅ 删 | 15 个单步探针 adapter；证据是 `.log`（23 个） |
| `out_n1210_*.gguf`（非 best） | **192.3 MB** | ✅ 删 | `memo_prod/cpu_memo/memo_r32/memo_r8_nog/memo_wide/memo_x5norv` 的终态副本，`.best` 已保留 |
| `out_eval_*.gguf` | **192.4 MB** | ✅ 删 | 8 个 `lr=1e-9` 评测产物，ΔW≈0，无信息 |
| 顶层 `*.log` 11-17~11-23 | **1042.4 MB / 435 个** | ⚠️ 先 grep | 结论已在 NIGHT-REPORT-1119/1120/1121、MORNING-REPORT-1122、REPORT-1122 中 |
| `tools/` 内探针 exe | ~938 MB 目录 | ⚠️ 谨慎 | 每个 49 MB；源码在，可重建 |
| `night1210/`（不含 gradcmp） | 212.4 MB | ❌ 保留 | 脚本 + 语料 + 关键 run 日志 |
| `recover/` | 13.8 MB | ❌ 保留 | 源码回滚备份（含 `ggml.c.before-bwdscale-env`） |

**立即可回收（第一档，无争议）：3.54 GB**

## md5 审计（保留物的身份证明）

```
700c070697b1  out_e5_revert_ema.best.gguf      交付物（判別力/生成评测的基准）
3b6f339e2692  out_shuffle_d7.best.gguf         双因子守卫谷底（0.573）
9515cec2e80e  out_shuffle_d.best.gguf          无守卫谷底（0.765）
f68871a6ce75  out_n1210_memo_prod.best.gguf    40 epoch 记忆上限证据（0/36）
17d06436e66c  out_n1210_cpu_memo.best.gguf     CPU 全 f32 记忆证据（1/36）
d43a7be95e78  out_n1210_memo_idx.best.gguf     索引 prompt 对照证据（0/12）
3089412b1f9a  out_n1210_memo_r32.best.gguf     rank32 证据
4abf668fe161  night1210/train80.txt
ec61cd22432f  night1210/holdout20.txt
cccf86e046e3  night1210/indist.txt
4a9ae806f5cf  night1210/ood.txt
d4758078109c  night1210/memo100.txt
2108fea4dd83  night1210/memo100_idx.txt
e2067bcffe7d  night1210/memo100_floor.txt
fbe41a2d0b7f  night1210/nll120_real.txt
```

### 12-11 夜新增（S3i 链，2026-12-11 21:54 收尾）

**保留（终态即证据，这批 run 未开 `GGML_FT_BEST_CKPT`）**

```
9a451ce340c1  out_n1210_r32slow.gguf      rank32@3e-6 平台证据（100.7 MB）
7121f3432c4f  out_n1210_digit.gguf        digit 塌缩证据（25.2 MB）
8fe63270c422  out_n1210_prog100.gguf      prog100 塌缩证据（25.2 MB）
47b4f1a3c9b3  out_n1210_grid100.gguf      grid100 塌缩证据（25.2 MB）
56722419f2c0  night1210/memo100_digit.txt     定种子置换语料（生成器 make_decomp_corpora.py）
586933b8328e  night1210/memo100_prog100.txt
b4eb13f9e141  night1210/memo100_grid100.txt
```

**可删**

```
# 发散终态：证据是 rank64.log 的四条 epoch 曲线（1.0731/1.3600/2.7522/2.7174）
ls -la out_n1210_rank64.gguf && rm -f out_n1210_rank64.gguf        # 201.5 MB
```

### 12-11 夜 tokenizer 审计新增（22:0x–22:5x）

**保留**

```
2edc426685cc  out_n1210_digit_ps.gguf     parse_special 对照组（loss 0.4388 / exact 0/30）
              night1210/{probe_lr0,probe_apply,probe_base2,probe_dbg,digit_ps}.log
              night1210/{gen_digit_ps.jsonl,score_digit_ps.json,nll_digit*.jsonl}
              night1210/_sanity_rand.txt（perplexity 工具核对用的随机答案语料）
              night1210/_patch_parse_special.py / _patch_dsdbg.py（一键 on/off）
              recover/{common.cpp.before-datasetdbg,finetune.cpp.before-parse-special}
```

**可删**（一次性探针 adapter，四个共 100.9 MB，结论已进 §3j 与账本）

```
ls -la out_n1210_probe_*.gguf && rm -f out_n1210_probe_*.gguf
```

**保留的日志**（新证据）：`night1210/{rank64,r32slow,digit,prog100,grid100}.log`、
`night1210/s3i_chain.log`、`night1210/{gen,score,sem}_{r32slow,digit,prog100,grid100}.*`

## 删除命令（分档执行，每档先 ls）

### 第一档：立即可回收 3.54 GB（无需再判断）

```bash
cd /c/MyData/Development/ZCode/gdn-backward-spike

# 1) 临时 f32 基座（3.4 s 可重建）
ls -la qwen35-08b-f32.gguf && rm -f qwen35-08b-f32.gguf

# 2) 单步探针 adapter（证据在 .log 里）
ls night1210/gradcmp/*.gguf | wc -l && rm -f night1210/gradcmp/*.gguf

# 3) 终态副本身（.best 保留）
ls out_n1210_*.gguf | grep -v '\.best\.' && rm -f $(ls out_n1210_*.gguf | grep -v '\.best\.')

# 4) 零更新评测产物
ls out_eval_*.gguf | wc -l && rm -f out_eval_*.gguf
```

### 第二档：旧日志 1.04 GB（先确认无引用）

```bash
# 先看哪些日志被报告引用（输出为空 = 可全删）
grep -ohE '\b[a-zA-Z0-9_./-]+\.log\b' *.md docs/*.md 2>/dev/null | sort -u | head -40

# 只删 11-23 之前、且不在引用清单里的
# （建议逐日确认，例如 11-19 的 194 个 494 MB 全是 P6 期中间态）
find . -maxdepth 1 -name "*.log" -newermt "2026-11-17" ! -newermt "2026-11-24" -print | wc -l
```

### 第三档：可重编译探针 ~300 MB（仅当空间紧张）

```bash
ls -laS tools/*.exe | head -10     # 49 MB/个，源码在 tools/*.cpp
# 确认后：rm -f tools/<具体名字>.exe
```

## 保留清单（不可删，除非报告需求变化）

- 基座：`qwen35-08b-f16.gguf`、`lfm_cpu_c1024.gguf`（P6 期 230M 基座，报告有引用）
- 证据 adapter：见 md5 审计表 7 个
- 语料：`data_sft_v8.txt`（原始语料，3501 条）、`night1210/*.txt`（切分与对照集）
- 脚本：`night1210/*.py`、`night1210/*.sh`、`tools/*.cpp`
- 日志（关键 run）：`night1210/{memo_prod,memo_idx,memo_floor,cpu_memo,m8,m32}.log`、`night1210/gradcmp/*.log`、`night1210/{train80,train80_shuf,memo_r32,memo_wide,memo_x5norv}.log`
- 文档：`REPORT-1122-reset-and-bestckpt.md`、`NIGHT-REPORT-1210.md`、`HANDOFF-real-model-run.md`、`HANDOFF-gdn-backward.md`、`docs/`
- 回滚：`recover/`（含 `ggml.c.before-bwdscale-env`，与当前 `ggml/src/ggml.c` 逐字节一致）

## 反面清单（这些**不要**当成证据）

- `out_eval_*.gguf`：`lr=1e-9` 下训练的 adapter，本质是空更新，其 loss 数字只反映被应用的 adapter
- 任何以 loss 为唯一指标的结论：`NIGHT-REPORT-1210.md` §0.2 已证伪该口径

## 2026-12-14 收口：已执行删除（约 4.0 GB，16 GB → 12 GB）

已删（全部先 `ls` 确认过）：
- `qwen35-08b-f32.gguf`（3020 MB，可由 f16 重建）
- `night1210/gradcmp/*.gguf`（363 MB，15 个单步探针，证据在 `.log`）
- `out_eval_*.gguf`（8 个，lr=1e-9 零更新产物）
- 非 best 终态副本：`out_n1210_{cpu_memo,m32,m8,memo_prod,memo_r32,memo_r8_nog,memo_wide}.gguf`
- 一次性：`out_n1210_rank64.gguf`（发散终态）、`out_n1210_probe_{apply,base2,dbg,lr0}.gguf`、`night1210/_smoke_restore.gguf`

**仍保留（证据）**：`out_al_*.gguf`（约 2.6 GB，Round 5–20 全部读数对应的适配器）、
`out_n1210_{r32slow,digit,digit_ps,prog100,grid100}.gguf`、所有 `*.best`、`night1210/*` 语料与日志、
`recover/`（含 `final-state-1214/` 补丁快照与 5 个原始备份）。

若未来只保留报告、不再复跑：`out_al_*.gguf` 可整体再释放约 2.6 GB（训练确定，但依赖已还原的 7 处补丁，
原版二进制不能逐位复现）。

## 2026-12-15 清理（约 2.6 GB，13 GB → 9.7 GB）

在 Round 25c 训练进行中做的。**未触碰** `night1210/` 正在写的日志与语料、`out_al_*` 证据、
`out_n1210_*` 证据、所有 `*.best`。删前都 `ls` 核对，并按「文件名或其 tag 是否在 `*.md`/`docs/*.md` 出现」排除引用项。

- `night1210/_tmp_*` + `night1210/tmp_*.gguf`：约 291 MB（8 个 24 MB eval 临时适配器 + 3 个 `_tmp*.gguf` + 小 txt）
- `gdn_dump/scratch.bin`：522 MB（11-19 GDN 反向调试 scratch 转储，可由 `GGML_DUMP_GDN_DIR` 重生成；同目录小 bin 保留）
- 顶层旧 `*.log`（11 月，未被文档引用的 411 个）：1022 MB；保留 23 个被文档引用的
- 顶层旧探针/冒烟适配器（11 月，未被文档引用、非 `.best` 的 30 个）：756 MB
  （`out_smoke2..13`、`out_steprobe`、`out_md5*`、`out_nodeprobe2`、`out_probe_attn*`、`out_assay*`、
  `out_fwprobe`、`out_event_probe5`、`out_keeptest`、`out_nographopt`、`out_real_freezessm`）
- 保留不动：`out_al_*`（67 个，3.2 GB）、`out_n1210_*`（13 个，479 MB）、所有 `*.best`、`models/`（1.3 GB）、
  `tools/*.exe`（939 MB，可重编译）、`night1210/`（660 MB，含全部 `al_*.log` 证据）、`recover/`（17 MB）。


## 2026-12-20 收口后清理（已执行，约 68 MB）

项目已收口归档（engine v1.0：`llama.cpp` tag `vk-finetune-v1.0-samples`，`gdn-backward-spike` `4ca6898`）。
本轮只删确定无用的：

- `night1210/pfft/_bundle*.tar.gz(.b64)`、`_s1prog.tar.gz`（7 个上传包，0.2 MB）
- `tmp/`（21 个 build 日志，4.5 MB）、`p0tmp/`（14 个 sync/tab，18 KB）
- 顶层 `llama-server.exe`（67 MB，与 `build-vk/bin/llama-server.exe` md5 相同的副本；脚本只用 build-vk 路径）

**仍可释放（待定，按需选择）**：
- **可重建/无引用（约 2.2 GB）**：`tools/*.exe` 983 MB（19/21 有 cpp 源）；`models/LFM2.5-230M-F32.gguf` 921 MB
  （F16 在，可 `llama-quantize` 重建）；`night1210/gradaudit_vk/` 65 MB（12-12 旧梯度转储）；
  `vk_finetune_pkg/llama-finetune.exe` 58 MB（11-18 旧二进制，不是当前引擎）；7 个无引用一次性适配器 202 MB
  （`lora_r16/lora_chunked_ref/opt3_20ep_a/out_fixC/out_fixD/out_nodeprobe/out_reset_a1`）。
- **证据（约 4.7 GB，建议保留除非确认不再复跑）**：`out_al_*.gguf` 3.75 GB（90 个，Round 5–38 适配器，未入 git）；
  `night1210/al_*.log` 931 MB（102 个，epoch-end loss 来源）；`out_n1210_*.gguf` + `*.best.gguf` 1.13 GB（md5 审计）。

### 12-20 续：可重建/无引用组已删（约 2.2 GB，11 GB → 8.4 GB，用户确认）

- `tools/*.exe` 21 个（983 MB；19 个有 `.cpp` 源，`probe_min2/3` 无源）
- `models/LFM2.5-230M-F32.gguf`（921 MB；`LFM2.5-230M-F16.gguf` 保留，可 `llama-quantize` 重建 F32）
- `night1210/gradaudit_vk/` 的 746 个梯度转储文件（65 MB，12-12 旧）——其中一小段 git 跟踪的纯文本
  `audit_out_al_a2.txt` 已从 git HEAD 还原保留
- `vk_finetune_pkg/llama-finetune.exe`（58 MB，11-18 旧二进制；包内 `RUN.md`/toy 文本与 DLL 保留）
- 7 个无引用一次性适配器（202 MB）：`lora_r16.gguf`、`lora_chunked_ref.gguf`、`opt3_20ep_a.gguf`、
  `out_fixC.gguf`、`out_fixD.gguf`、`out_nodeprobe.gguf`、`out_reset_a1.gguf`

**保留**：`qwen35-08b-f16.gguf`（基座）、`models/LFM2.5-230M-F16.gguf`、`lfm_cpu_c1024.gguf`、
`out_al_*.gguf`（3.75 GB，证据）、`night1210/al_*.log`（931 MB，证据）、`out_n1210_*.gguf` + `*.best.gguf`（md5 审计）、
`night1210/` 语料/脚本/JSON、`recover/`、`docs/`。
