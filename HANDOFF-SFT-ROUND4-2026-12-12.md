# HANDOFF — SFT 质量线 12-12 暂停点（接手 Agent 从这里开始）

> 接续 `HANDOFF-SFT-QUALITY.md`（那是 12-10 夜的起点）。本文件只写 12-12 上午这一轮新得到的东西。
> 暂停时间 2026-12-12 11:42。**暂停时 GPU 空闲、没有任何链条或 llama 进程在跑、keep-awake 哨兵已清。**
> 总账：`docs/TASK-LEDGER.md`；逐 token 工具与报告生成器在 `night1210/`。

---

## 0. 30 秒上手

```bash
cd /c/MyData/Development/ZCode/gdn-backward-spike
ps -W | grep -E "llama-(finetune|server|perplexity)"      # 必须为空才能开跑（同一 iGPU 两个 llama 进程会双双冻结）
ls night1210/.keepawake_* 2>/dev/null                      # 应为空
python -I night1210/summarize_sng.py                       # 所有服务端评测一张表
```

- 训练：`bash night1210/run_aligned.sh <语料> <epochs> <lr> <tag> [ctx] [rank]`（环境变量 `GUARDS=0`、`TOKCE_EVERY=k`、`TARGETS=…`、`MASK=1`、`EXTRA="<finetune 参数>"`）
- 评测：`bash night1210/eval_adapter.sh <adapter|空串=基座> <语料> <tag> [n] [--ctx]` → `night1210/sng_<tag>.json`
- 后台链条模板：`night1210/run_round4c.sh`（`step` 包装 + keep-awake + 日志），起法见 §5 陷阱 1
- **源码处于补丁态（未还原，接手需要它）**：见 §6，还原只要 6 条命令

---

## 1. 一句话现状

**测量口径修好了，稳定性问题找到了方向（学习率衰减），但"让 LoRA 学会题号→答案映射"这件事到暂停时还没有任何配方做到。**

---

## 2. 已确立的结论（数字全部来自结果文件）

术语：**nats** = 以 e 为底的负对数似然（越低越好）；10 个数字盲猜 = ln10 = **2.303**；两个答案二选一 = ln2 = **0.693**。**单条** = 只给这一条记录（部署条件）；**带上文** = 前面多放一条记录。**干净开头** = 序列第 0 个位置就是对话起点。

### 2.1 交接文档的 2× 账已对平（P0，结案）

训练 loss 与服务端 NLL 差 2× 的真因是**训练/评测上下文错位**，不是 token 数、不是 LoRA 系数：

| 同一适配器（digit_ps）的答案 NLL | nats/条 |
|---|---|
| 训练路径，记录在窗口起点（干净开头） | **9.237** |
| 服务端，同一记录 | 9.228（两路径逐位一致） |
| 训练路径，记录带着上文 | 4.852 |

打包训练里 99% 的记录带着上文，评测 100% 没有。附带修正：`n_tok=4` 的第 4 个 token 是终止符（1.87 nats）；LoRA 施加系数两侧同为 alpha/rank = 2.0。
**做法 = 对齐训练**：每条记录固定 16 token，`-c 32`（需 `LLAMA_CTX_PAD` 开关），样本 = [记录 i | 记录 i+1]。

### 2.2 对齐训练消除了口径错位，但映射不学（a2）

| run（n=100 digit16） | 单条答案 NLL | 逐 token（第1/2/3位） | 终止符 | 带上文 |
|---|---|---|---|---|
| a1：1 ep = 97 步，lr 1e-5 | 6.278 | | | 6.309 |
| **a2：8 ep = 776 步，lr 1e-5，带守卫** | **4.737** | 0.00 / 2.31 / 2.42 | 0.000 | 4.762 |
| 旧打包配方 digit_ps | 12.368 | 5.38 / 3.64 / 3.34 | 1.574 | 6.382 |

格式类 token（首位恒 0、终止符）1 个 epoch 就到 0；**携带映射信息的第 2、3 位全程停在 ln10 = 盲猜**，exact-match 1/100 = 常数基线 1/100。

### 2.3 "悬崖"的真面目：恒定 lr 1e-4 下前向被整体带垮（与批量、target 无关）

守卫关掉后每类 token 的 NLL（n=100，c=32，每 26 步一个样本）：

| 步数 | 题号数字 | 答案数字 | 模板 token | 合计 |
|---|---|---|---|---|
| 26 | 7.40 | 10.81 | 6.05 | 26.06 |
| 52（最低点附近） | 6.23 | 8.85 | 6.82 | 25.91 |
| 78 | 12.97 | 17.91 | **28.04** | 58.97 |
| 130 | 18.77 | 30.20 | **123.90** | 198.60 |
| 182 | 30.59 | 37.55 | **222.45** | 265.03 |
| ≥ 598 | nan | nan | nan | nan |

模板 token 到 222 nats/token（均匀分布也才 12.4）：不是过拟合，是模型功能被打坏。四组对照全部否定"换个 target / 加大批量就好"：

| 恒定 lr 1e-4、无守卫 | 配置 | epoch 末 loss（nats/token） | 服务端单条答案 NLL | 终止符 |
|---|---|---|---|---|
| lr1e4ng_2ep | c=32，全 target，194 步 | 1.373 → 5.607 | 18.199 | 26.571 |
| safe1e4ng_2ep | c=32，去掉门控投影+conv1d，194 步 | 1.862 → 4.969 | 9.899 | 5.064 |
| lr1e4ng_8ep | c=32，全 target，776 步 | … → 8.36 → **nan** | （评测无效） | |
| b16_lr1e4ng_16ep | **c=256 = 16 条/步**，160 步 | 0.555 → **0.477**(第 30 步) → … → **7.135** | （未评） | |

- 去掉门控/卷积 target 只减轻不消除；`n=2` 同样崩（1.98 → … → nan）。
- 批量 16 条/步把最低点提前到第 30 步、压到 0.477，**但同样回升到 7.13**。
- 旁证：崩溃适配器里**所有 12 类有效权重的 `lora_b` 最大值都在 0.031–0.035**，与梯度大小无关（AdamW 每个坐标每步走差不多一步的特征）；a2（带守卫）全部被压在 0.0135–0.0142。

### 2.4 学习率衰减解决稳定性（新发现，n=2 与 n=100 各验证一次）

工具自带按 epoch 的指数衰减：`-lr-min` + `-decay-epochs`（`lr(e)=lr0·0.5^(e·scale)`，`scale=log2(lr0/lr_min)/decay_epochs`）。配方：c=256，lr 1e-4 → 1e-5（3 个 epoch 衰减完），之后 1e-5，共 16 个 epoch = 160 步，全 target，无守卫：

| run | epoch 末 loss | 服务端 单条 | 服务端 带上文 |
|---|---|---|---|
| n2sched_16ep（n=2） | 0.354 → 单调降 → **0.055** | 1.576（0.01/0.59/0.98），终止符 0.832 | 2.489（0.01/0.39/2.09） |
| b16sched_16ep（n=100） | 0.555 → 0.392 → **0.360**（第 8 个 epoch 有 0.402 的小回升后继续降） | **7.065**（1.84/2.44/2.79），终止符 0.824 | 5.598（0.71/2.40/2.49） |

**稳定了、不再崩。** 但两个新问题：

1. **映射仍然没学**：n=100 第 2、3 位 2.44 / 2.79（带上文 2.40 / 2.49）= ln10 盲猜；exact 0/100。
2. **c=256 把训练分布带离部署条件**：样本里只有第 0 条是干净开头（1/16），单条首位 1.84、终止符 0.82，贪心输出 `assistant\nassistantassistant…`（92/100，`stop=limit`），比 a2 的 0.00 / 0.000 差很多。单条 7.07 也比 a2 的 4.74 差。

n=2 的逐位置拆解（`night1210/pos_breakdown.py`，最后 4 个 dump 平均，第 3 位答案 NLL）：位置 0 = **1.33（错）**、位置 1 = 1.10（错，照抄上一条）、位置 2 = 1.28（错）、位置 3–5 = 0.35→0.19、位置 6–15 = 0.42→**0.035**。即学到了"上下文里的交替规律"，没学到"看题号作答"。

### 2.5 其它已确认的事实

- **`ssm_conv1d` 的 LoRA 是惰性死产物**：适配器里它的 `lora_b` 最大值恒为 0.000000、`lora_a` 停在初始化值 0.49877（所有适配器都这样）。原因是 `src/llama-adapter.cpp:549` 的排除判断拿 11 个字符去比 13 个字符的字面量 `"conv1d.weight"`，永远不相等 ⇒ 张量被创建、被保存，但从不进计算图。训练/推理没有因此不一致。
- **交接文档"标准配方"里的 `GGML_OPT_SANITIZE_GRAD` / `GGML_OPT_GRAD_ABS_LIMIT` 在源码树里不存在**，是空操作（`run_aligned.sh` 仍在传，无害）。
- **答案掩码**（`MASK=1`，只对答案算 loss）在 lr 1e-5 下训练路径更差：首位不稳（0.25–5.48），第 2、3 位常高于盲猜（最高 6.65）。服务端评测因终止符 bug 作废，已修（`eval_sng.py` 的 `accept_empty`），**未重评**。
- **`finetune.cpp` 的 parse_special 是真 bug**（训练把 `<|im_start|>` 切成字面片段），本轮全程在补丁开启下跑。
- no-think 前缀不是基座干净开头罚项的主因（基座单条 ~22.8 → 19.85）。
- n=2 在 lr 1e-5 带守卫 776 步："上一条答案→本条答案"学会（带上文第 3 位 0.03），"题号→答案"没学会（单条 0.74）。

---

## 3. 被证伪或已撤回的假设（别再走）

| 假设 | 结局 |
|---|---|
| 2× 账来自 token 数 / LoRA 系数 | 否，是上下文错位（§2.1） |
| 悬崖的元凶是某类 target（门控投影 / `ssm_conv1d`） | 否：去掉只减轻；conv1d 的 LoRA 根本不在图里 |
| 批量太小（2 条/步）是崩溃主因，加大批量即可 | 否：16 条/步同样崩，只是最低点更低更早 |
| "n=2 在 lr 1e-4 第 52–78 步绑对、随后被冲掉" | **已撤回**：依据只是 2 个单样本快照；12 个 dump × 16 位置的拆解显示干净开头从未绑对 |
| n=2 是"纯净正对照" | **有混淆**：上下文里有"照抄/翻转上一条"的捷径，且每步只有 1 条干净开头记录；真正无捷径的是 n=100 |
| 答案掩码能让映射动起来 | 目前看有害 |

---

## 4. 未完成的事（按优先级；前两项是暂停时最该接着做的）

1. **有限差分梯度审计——代码从未端到端跑过。**
   ```bash
   ninja -C /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-cpu llama-finetune   # build-cpu 的二进制是旧的（12-11 15:56）
   python -I night1210/grad_audit.py --adapter out_al_a2.gguf --backend vk  --groups 4
   python -I night1210/grad_audit.py --adapter out_al_a2.gguf --backend cpu --groups 4
   ```
   判据：沿自身梯度扰动 ±t·g，`cos = (L+ − L−)/(2t‖g‖²)`；反向精确 = 1，`rand` 行（同范数随机方向）应 ≈ 0。
   输出 `night1210/gradaudit_<be>/audit_out_al_a2.gguf.txt`。开关名已改为 `LLAMA_TRAIN_INIT_LORA`（在 `src/llama-adapter.cpp`，因为 `llama_adapter_lora` 在 `llama.h` 里是不透明类型，示例程序碰不了）。
2. **把学习率衰减搬到贴近部署条件的批量上**（未测，建议从这两个开始）：
   ```bash
   # c=128：8 条/步，干净开头占 1/8，11 步/epoch → 衰减粒度够细
   env GUARDS=0 TOKCE_EVERY=11 EXTRA="-lr-min 1e-5 -decay-epochs 3" bash night1210/run_aligned.sh night1210/digit16.txt 32 1e-4 sched128_32ep 128
   bash night1210/eval_adapter.sh out_al_sched128_32ep.gguf night1210/digit16.txt sched128_32ep 100 --ctx
   # 同配方跑 n=2
   env GUARDS=0 TOKCE_EVERY=11 EXTRA="-lr-min 1e-5 -decay-epochs 3" bash night1210/run_aligned.sh night1210/ladder_n2.txt 32 1e-4 n2sched128_32ep 128
   ```
   判据：单条第 2、3 位是否低于 2.303；单条首位/终止符是否回到 0.00；`python -I night1210/n2_discrim.py night1210/tokce_<tag>.txt` 看干净开头第 3 位。
   注意 c=32（97 步/epoch）下一个 epoch 全程跑满 lr 1e-4，恒定 lr 时第 78 步就开始回升，所以不要在 c=32 上用 epoch 粒度的衰减。
3. **补三个丢失的评测**（都是纯读数，不改东西）：
   ```bash
   bash night1210/eval_adapter.sh out_al_a2mask_8ep.gguf night1210/digit16.txt a2mask_8ep 100 --ctx
   bash night1210/eval_adapter.sh "" night1210/digit16.txt base 100 --ctx
   bash night1210/probe_ntok_run.sh
   ```
4. **复制对照（从未跑过）**：`copy100.txt`（题47→047，同样的 token 和长度，区别只是"复制题面"而不是"查表"）。
   ```bash
   bash night1210/run_aligned.sh night1210/copy100.txt 8 1e-5 copy100_lr1e5_8ep
   bash night1210/eval_adapter.sh out_al_copy100_lr1e5_8ep.gguf night1210/copy100.txt copy100_lr1e5_8ep 100 --ctx
   ```
   复制也学不会 ⇒ 这个增益下"题面→答案"通路根本建不起来；复制学会而查表不会 ⇒ 差的是"新建电路 vs 弯折已有电路"的代价。
5. **lr 1e-5 到底需不需要守卫**（从没跑过无守卫的 lr 1e-5）：`GUARDS=0 … 8 1e-5 a2ng_8ep` 与 `GUARDS=0 … 8 2e-5 lr2e5ng_8ep`（c=32，776 步）。
6. 候选（都未测）：`-opt sgd`（步长正比于梯度，避开 AdamW 的逐坐标归一）；衰减终点提高到 2e-5 或拉长尾部；更高 rank 配衰减；真实题面语料 `prog100 / grid100 / memo100` 在"对齐 + 衰减"配方下重测；全参微调对照（`night1210/run_full.sh`，CPU，需 `qwen35-08b-f32.gguf`，13.5 GiB）；改 `llama_context::opt_epoch_iter` 做多序列成批（每步多条干净开头序列，不必靠长上下文）。
7. **收尾文档一件没做**：`NIGHT-REPORT-1212.md` 的生成器 `night1210/make_report_1212.py` 还没加 Round 4/4b/4c 的读数（runs 列表与 §3/§4 文案要扩）；`docs/SFT-ROUND-RESULTS-2026-12-12.md` 未写；`HANDOFF-SFT-QUALITY.md` 顶部未加指引；`docs/ARTIFACT-MANAGEMENT.md` 未补新产物 md5；清理未做（`night1210/_tmp_eval_tokce*.gguf`、`out_n1210_rank64.gguf`、`out_n1210_probe_*.gguf`、第一档 3.54 GB——删前逐项 `ls`）。

---

## 5. 口径与陷阱（本轮新增的在前）

1. **不要编辑正在被运行中的链条使用的脚本**（bash 边读边执行，改了会出现假报错）。先停链条外壳再改。
2. **停链条的方法**：先 `kill` 链条的 bash PID（`run_round*.sh` 及其外层 `bash -c`），当前步骤会成为孤儿自己跑完（结果有效）；要连当前步骤一起停，再 kill 子进程，最后**只按 WINPID** 杀 `llama-server`/`llama-finetune`（`ps -W` 第 4 列）；最后 `rm -f night1210/.keepawake_*`。
3. **后台起链条**：`cd <项目> && (bash night1210/run_roundX.sh; echo "exit=$?") > night1210/roundX.wrapper.log 2>&1 &`（上一轮这样起过，可运行）。
4. **`run_aligned.sh` 的 `ctx` 就是批量**：每条记录 16 token，c=32 → 2 条/步，c=256 → 16 条/步；**每个样本只有第 0 条是干净开头**，上下文越长干净开头占比越低（§2.4 的问题 2）。步数/epoch = (总 token − c − 1) / (c/2)。
5. `EXTRA="<参数>"` 按空白切分原样传给 `llama-finetune`（不支持引号）。可用的调度参数：`-lr-min`、`-decay-epochs`、`-opt sgd|adamw`、`-wd`。
6. **n=2 语料的 dump 永远是"位置 0 = 题00，位置 1 = 题01"**（窗口起点都是偶数号记录），不要把前两条当成全部——用 `night1210/pos_breakdown.py <tokce 文件> [末尾几个 dump]` 看 16 个位置。
7. c=256 的 dump 里 `pos=0` 行带 label，c=32 的 dump 里 `pos=0` 是 `label=-1`；两者记录布局相同（题在 pos 3，题号数字 pos 4–5，答案数字 pos 11–13，pos k 的 label = pos k+1 的 token）。
8. 服务端把特殊 token 的文本报成空串：逐字符强制终止符必须 `accept_empty=True`（已修）。整串语法强制可能选中合并 token（`06`），`eval_sng.py` 已改为快路径 + 逐字符回退。
9. 同一 iGPU 不能跑两个 llama 进程；评测脚本有 `trap 'srv_kill' EXIT` 与 30 秒 `busy_wait`。
10. heredoc 里的 `\\n` / `\\r` 会被展开：含反斜杠的补丁一律用编辑工具写文件，不用 heredoc 内联 Python。
11. 改 `ggml-opt.cpp` / `finetune.cpp`（LF）与 `llama-context.cpp` / `common.cpp` / `llama-adapter.cpp`（CRLF）必须保持各自换行符；补丁脚本都断言了换行符。
12. `示例程序` 用不了 `llama_adapter_lora` 的内部字段（`llama.h` 里只有前置声明，会编译失败）——这类开关要放进 `src/`。
13. 进度条 `acc=nan` 是既有显示问题，只看 `loss`。

---

## 6. 源码补丁态（**未还原**，接手的实验需要它；全部默认关闭，不设环境变量零影响）

fork：`C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp`

| 文件 | 补丁 | 作用 | 还原 |
|---|---|---|---|
| `ggml/src/ggml-opt.cpp` | TOKCE + TOKCE_LOSS + GRAD_RAW | 训练图逐 token CE dump；标量 loss；梯度 dump | `python -I night1210/_patch_tokce.py del` + `_patch_gradaudit.py del` |
| `src/llama-adapter.cpp` | `LLAMA_TRAIN_INIT_LORA` | 从已存适配器初始化训练张量（审计用） | `_patch_gradaudit.py del`（同一脚本） |
| `src/llama-context.cpp` | `LLAMA_CTX_PAD` + label<0 跳过 | `-c 32` 不被补到 256；掩码 | `_patch_ctxpad.py del` + `_patch_mask.py del` |
| `common/common.cpp` | `GGML_OPT_MASK_PROMPT` | 答案掩码 | `_patch_mask.py del` |
| `examples/training/finetune.cpp` | `parse_special=true` | 训练/服务 token 流一致 | `_patch_parse_special.py off` |

备份与 md5（`recover/`）：`ggml-opt.cpp.before-tokce` 73c8f7e7e75f ｜ `llama-adapter.cpp.before-gradaudit` e7024fa5f037 ｜ `llama-context.cpp.before-ctxpad` 56e1a55077d0 ｜ `common.cpp.before-datasetdbg` 8ce3cce263a0 ｜ `finetune.cpp.before-parse-special` 0964cbcb385e。
当前：`ggml-opt.cpp` 492c04e6acea ｜ `llama-adapter.cpp` a7d24319466f ｜ `llama-context.cpp` 67f1983c457c ｜ `common.cpp` 6c37ce963345 ｜ `finetune.cpp` f7dfad25d5ed（= `before-gradaudit`，即只剩 parse_special）。

全部实验结束后的还原顺序：上表 5 条 del/off → `ninja -C build-vk llama-finetune` 与 `ninja -C build-cpu llama-finetune`（都要在没有进程占用二进制时做）→ 逐个 `cmp` 上面的备份。`llama-server.exe` 从未重编（11-19 19:55，推理路径未改）。

二进制现状：`build-vk/bin/llama-finetune.exe` = 12-12 11:21（含全部开关）；**`build-cpu/bin/llama-finetune.exe` = 12-11 15:56，是旧的，用前必须重建。**

---

## 7. 产物

语料（`night1210/`，模板每条 16 token）：`digit16.txt` fb43cb58f1d0 ｜ `copy100.txt` 68520754b208 ｜ `ladder_n2.txt` abe0130b4a1c ｜ `ladder_n5.txt` 5da6192c053e ｜ `ladder_n10.txt` 774e38cb0c7a ｜ `ladder_n30.txt` d3658a129cdb ｜ `gradaudit.txt` 54e34b2761a0。

适配器（项目根，各 25.2 MB，`safe1e4ng_2ep` 18.7 MB）：
值得保留 = `out_al_a2.gguf`（基准）、`out_al_a1.gguf`、`out_al_n2_lr1e5_8ep.gguf`、`out_al_n2sched_16ep.gguf`、`out_al_b16sched_16ep.gguf`、`out_al_a2mask_8ep.gguf`（待重评）。
崩溃终态、只作证据 = `out_al_lr1e4_1ep`、`lr1e4ng_1ep`、`lr1e4ng_2ep`、`lr1e4ng_8ep`、`safe1e4ng_2ep`、`n2_lr1e4ng_8ep`、`b16_lr1e4ng_16ep`。

读数文件：`night1210/sng_<tag>.json`（服务端）、`night1210/al_<tag>.log`（训练日志）、`night1210/tokce_<tag>.txt`（逐 token dump）、`night1210/round3.log` / `round4.log` / `round4b.log` / `round4c.log`（链条日志）。
脚本：`run_aligned.sh`、`eval_adapter.sh`、`eval_sng.py`、`srvlib.sh`、`tokce_report.py`、`n2_discrim.py`、`_pos_breakdown.py`、`grad_audit.py`、`make_report_1212.py`、`run_full.sh`、`keepawake.ps1`、`_patch_*.py`。

基座：`qwen35-08b-f16.gguf`（rank 8 / alpha 16 / 施加系数 2.0；204 对 LoRA 张量，其中 18 对 conv1d 惰性）。

---

## 8. 待用户决定（沿用，未变）

- `parse_special=true` 是否设为默认（它是真 bug）。
- 对齐训练（`LLAMA_CTX_PAD`）是否转正；答案掩码（`GGML_OPT_MASK_PROMPT`）目前看有害，不建议转正。
