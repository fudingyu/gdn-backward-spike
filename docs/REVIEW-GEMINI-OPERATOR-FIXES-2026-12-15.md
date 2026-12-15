# 复核：Gemini 的「gdn-backward-spike-gemini 完整修复说明」（2026-12-15）

输入：`C:\MyData\Development\ZCode\gdn-backward-spike-gemini\GeminiFeedback\gdn_backward_complete_fix_doc.md`
+ `gdn_backward_patched_files.zip`（10 个文件：ops.cpp、ggml-vulkan.cpp、llama-adapter.cpp、ggml-opt.cpp、
finetune.cpp、cross_entropy_loss_back.comp、opt_step_adamw.comp、tools/gdn_back_{bench,probe,sched_probe}.cpp）。

**它基于什么快照**：bundle 里给 Gemini 的源文件是 `recover/state-1214-before-bugfix/`（12-15 01:15，**Bug 1 修复之前**）
和 `recover/guard/`（11-21）等旧快照，不是活的工作树（我们之后又改了 Bug 1、Bug 5、CTX_PAD、TOKEN_WT 等）。

**结论：不能整包覆盖；已摘取 4 处安全小修进活源码（备份 `recover/state-1215-before-gemini-fixes/`），
重建等 Round 25c 队列跑完再做（跑前 1-epoch 回归必须仍是 1.86282）。**

## 为什么不能整包覆盖（4 个回退/冲突）

- **ops.cpp（P0-4）会回退我们的 Bug 1 修复**：Gemini 的公式是 `grad = (sm − lbl)·d`，
  `lbl = row_w·eps/KX + (1−eps)·y`、`row_w = Σy`。eps=0 时它退化为 `sm − y` ⇒ masked 行（y=0）拿回 `+sm` 梯度——正是
  12-15 01:15 我们修掉的 Bug 1。它注释声称“masked 行 receive exact zero gradient”，但它的代码里 `sm` 没有乘 `row_w`，不成立。
  我们现在的写法 `row_w = Σ(ls_uni + ls_one·y)`、`grad = sm·row_w − lbl` 才是加权 label 的精确梯度（S=1 时两者相同）。
  ⇒ **保留我们的，不采纳 P0-4**。（另：它的 CPU 分支只在 `ls_eps>0` 时乘 row_w，同样丢了 eps=0 的保护。）
- **llama-adapter.cpp 少了我们的 Bug 5 保护**（`LLAMA_TRAIN_LORA_SEED=0` 时 rng==0 回退默认常数）——直接用会删掉它。
- **ggml-vulkan.cpp 基于 11-21 旧版**：会回退我们 11-22 的 adamw safe/clamp 变体派发（`safe_g100/g1000/g10000`、`clamp_g*`）等。
- **finetune.cpp（P1-3）会挡死 aligned 配方**：它要求 `-c == -b == -ub` 且为 256 的正整数倍；
  我们的 aligned 训练用 c=32（以及填充语料的 c=192/384，经 `LLAMA_CTX_PAD` 放行）⇒ 会被直接拒。**不采纳**。

## 逐项裁决

| 编号 | 裁决 | 依据 |
|---|---|---|
| P0-1 NaN 被 clamp 成 −limit（CPU+VK） | ✅ **真 bug，已修** | 当前树 ops.cpp 的 clamp 分支和 opt_step_adamw.comp 的 `GRAD_ABS_CLAMP` 分支都先判 `!(|g|<=limit)`（NaN 比较为假→进分支）再 `g00>0?lim:-lim` ⇒ NaN 得 −limit。已改为先 `!isfinite → 0` 再判 `|g|>limit`。只影响 `GGML_OPT_GRAD_ABS_CLAMP=1`（我们默认只开 LIMIT 走 zero，未中招） |
| P0-2 CPU BACK_STATES 写 vsum/delta | ○ 可选，未采纳 | 当前 CPU `back()` 在自己循环里就地重算 vsum/delta，纯 CPU 无问题；仅「CPU back_states + VK back_scan」混跑会读到垃圾（我们不混跑） |
| P0-3 supports_op 校验补齐 | ○ 可选，未采纳 | 当前确实缺 src[3..5] 类型、连续、GQA 整除、uint32 溢出等校验；该 op 默认关闭（GGML_VK_GDN_BACK），风险低。可以后补 |
| P0-4 label smoothing 的 row_w | ❌ 不采纳 | 见上；会回退 Bug 1 |
| P0-5 INIT_LORA F32 校验 + alpha 告警 | ✅ **已摘** | 加 `type==F32` 检查、跳过时告警、alpha 不一致警告 |
| P0-6 gdn_back_alpha 3D dispatch | ○ 可选，未采纳 | 当前 1D dispatch `{n_tokens·H·n_seqs·S_v}`；我们 shape 到不了 65535。改需同时改本地 gdn_back_alpha.comp（它给了片段） |
| P1-2 adamw limit/clamp 用 push constants | ◑ 不采纳（等价） | 现用 6 个编译期变体（100/1000/10000 × safe/clamp，shaders-gen 生成）；在用的 limit=100 等价 |
| P1-3 finetune 256 倍数断言 | ❌ 不采纳 | 会拒 c=32 的 aligned 配方（见上） |
| P1-4 GRAD_ELEMS 探针参数校验 | ✅ **已摘** | 加 `t->data/t->type/ggml_is_contiguous(t)` 检查；改完 ggml-opt.cpp md5 与 Gemini patched 一致 `1d861689d4e8` |
| P2-1 CPU GDN 反向按 head 多线程 | ○ 可选，未采纳 | 改动大；我们训练默认走 chunked 不走 fused back |
| P2-3/P2-4 descriptor-set 计数 / 溢出校验 | ◑ 已是 2/5（正确） | 当前 alpha=2、states=5 已正确（Gemini 的 zip 反而给回 1/1）；溢出校验可选 |
| P2-5 tools 修复（释放 buf / max_fd_err / 退出码） | ○ 可选，未采纳 | 只影响探针工具，不影响训练；要改可照 zip 的 3 个 cpp |
| P1-1/P2-2 缺的 .comp | — | 本地源码里都有（gdn_back_{alpha,states,dscan,grads}.comp） |

## 已应用的 4 处（源文件，备份 `recover/state-1215-before-gemini-fixes/`）

| 文件 | 改动 | md5 改前 → 改后 |
|---|---|---|
| `ggml/src/ggml-cpu/ops.cpp` | P0-1：`!isfinite → 0` 先于 `|g|>limit`（CPU adamw） | 794bf6097458 → **743195131c04** |
| `ggml/src/ggml-vulkan/vulkan-shaders/opt_step_adamw.comp` | P0-1：同上（VK shader，`isnan\|\|isinf → 0`） | 710dde5695b3 → **18393921fe36** |
| `src/llama-adapter.cpp` | P0-5：INIT_LORA 的 F32 类型检查 + alpha 告警 + skip 告警 | ce8e6ef49cb6 → **7335cb2bd01c** |
| `ggml/src/ggml-opt.cpp` | P1-4：GRAD_ELEMS 加 t 的类型/连续性校验 | 649923aba18c → **1d861689d4e8**（与 Gemini patched 一致） |

**未重建**：Round 25c 正在用 `build-vk/bin/llama-finetune.exe`（源改动不影响运行中的二进制）。等队列结束
（`== round25c end`）后重建 build-vk + build-cpu，先跑 1-epoch 回归（必须仍 `epoch-end loss: 1.86282`）。

## 未采纳但可后补的备选（不做不影响当前 SFT 线）

P0-3 supports_op 校验、P0-6 3D dispatch、P0-2 CPU back_states 写 vsum/delta、P2-1 CPU 多线程、P2-5 tools、P2-4 溢出校验。
注：这些全在 fused GDN 反向（`GGML_VK_GDN_BACK=1` 才启用）或探针工具上，默认训练路径不经过。

## 追加：Gemini 4 Neon 的回执（12-15 15:1x）

Neon 确认上述裁决无误，并承认两点：**P0-4 写漏了 `sm * row_w`**（eps=0 且 row_w=0 的 masked 行退化 `+sm`，会回退 Bug 1）；
**P1-3 的 256 倍数硬拦截**是沿用 `vk_finetune_pkg/RUN.md` 的旧约束，不适用现在 `c=32`（`LLAMA_CTX_PAD` 192/384）的 aligned 配方。
快照滞后（`recover/guard/ggml-vulkan.cpp` 停在 11-21、`state-1214-before-bugfix` 缺 Bug 5）与 descriptor-set 2/5 保持原样均确认。
已合入的 4 处（P0-1 CPU+VK、P0-5、P1-4）确认命中。后续按原计划：等 Round 25c 完 → 重建 → 1-epoch 回归 `1.86282`；
P0-2/P0-3/P0-6 等 fused GDN 路径项按需再补。
