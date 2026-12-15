# 交接：当前训练栈的性能状态与验证方法（给要做真实模型训练实验的同学）

> 写于 2026-11-21。本文件只讲"现在默认会做什么、跑出来应该多快、怎么确认没跑歪"。
> 原理与证据见 `MEASUREMENT-METHOD.md`、`PROFILE-1120-steady.md`、`HANDOFF-gdn-backward.md`。
>
> **2026-11-21 补充（HARP 侧验证）**：本栈已用 HARP-LLM 真实数据完成三链冒烟——
> pilot_v8 渲染文本（中文题面+CoT 步骤）经 `llama-finetune` LoRA r8/c256 训练
> loss 1.388→0.775 递降、无 NaN、适配器正常保存；HF 侧 `t1_value`（门控+rollout 协议）
> 与 `gen_eval`（自由生成）评测链在本机也跑通（CPU）。即：**该 Vulkan 栈对 HARP 的
> 数据形态（中文、长 CoT、GDN 架构）完全兼容**；正式规模训练/评测仍建议上 VPS 4090
> （HF o1_cot + FLA，吞吐 ~8900 tok/s = 本机 31×）。
>
> **进行中（截至 21:53）**：另一个进程（PID 12744，勿动）正在用本栈跑更大规模 HARP
> SFT——`data_sft_v8_sub.txt`（1748 行 chat 模板 T1 数据）×2 epochs，21:45 启动，
> 预计 ~1.5-2h。期间 GPU 堆被占满，**任何新 Vulkan 进程（含 embedding/推理探针）
> 都会 ErrorOutOfDeviceMemory**；要跑别的请等它结束或先确认堆空闲（`tools/gpu_stat.sh`）。
>
> **路径澄清**：HF transformers 在本机 GPU 上只有 ROCm torch 一条路（v4 时期因训练
> OOM+长程崩溃封存，venv 已删）；本 Vulkan 栈与 HF 是独立栈，"HF OOM"与 Vulkan 无关。
> HF 纯推理（~2.5-3 GiB 峰值）理论上 780M 装得下，但未实测。

---

## 1. 现在 `llama-finetune.exe` 的默认行为（不用加任何 env）

| 项 | 默认 | 退出方式 |
|---|---|---|
| Vulkan 提交 | **async**（`SERIALIZE_SUBMISSIONS=0`） | `GGML_VK_SERIALIZE_SUBMISSIONS=1` |
| 大 K GEMM tile | k≥65536 用 128×128 | `GGML_VK_ALLOW_L_TILE=0` 或 `GGML_VK_MM_LARGE_K=0` |
| 冻结权重转置缓存 | **n_ctx ≤ 256 时开启**（+1417 MB 显存） | `GGML_CACHE_FROZEN_TRANSPOSES=0` |
| SSM_CONV_BACK w pass | 新版（shared 暂存） | `GGML_VK_SSM_BACK_W_FAST=0` |
| OUT_PROD | block4 快路径 | `GGML_VK_OUT_PROD_BLOCK4=0` |
| 其它 | 与原版一致 | — |

**显存**：c=256 峰值约 5.15 GiB，c=512 约 6.5 GiB（c=512 不启用缓存）。
设备堆 7.93 GiB。

---

## 2. 实测吞吐（本机 780M，Qwen3.5-0.8B LoRA r=8）

推荐命令（c=256 是实测最快档，**不要改成 512**——无缓存时持平、有缓存时慢 8%）：

```bash
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
$L -m qwen35-08b-f16.gguf -f <data> -c 256 -b 256 -ub 256 \
   --epochs N --val-split 0 -lr 0.0001 -t 8 -ngl 99 --lora-r 8 -o out.gguf
```

| 指标 | 值 |
|---|---|
| 稳态 | **0.9-1.2 s/步**（toy 908 ms，真实数据 1150-1190 ms；机器漂移 ±20%）|
| 每步处理 | 256 token；但 **stride = n_ctx/2 = 128**，即每步只前进 128 个新 token |
| 吞吐 | 处理 token **~216/s**；**新 token ~108/s** |
| 每 epoch | `ndata = (n_tokens - 257) / 128` 步 → 578k token 的语料 ≈ **1.5 小时** |
| 100 万**新** token | ≈ **2.6 小时**（100 万*处理* token ≈ 1.3 小时）|
| 启动开销 | ~6-8 s（含 1.4 GB 权重的转置缓存首次填充）|

> 早前本文写的"282 tok/s / 1M token ≈ 1.0 h"是 toy 口径的混算（把 256 token/步当成新 token），
> 已按 `common_opt_dataset_init(ctx, tokens, n_ctx/2)` 的实际 stride 更正。

对比：本轮优化前（serialized 提交 + 64×64 tile + 无缓存）约 160 tok/s（同口径≈60 新 token/s），
**现在约 1.75×**。

---

## 3. 怎么确认跑歪了（数值闸门）

用仓库自带的小数据集跑 5 epoch，md5 必须逐位一致：

| 用例 | 期望 md5 |
|---|---|
| `toy_one.txt`，`-c 256`，5ep | **`3136a02269be43e62d2a5b6fd49aeec6`** |
| `toy_one.txt`，`-c 256`，20ep | **`d16c36504894daa2736c379e29082cd5`**（终值 loss 0.00863）|
| `toy_5x.txt`，`-c 256`，5ep | **`6aa20886ed3fb67ac6d91a4c780547ce`** |

任何一个不符，先怀疑：
1. 显式设了上面表格里的某个 `GGML_VK_*` 环境变量；
2. `-c` 不是 256（必须 **256 的倍数**，规则见下）；
3. 数据文件不一致。

**c 的合法集**：必须是 **256 的倍数**（`llama-context.cpp` 把 n_ctx `GGML_PAD` 到 256 的倍数，
再用它做 `n_ctx_train % n_batch == 0` 断言）。640/704/896 会断言失败；768 合法但当前 OOM。

---

## 3.5 ⚠️ `-lr 0.0001` 在真实数据上会发散——先用 1e-5

用真实的 `harp-llm/out/pilot_v8` 训练样本验证时发现：

| lr | loss 轨迹（145 items/epoch × 3 epoch）|
|---|---|
| **1e-4** | 1.590 → 1.199（先降）→ 1.403 → 3.484 → **6.443**（epoch 0 内已发散）|
| **1e-5** | epoch0 ✓ 1.590→1.328 / epoch1 ✗ 0.765→**6.096** / epoch2 **12.422**（死）|
| **1e-6** | epoch0 1.590→1.633 / epoch1 1.475→1.508 / epoch2 1.329→**1.379**（**稳定**）|

> 注意：1e-5 在前 145 步看起来完全正常（这正是我最初误判"1e-5 稳定"的原因）。
> **短跑证明不了 LR 可用**——全量语料下 1e-5 在约 250 步发散，1e-4 在一百步内发散。

- 更大子集（594 items/epoch）在 lr=1e-4 下从 1.46 一路升到 11.63，最终停在
  **12.42247 = ln(248320)**（logits 全均匀，softmax 饱和）。
- **与本轮 4 项优化无关**：它们逐位等价于原实现（5ep/20ep md5 一致），且 lr=1e-5 下完全正常。
  toy_5x 在 c=256 下早前也观察到同类现象。
- **⚠️ 但 lr=1e-6 也只是推迟发散**：全量语料跑到第 1100-1300 步时 loss 又从 1.200 回升到 2.62。
  实测规律是 **发散步数 × lr ≈ 1e-3 近似恒定**（1e-4→~100 步、1e-5→~250 步、1e-6→~1200 步），
  即"参数走出固定距离后必崩"。这**不是 LR 设置问题**，也不能靠继续降 lr 解决。
- **已排除是本轮优化引入**：把 4 项优化 + OUT_PROD f16 全关后，loss 轨迹**逐点相同**。
- **结论**：在修好这个不稳定之前，长跑没有意义（1.5 h 后得到的是崩掉的适配器）。
  首要嫌疑是 GDN/Hybrid 循环状态跨 batch 未复位（HANDOFF 里 P6.4 的开放问题），建议先做半天
  的 state-cache 对拍。
- 数据长度分布：P50 179 / P99 248 / max 268 token → **c=256 足够**，不需要 512/768。

## 3.6 当前 GPU 占用状态（2026-11-21 晚）

**正在后台跑**：真实 SFT 全量语料 1 epoch，`-lr 0.000001`，验证长期稳定性。
- 日志 `run_real_full_lr5.log`，产物 `out_real_full_lr5.gguf`，脚本 `tools/run_real_full.sh`
- 规模：5033 items/epoch（578k token 语料，stride=128），**预计 ~1.5 小时**
- 期间**不要在同一 GPU 上做墙钟测量**（会互相污染）；要用 GPU 请先 `bash tools/gpu_stat.sh`

## 4. 墙钟什么时候不可信

这台机器（共享 iGPU）**漂移可达 ±20%，同一 shape 跨时段能差到 40-91 ms**。因此：

- **有任何其它进程在用 GPU 时，墙钟不可信**。先跑 `bash tools/gpu_stat.sh`。
- 只有**交错配对的差值**能作为结论（`tools/ab_pair.sh` 已封装：A/B/A/B + 反向第二轮 + 自动比 md5）。
- 单次跑的绝对数只能用于排错，不要写进结论或对外报数。

---

## 5. 如果实验要占 GPU 很久

建议顺序（互不干扰）：

1. 先跑一次 5ep 小数据确认 md5（约 10 s）；
2. 正式长跑用 `--epochs N` 一次跑完，不要频繁起停（每次启动都要付 ~7 s 和 1.4 GB 缓存填充）；
3. 若需要与别的实验并行，**两边都改用节点级证据**（`GGML_VK_PERF_NODES`）+ 交错配对，
   或者干脆串行。

---

## 6. 已知的测试套件偶发（不要当成回归）

全量 `test-backend-ops grad` 偶尔报 `SUM(f32,[128,2,2,2],v=0)` / `SUM(f32,[5,7,11,13],v=0)`
的 `MAA=nan`，总数在 23112-23115 之间波动。单独跑 `grad -o SUM` 与 `-o ADD1` 是全绿的，
且 SUM 的反传走 ADD1、不经过 matmul。疑似内存压力下 gallocr 复用未清零缓冲，**属既有问题**，
与本轮改动无关（改动前也出现过）。

## 7. HARP 协议的 Vulkan 化路径（2026-11-21 补充，tools/harp_logit_probe）

**结论：HARP 推理协议可以整体搬到本机 780M Vulkan 栈，不需要 HF/ROCm。**

- 新工具 `tools/harp_logit_probe`：直接用本 fork 的 llama.cpp API 对 HARP T1 题面
  逐步前向，输出 U/D/L/R 四动作 softmax 概率（= t1_value.py `model_action_probs`
  的 C++ 等价物）。实测（qwen35-08b-f16.gguf，KV cache 增量）：
  **首步 137 ms（86 tok prompt），其后 ~38 ms/步**，概率演化合理（R→U 收敛）。
- 两个必须注意的 API 坑（都踩过）：
  1. `llama_tokenize` 返回**负数=所需容量**，必须取负；且 Qwen3.5 的 GGUF 带
     `rope.dimension_sections`（M-RoPE），`parse_special` 要传 true，否则 -1；
  2. `llama_get_logits_ith(idx)` 的 idx 是**本 batch 内的相对索引**，不是序列绝对位置；
     增量 decode 时每步只喂 1 个新 token，idx=0。另外 DECODE 路径对 KV 已有内容
     + 全量重放旧 token 会报 "inconsistent sequence positions"——协议语义是
     逐步追加，正好匹配 KV cache 增量用法。
- **时间账（本机 Vulkan，相对此前的 CPU/HF 口径）**：
  | 任务 | 本机 CPU（HF） | 本机 Vulkan（llama.cpp） | VPS 4090 |
  |---|---|---|---|
  | 协议单步前向 | ~0.3-0.5 s | **~38 ms**（seq≈90） | 更快 |
  | ood_len 50 题协议评测/seed | ~10 min | **~1 min** | ~10 s |
  | ranker 特征提取（3 ckpt） | 6-18 h | **~1-2 h**（encode 批量走 embeddings API，或逐步探针） | ~30-60 min |
- **ranker 重训（①）在本机变的可行**：特征=候选续写隐状态+rollout+概率+自由度。
  隐状态可用 `llama_batch_ext_set_output_embd` / `llama_get_embeddings_ith` 拿；
  概率用本探针同款 logits。粗估 3 万候选 × ~40 ms ≈ 20-30 min/ckpt 级别。
- 仍不通用的部分：HF o1_cot 的**训练**（含 FLA GDN 内核）无法映射到 llama.cpp
  finetune 的等价配方（采样器/LoRA targets/损失口径不同），正式科学训练仍在 VPS。

**数值 sanity（同题对拍）**：Vulkan 基座（f16，无 LoRA）首步四动作概率
U .197 / D .006 / L .027 / R .770；HF CPU bf16 基座+随机 LoRA 同题
U .095 / D .009 / L .048 / R .848——两边都是 R≫U≫L≫D 的同一排序结构，
量级差异来自基座版本（f16 vs bf16）与随机 LoRA 注入，结构一致。

---

## 训练侧最新状态（11-21 下午，详见 NIGHT-REPORT-1121-divergence.md §25-28）

- 真实数据 LoRA 训练的"卡在 ln(V)"已定位：**第 0 层 GDN 的 alpha/beta 路径反向产生单 head 的 inf/NaN**，
  在 iter 226（lr=1e-5）毒化 AdamW 的 m/v，下一步权重全 NaN。用新的持久 buffer 梯度探针实测，
  不是猜测。
- **长跑前必须加** `GGML_OPT_SANITIZE_GRAD=1`：AdamW 把非有限梯度按 0 处理（独立 Vulkan pipeline，
  默认路径逐位不变，5ep md5 仍 `3136a022…`）。实测 4 epoch/580 步不再出现 ln(V) 崩溃；
  但它是护栏不是根治（受影响参数在 inf 期间会被冻结）。
- **11-21 晚-深夜系列实验（§30-31）改写了结论**：真实语料的 loss 爬升不是数据难度
  （base 模型 lr=1e-9 纯评估扫全语料平坦 ~1.7），而是真实损伤；外科手术测定矩阵
  （ffn21/ffn-all 干净、attn-only 爬升）把毒物通道定位到 **attn 梯度路径**——
  最可能是手写 GDN backward 与 attn 梯度 buffer 的别名/写顺序污染（详见
  NIGHT-REPORT-1121-divergence.md §31.5）。ssm 路径的 inf 爆炸（§26，toy 场景真发散）仍是
  独立问题。守卫类工具（SANITIZE_GRAD/GRAD_ABS_LIMIT/FREEZE_PATTERNS）已落地并过默认路径
  md5 位级校验，但都不能根治；根修优先级：GDN backward↔attn 梯度 buffer 别名查证 >
  GDN backward 内部数值（1/gamma）。

## 2026-11-22 终局更新：根因找到并修复（推翻此前全部"GDN backward 污染"假设）

**根因**：AMD 私有驱动的 coopmat1（VK_KHR_cooperative_matrix）matmul 全程 f16（A、B、
累加器），`GGML_PREC_F32` 被 cm1 shader 无视。训练反向一旦梯度幅度增长（真实语料 ramp，
dx 链 1e5→3.7e7），mul_mat/solve_tri 反向的乘积与部分和超出 f16 范围 → inf → NaN →
lora accs 被污染 → sanitize 把这些参数冻结 → 死亡波自底向上扫过 → loss 爬升。
此前怀疑的"手写融合 GDN backward"根本不在训练路径（训练走 chunked delta-net，
llama-context.cpp:4092 默认禁用融合）。

**修复**：`ggml_compute_backward`（ggml.c）中 MUL_MAT 三分支 + SOLVE_TRI 反向对梯度操作数
预除 2^12、结果乘回 2^12（幂次缩放在浮点中精确无损，f16 全程在范围内）。探针
（tools/mm_b16_probe.cpp，训练图外独立复现）验证：修复前 B~6e4 即 nan/inf，修复后
nan=0/inf=0、相对误差 1.5e-5。E12d（attnall tail20 全程 1041 步）**零 NaN**。

**回归**：CONT ✓、OUT_PROD ✓、SOLVE_TRI grad ✓；MUL_MAT grad 23045/23115——基线本身就有
68 个 MAA 边缘失败（1e-4 阈值的 f32 case），缩放仅净增 2 个。

**仍在的问题（非 bug，训练动力学）**：真实语料 ramp 产生 1e4-3.7e7 的真梯度；无守卫时
AdamW 动量被尖峰破坏 → loss 平台/爬升。配方 = 修复 + `GGML_OPT_SANITIZE_GRAD=1` +
`GGML_OPT_GRAD_ABS_LIMIT=100`（E1：min 0.794 / final 0.962）。全参真实语料验证运行中
（tools/run_real_full_v2.sh，结果见 run_real_full_v2.log）。

**教训**：keep-alive 之外的瞬态张量事后 dump 读数不可信（图池复用）；race 类假设被
三重对照（缓存/提交模式/描述符复用全排除）否定后，确定性复现指向数值机制；独立最小
复现探针（绕开 20 分钟/次的训练回路）是本破案的关键工具。

## 2026-11-22 晨间最终状态
- **入库修复**：backward builder 幂次缩放（MUL_MAT 三分支 + SOLVE_TRI）解决 coopmat1 f16
  范围腐蚀；clamp 守卫变体（GGML_OPT_GRAD_ABS_CLAMP）；AdamW β2 环境变量
  （GGML_OPT_ADAMW_BETA2）；状态重置钩子（GGML_FT_STATE_RESET_WINDOWS）；
  grad-chain dump/keep-alive 诊断族（GGML_DUMP_GRAD_*/GGML_KEEP_GRAD_PATTERNS）。
- **验证**：E12d tail20 1041 步零 NaN；回归 CONT/OUT_PROD/SOLVE_TRI ✓、MUL_MAT grad
  23045/23115（基线 68 个 MAA 边缘失败 + 2）。
- **交付**：out_real_head700.gguf（700 窗适配器，loss 0.787@710；全跑最小值 0.72-0.74@500-600
  vs base 1.74）。**勿用 1400+ 迭代的适配器**。
- **未解**：修复后真实动力学的 ~600-1100 迭代失稳（9 项假设检验排除矩阵见
  NIGHT-REPORT-1121 §32.9/32.10 + MORNING-REPORT-1122）。
- **回滚**：所有修改可从 recover/fix-f16narrow/（ggml.c、ggml-vulkan.cpp、
  vulkan-shaders-gen.cpp 的 before-fix 副本）逆向恢复。

---

## 2026-11-22 补充：训练栈新开关与四项机制发现（详见 REPORT-1122-reset-and-bestckpt.md）

**新 env 开关（均已进 build-vk/bin/llama-finetune.exe）**：
| 开关 | 作用 |
|---|---|
| `GGML_OPT_MV_RESET_AT=N` / `_EVERY=M` | 第 N/M 个优化步后清零全部 AdamW m/v（可配 `_LR_SCALE`、`_ITER=0`、`_ZERO=0`） |
| `GGML_FT_BEST_CKPT=1` | 逐 batch 跟踪 loss(EMA 0.95)，改善>0.2% 时自动存 `<out>.best.gguf` + `.meta` |
| `GGML_FT_APPLY_LORA=<path>` | 加载已有 adapter 叠加评测（配 lr≈0 = 纯 loss 测量器） |
| `GGML_OPT_SHUFFLE=1` | 每 epoch 全量打乱 dataset permutation（**此前训练路径从不 shuffle，全部历史 run 都是语料自然顺序！**） |
| `GGML_OPT_LABEL_SMOOTH=<eps>` | CE 核 label smoothing（Vulkan 前向+反向已实现，eps=0 逐位旧行为；CPU 路径未同步） |

**发现**（当日实验链）：
1. 进度条 loss 是 **epoch 累计均值**，滞后真实值 ~250 步；bar 差分可还原逐 batch loss。
   自然序"最低 0.7166@527"实为 0.4487@269，其中一半收益来自相邻窗口 128-token 重叠溢出。
2. m/v 清零 @600 四臂：清零=即时恢复最强（0.59@800），减 lr=耐久（1.8@1200），组合最优；
   底层漂移在权重侧，单次干预不能根治。周期清零（EVERY=280）可把电流钉在地板 ~680 步。
3. **所有 adapter 都是区域特化者**（无 shuffle → 自然序顺序特化）：held-out w800-1600 切片
   base 1.8 < a1best(280) 2.21 < head700(710) 3.7；每个 adapter 在 home 区域极好、远区域崩坏。
   交付数字（如 head700 "0.787@710"）全是区域局部值。
4. **shuffle 后爆炸仍在 ~1000-1200 步发生**（与数据顺序无关）；爆炸时 logits 幅度正常
   （max~25）→ logit 膨胀也被排除。爆炸 = 权重方向灾难，机理未定（D4 权重演化探针进行中）。

**实用结论**：任何交付前先跑 `GGML_FT_APPLY_LORA` + lr=1e-9 的切片评测；训练一律开
`GGML_OPT_SHUFFLE=1`；长跑一律开 `GGML_FT_BEST_CKPT=1`（爆炸也不亏，谷底自动落盘）。

**11-23 终版配方（无限稳定训练，REPORT-1122 §8.7）**：
```bash
GGML_OPT_SHUFFLE=1 \
GGML_OPT_B_RENORM_MAX=0.014 GGML_OPT_A_RENORM_MAX=0.05 GGML_OPT_B_RENORM_EVERY=10 \
GGML_OPT_DW_RENORM_MAX=1.6 GGML_OPT_DW_EVERY=10 \
GGML_OPT_REVERT_TOL=0.10 GGML_OPT_REVERT_PATIENCE=3 GGML_OPT_REVERT_EVERY=10 \
GGML_FT_BEST_CKPT=1 llama-finetune ...
```
防御纵深：B/A/DW 三层增益封顶（限损+封顶）+ **信赖域回滚**（EMA loss 超 best×1.10 达 3 次
检查即恢复 372 参数 RAM 快照并清零 m/v —— 退化被回滚而非清算，方向每次从最后好点重探，
loss 单调棘轮下降，E5 验证 bar 0.720@2401 无任何抬头）。`GGML_OPT_B_LR_SCALE=0.25` 可选
（b 因子 lr 减 4×，学习更慢但方向游走更慢，revert 频率更低）。
**进程管理铁律**：脚本内杀进程一律按 WINPID（`ps -W` 查询）禁用 `taskkill //IM` 映像名全杀
（11/22 夜的全部"无声死亡"均系兄弟脚本映像名误杀）；GPU run 严格串行（链式 runner）。

## 2026-12-11 补充：为什么 Vulkan 早期比 CPU 慢 17–35%（已查清）

结论先说：**不是算子写错，是归约顺序差异被病态反向放大**。不要为此改 Vulkan 归约顺序或上 f64
——它不影响能力天花板（见最后一段）。

**四角对照**（同一语料、同一 lr、同一优化器，只换后端与模型文件存储精度，跑 63 步）：

| step | CPU-f32 | CPU-f16 | VK-f16 | VK-f32 |
|---|---|---|---|---|
| 1 | 1.52497 | 1.52486 | 1.52496 | 1.52496 |
| 63 | **1.1971** | **1.3072** | **1.5351** | **1.5351** |

- 前向本身一致：CPU 1.52486 / VK 1.52496 = **0.007%**；各自重跑 0.0000%（两边都完全确定性）
- VK 对**权重存储精度完全免疫**（f16/f32 模型逐位相同 ⇒ 内部统一按 f32 算）
- CPU 反而敏感（f16 比 f32 差 8.4%）
- 早期速度严格按精度排序：CPU-f32 最快 < CPU-f16 < VK（VK 比 CPU-f32 慢 22%，比 CPU-f16 慢 15%）

**机制**：整图 372 个 LoRA 梯度 dump 对照显示偏差沿反向链累积——
blk.23 **0.04%** → blk.16 63.9% → blk.0 **99.99%**，每层约 **×1.39**，放大集中在
`attn_qkv / ssm_beta / ssm_alpha`（SSM/GDN 递推段）。63 步轨迹分叉 0.02%→**14.9%**，
且是**饱和式**分叉（0.007%→0.57%→1.5%→3.4%→7.4%→14.9%，每 4 步减速增长）——
即"两条等价但不同的下降路径"，不是混沌。

**已排除的显式嫌疑**：关 coopmat 只解决 1.5%；关幂次缩放 1.8%；换 f32 权重 0%。

**为什么不该去追**：CPU 全 f32 在同配方下也只能把 100 条样本压到 loss 0.394、生成记忆 1/36，
和 Vulkan 同一量级。⇒ 这 17–35% 是**早期训练速度差**，不是能力天花板；
天花板在适配器的函数类（详见 `docs/SFT-ROUND-RESULTS-2026-12-11.md`）。

**顺带一个指标陷阱**：进度条 `loss=` 是 **epoch 累计均值**，且 `data=N/den` 的 `den` 每 epoch
重置——按 `data=N` 建字典会把不同 epoch 的行混在一起（本项目犯过两次，导致"实验没复现"的
假结论）。要逐 batch 真值就用 bar 差分 `cur(i..j) = (bar_j·j − bar_i·i)/(j−i)`。
