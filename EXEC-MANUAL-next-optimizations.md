# 实验手册：780M 训练热路径·下一轮优化（任务 A/B/C/D）

> 交接对象：执行 Agent。本文档自包含，不需要原会话上下文。
> 前置阅读（按序）：本文档 → `HANDOFF-gdn-backward.md`（权威记忆，重点读最后 5 个小节）→
> `EXEC-REPORT-transpose-cache-repeat-back.md` 与 `NIGHT-REPORT-1120-mulmat-tA.md`（已落地优化的全部证据）。
> 任务按 A→B→C→D 顺序执行；A 必做（5 分钟），B/C/D 每个都是独立可交付项，做完一个交一个。
> D 是大线，启动前把 §5 的前置条件核完并在汇报里向用户确认。

---

## 0. 工作区红线（违反任何一条即执行失败）

1. **禁止 `git checkout --` / `git restore` / `git reset --hard`**（历史事故销毁过未提交工作）。
   撤销只用逆向 Edit/Write；改前把目标文件备份到 `C:\MyData\Development\ZCode\gdn-backward-spike\recover\<任务名>\`
   （`.pre` 后缀 + md5 记录）。
2. 改动**加法式**：不重构无关代码，不触碰 LSA 相关行（fork 是用户进行中的 LSA 工作区）。
3. 不修改系统/用户环境变量；只允许单条命令前临时加 env 前缀。
4. **未经用户要求不得 commit/push**。
5. 不读取/复述任何 API key 明文。
6. 长任务后台运行；汇报如实（失败贴原始输出，跳过写明）。
7. 运行 exe 需 winlibs PATH 前缀（见 §1.3）；重建前若链接 Permission denied，先看 §1.4。
8. iGPU 有 TDR 风险（0x119）：避免前台长时间满载压测；驱动重置立即停并汇报。

---

## 1. 环境速查

### 1.1 目录

- fork 根目录：`C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp`
- spike 工具/文档/数据目录：`C:\MyData\Development\ZCode\gdn-backward-spike`
  （模型 `qwen35-08b-f16.gguf`、数据 `toy_one.txt`、LFM2 `models/LFM2.5-230M-F32.gguf` + `toy_lfm.txt` 都在这里，训练命令在此目录运行）
- 备份：`recover/`；本轮报告写到本目录。

### 1.2 权威基线（2026-11-20 实测；动手前先复现，以实测为准）

训练命令（在 spike 目录跑，**不需要任何 env**）：

```bash
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
$L -m qwen35-08b-f16.gguf -f toy_one.txt -c 256 -b 256 -ub 256 \
  --epochs 5 --val-split 0 -lr 0.0001 -t 8 -ngl 99 --lora-r 8 -o out.gguf
```

| 项 | 值 |
|---|---|
| 5ep md5（当前默认配置） | **`3136a02269be43e62d2a5b6fd49aeec6`** |
| 5ep loss（当前默认） | 0.16780 / 0.15815 / 0.14929 / 0.13196 / 0.10950 |
| 5ep md5（`GGML_VK_REPEAT_BACK_PARALLEL=0`，串行归约旧基线） | `bb7b357da6a01ae5b409fdda78f09834` |
| 20ep md5 / loss 终值 | `d16c36504894daa2736c379e29082cd5` / 0.00863（旧串行基线 0.00796-0.00815） |
| 20ep 墙钟 | 优化配置 **0.32 s/epoch** vs 关闭 0.38（−17%，同链同时段对照） |
| LFM2-230M 全参 2ep md5 | `750056fd2a81de2e7cea6ead94a371e0`（OFF/ON 逐位一致） |
| 每个图计算（c=256）稳态构成 | MUL_MAT ~180ms（dx tok_embd 单节点 ~70ms）> OUT_PROD ~120ms > 元素级汤 ~400ms > CONT/REPEAT/SSM/CE ~210ms |

已落地优化（不要重复做，不要破坏）：冻结权重转置缓存（`GGML_CACHE_FROZEN_TRANSPOSES=1` 开，
默认关；预算 `GGML_CACHE_FROZEN_TRANSPOSES_MAX_MB`，实测 1536=全量 149 个无 OOM）；REPEAT_BACK
并行归约（默认开）；OUT_PROD block4+K 展开；tiled transpose；SSM_CONV_BACK workgroup 修复。

> **两条 2026-11-20 晚的更正（实测）**
> - 表里 "5ep loss" 那 5 个数是每个 epoch 的进度行（`toy_one.txt` 在 `-c 256` 下每 epoch 只有
>   **1 个 batch**，所以这 5 个数就是 5 个 epoch 各自的 batch loss），做容差验收时按同口径比。
> - **缓存默认关是有道理的**：warm A/B/A 实测开启后墙钟 −7%~−18%（5 次运行无一次更快），
>   显存峰值 4.24 → 5.15 GiB 远未触顶。**不要把打开它当优化项**。见 §2 状态块与
>   `VERIFY-1120-taskABC-and-ctx-scaling.md` §8.3。
> - **c 档位**：c 必须是 256 的倍数（`llama-context.cpp:425` 的 `GGML_PAD(n_ctx,256)`）。实测**加大 c
>   不提速**：c=256 = 160.8 tok/s vs c=512 = 151.3 tok/s（−6%），c=768 OOM。**默认 c=256 就是最快的**。

### 1.3 构建与运行

```bash
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
cd /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp
ninja -C build-vk bin/llama-finetune.exe bin/test-backend-ops.exe   # 只链这两个目标！
```

- 若 shader-gen 报 0xc0000139：把 winlibs 的 `libstdc++-6.dll`/`libgcc_s_seh-1.dll`/`libwinpthread-1.dll`
  拷进 `build-vk/Release/`（exe 目录优先搜索）。
- bench 工具编译行（在 spike 目录）：

```bash
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp
g++ -O2 -std=c++17 tools/<tool>.cpp -I$L/ggml/include -I$L/include \
  $L/build-vk/ggml/src/ggml.a $L/build-vk/ggml/src/ggml-cpu.a \
  $L/build-vk/ggml/src/ggml-vulkan/ggml-vulkan.a $L/build-vk/ggml/src/ggml-base.a \
  "C:/VulkanSDK/1.4.363.1/Lib/vulkan-1.lib" -lshlwapi -lws2_32 -lole32 -luuid -o tools/<tool>.exe
```

- 现成工具：`tools/mulmat_steady.exe`（MUL_MAT 稳态计时）、`tools/acc_probe.exe`（f32/f16 acc 对比）、
  `tools/gdn_back_bench.exe` / `tools/gdn_back_probe.exe` / `tools/gdn_real_cmp.exe`（GDN）。

### 1.4 关键环境事实

- **`llama-speculative-simple.exe`（8.6GB 常驻）是用户 LSA 主线的投机解码长跑，不是垃圾进程，
  绝对不要杀**。它造成墙钟噪声（±30%）与链接冲突。
- **因此：只构建目标 exe，绝不全量 `ninja -C build-vk`**（会重链正在运行的 LSA exe）。
- **墙钟不可信时段**：所有性能结论以节点级/计数器证据为准；墙钟对照必须同链同时段连跑。
- perf logger（`GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_NODES=<file>`）**只 dump 前两次 compute 且在
  第 3 次 compute 断言退出（上游既有问题）**——dump 反映的是 cache-miss 的首算，不是稳态。
- 测试套件命令（必须全过）：

```bash
T=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/test-backend-ops.exe
$T test -o CONT -b Vulkan0
$T test -o OUT_PROD -b Vulkan0
$T grad -o REPEAT_BACK -b Vulkan0
GGML_VK_GDN_BACK=1 $T grad -o GATED_DELTA_NET -b Vulkan0    # 23112/23112
```

### 1.5 已踩过的坑（防止重复踩）

- **池张量数据只在图计算内有效**（gallocr 按生命周期复用）——图外读取 CONT 输出会拿到垃圾。
- 绕过图计算的 raw buffer 拷贝（`tensor_copy_async`）与 Vulkan sched 命令流无顺序保证。
- 训练图中 **Vulkan 融合机制触发次数为零**（结构性：`ggml_can_fuse_subgraph_ext` 的 use_count
  约束被反传引用打破；反传相邻 ADD 多为不同张量的梯度累加，边不连通）。
  `GGML_VK_DISABLE_FUSION=1` 对训练无任何影响（已验证）。
- transposed-A：`ggml_mul_mat` 有 `GGML_ASSERT(!ggml_is_transposed(a))`；即使放开，
  `ggml_vk_mul_mat_q_f16` 对非 dim01-连续 f16 src0 会隐式 CPY+GEMM。**除非显存成为瓶颈，不做**。
- dx tok_embd 已排除：split_k（`GGML_VK_FORCE_SPLIT_K` ×1/2/4/8 无改善）、f32-acc 速率
  （`tools/acc_probe.exe` 实测 f32/f16 acc 仅 1.15×）。
- shader 坑：`[[unroll]]` 需 `GL_EXT_control_flow_attributes`；`out` 是关键字；int 显式转换需
  `GL_NV_explicit_typecast`；dispatch elements 传原始维度（wg_denoms 会做除法）。

---

## 2. 任务 A（必做，5 分钟）：缓存预算默认值 1024 → 1536

**背景**：可缓存权重转置全量 1417 MB；默认预算 1024 只装 89/149（token_embd 485MB 已含）。
1536 预算实测：materialized=149、稳态 149/149 命中、无 OOM、5ep md5 与 1024 逐位一致（`3136a022…`）。

**改动**：`ggml/src/ggml.c` 中 `ggml_tcache_read_env()` 的 `size_t max_mb = 1024;` → `1536`
（附注一行：780M 7.93GiB 堆实测无 OOM；该特性默认关闭，且实测墙钟为负收益——见下方状态块）。

> **状态（2026-11-20 已由执行 Agent 完成，复核通过；晚些追加一条负结果）**：默认值已改 1536，5ep md5 `3136a022…`、
> materialized=149 / 稳态 149/149 hits、CONT/OUT_PROD 2/2 通过。
> 另：原代码 `if (v > 0)` 使 `MAX_MB=0` **不禁用**（手册此条指令当时无效），已修为 `v >= 0`
> 且 env 非空——现在 `MAX_MB=0` 真的禁用。详见 `VERIFY-1120-taskABC-and-ctx-scaling.md` §2。
> **⚠️ 但缓存本身是负收益**：warm A/B/A 实测开启后墙钟 **−7%~−18%**（c=256 与 c=512、budget 512/1536
> 共 5 次运行，没有一次更快），而显存峰值只从 4.24 涨到 5.15 GiB、远未触顶。所以本任务（A）实际是
> **no-op 调参**（特性默认关闭），保留无害，但**不要打开 `GGML_CACHE_FROZEN_TRANSPOSES=1` 当优化**。
> 见 §8.2/§8.3。

**验收**：
1. 默认（无 env）5ep：md5 == `3136a022…`，stats（`GGML_CACHE_FROZEN_TRANSPOSES_STATS=1`）显示
   materialized=149、稳态 hits=149/build。
2. `test-backend-ops` CONT/OUT_PROD 两个套件通过（与缓存无关，纯回归确认）。
3. 改前备份到 `recover/budget1536/`。

---

## 3. 任务 B（半天-1 天）：dx tok_embd GEMM（k=248320，单节点 ~70ms）白天细查

### 3.1 已知事实（全部实测，勿重复）

- 形状：A = W^T [k=248320, m=1024] f16 **连续**（来自转置缓存），B = grad [k, n=256] f32，
  out [1024, 256] f32，`PREC_F32`。稳态 70-86 ms ≈ 1.86 TFLOP/s。
- 对照：fwd lm_head（m=248320, k=1024, n=256，f16 acc）37 ms ≈ 3.5 TFLOP/s——同 flop 2× 差距。
- 已排除：split_k ×2/4/8（`GGML_VK_FORCE_SPLIT_K`，reduce 开销抵消）；f32-acc 速率（仅 1.15×，
  `tools/acc_probe.exe`）；transposed-A 路线（§1.5）。
- 主要剩余假设：**work 分解**——dx 只有 64 个 tile（m_tiles 16 × n_tiles 4），fwd 有 15520 个；
  每 CU 仅 ~5 条 wave 扛 ~2000+ 次 k 迭代，延迟隐藏不足。但 split_k=2（128 wg）也未改善，
  说明简单加并行度不够，需要看 shader 内部。

### 3.2 实验清单（按序，每个独立可回退）

设备信息：`matrix cores: KHR_coopmat`（**非 coopmat2**——cm2 shader `mul_mm_cm2.comp` 不在此设备
路径上；KHR 路径的 matmul shader 是模板生成的 `matmul_*` 家族）。

1. **tile 变体强制**：读 `ggml_vk_guess_matmul_pipeline_map`（ggml-vulkan.cpp）与
   `ggml_vk_get_mul_mat_mat_pipeline_map`——mmp_map 里同一 (f16,f32,acc) 有多个 BM/BN/BK 变体，
   host 按 ne01/ne11 挑。加一个 `GGML_VK_FORCE_MM_TILE=<idx>` 调试开关，用
   `tools/mulmat_steady.exe vk 20` 扫全部变体（关注 dx tok_embd 行）。**若某变体 <45ms → 找到赢面**。
2. **scalar 路线探针**：查设备探测处的 env（`GGML_VK_DISABLE_COOPMAT*` 类，grep 确认名字），
   关掉 coopmat 走 scalar matmul shader 计时——大概率更慢，但能定位"coopmat 在超大 K 的退化"。
3. **KHR matmul shader 的 k-loop 结构审查**（白天人读）：BK 取值、每迭代 coopMatLoad 次数、
   寄存器压力；对照 fwd 方向（k=1024）为何能 3.5 TFLOP/s。产出：一段分析 + 若发现可调参数则实验。
4. **手工两段 k GEMM+ADD**（期望值低，放最后）：`ggml.c` 的 `mm_via_transposed_weight` 分支对
   k≥65536 拆两个 mul_mat + add（env 门控）。注意 split_k=2 已隐式测过等效物（无改善）——只有当
   实验 1/3 发现 reduce 或调度层面的具体原因时才做。

**验收**：
- 任何 shader/host 改动：5ep md5 必须仍 == `3136a022…`（不改求和顺序的前提下）；
  若改了顺序，按容差规则验收（5ep loss 最大 |Δ| ≤ 0.002 且单调下降，记新 md5 基线，附
  `GGML_VK_REPEAT_BACK_PARALLEL=0` 对照）。
- perf 收获以 `tools/mulmat_steady.exe` 稳态数据为准（LSA 进程干扰下墙钟无效）。
- 负结果也要完整记录（对照表 + 已排除清单），进 HANDOFF。

---

## 4. 任务 C（1-2 天）：fused CE → 放行 c=512

> **状态（2026-11-20 复核后重定，晚些再次更正）：本任务的原始目标作废。**
> 详见 `VERIFY-1120-taskABC-and-ctx-scaling.md` §4/§6/**§8**。摘要：
> - c=512 **已能直接跑**（无需任何代码改动）——但~~实测 +17.3% tok/s~~ **这条已撤回**：
>   同机同链 warm A/B/A 重测（5 ep × 2 次）c=256 = 160.8 tok/s、c=512 = 151.3 tok/s，
>   **c=512 慢 ~6%**，还多占 ~2 GiB 显存。所以**不要为了吞吐去改 c**，保持 `-c 256 -b 256 -ub 256`。
>   先前 "+17.3%" 是跨时段测出来的（c=256 那条跑在机器慢 20% 的时段）。
> - 内存墙在**上一档**：c=768 以 `ErrorOutOfDeviceMemory` 失败，失败分配
>   `762,839,040 B = n_vocab(248320) × 768 × 4` = **labels 副本**（`ggml-opt.cpp:405`
>   `labels = ggml_dup_tensor(outputs)`）。c=640/704/896 非法，但真实规则是 **c 必须是 256 的倍数**
>   （`llama-context.cpp:425` 把 n_ctx `GGML_PAD` 到 256 的倍数，再拿它做整除断言），
>   不是"n_ctx_train 的因子"——上一版写法是错的。
> - 因此 fused CE 的唯一价值是**能力**（能训 768 长度的序列），**对吞吐零收益**；改动量实际是
>   **半天-1 天**（两个 CE shader 各 2-3 行 + host 分支，数学逐位等价），不是 8 文件全栈重写。
> - 手册给执行 Agent 的建议：**不启动**。只有用户明确提出"需要 768 长度序列整段训练"才做。

### 4.1 背景与收益（原始分析，已被上面推翻，保留作考古）

- c=512 训练在 780M（7.93GiB DeviceLocal 堆）反向图分配 OOM，直接原因之一是 **one-hot labels
  物化 3×n_ctx×vocab×4B**（c=512 → 3×512×248320×4 ≈ **1.5 GB**）。
- 放行 c=512 的收益：所有 GEMM 的 n 从 256 → 512，tile 数翻倍——小 GEMM 的 ~1.6 TFLOP/s 天花板
  直接改善；每 compute 吞吐翻倍。这是 780M 训练吞吐的下一个大杠杆。
- 现状代码：
  - labels 构造：`src/llama-context.cpp` ≈4240-4250（`ggml_set_zero(labels)` + 逐 token
    `ggml_backend_tensor_set` 的 one-hot 循环）；labels 来自 `ggml_opt_labels`（ggml-opt.cpp）。
  - CE op：`GGML_OP_CROSS_ENTROPY_LOSS` / `_BACK`（ggml.c 构造、ggml-cpu ops.cpp kernel、
    vulkan 侧有 pipeline）。

### 4.2 设计（推荐：稀疏标签 CE，双实现保逐位对拍）

1. **新 op**（加法式）：`GGML_OP_CROSS_ENTROPY_LOSS_SPARSE`（或给现有 CE 加 src2=i32 索引张量的
   变体）：输入 logits [vocab, n_ubatch] + labels i32 [n_ubatch]，输出标量 loss；
   back 输出 dlogits [vocab, n_ubatch]（softmax(g) - onehot，只有 label 行非零——可只写非零行？不行，
   dlogits 全量参与下游 mul_mat，但**可以只物化非零行 + 让 lm_head dx 用特例**——先做全量版本，
   内存收益先拿 1/3，再做行稀疏版）。
   - 分阶段：**阶段 1** 只免 one-hot 物化（labels 直接用 i32 索引，省 n_ctx×vocab×4B ≈ 508MB@c512）；
     **阶段 2**（可选）dlogits 行稀疏 + 下游适配。阶段 1 就足以把 c=512 的 CE 栈压下去大半。
2. **数学对拍**：sparse 版与 one-hot 版在同一 logits 下 loss/dlogits **逐位一致**（CE 的求和顺序
   保持不变）——这是硬门禁，做不到逐位就说明实现有偏差。
3. **接线**：`ggml_opt_labels` 的消费端在 llama-context 训练路径；加 env/参数
   `--sparse-ce`（finetune 示例层），默认关。
4. **c=512 放行验证**：`5×toy` 数据（`tokens ≥ n_ctx + n_ctx/2`，用 `toy_train.txt` 或 5×toy），
   c=b=ub=512，缓存设 `MAX_MB=0`（显存优先），跑 2ep：不 OOM、loss 下降、`n_batch/n_ubatch=1`。
   同时对照 c=256 吞吐（tok/s）。

**验收**：
1. c=256 sparse vs one-hot：2ep loss 轨迹逐位一致 + 适配器 md5 一致。
2. c=512：2ep 不 OOM、正常保存、loss 下降；记录 tok/s vs c=256。
3. 全套件回归（§1.3）；CPU 与 Vulkan 的 CE sparse 都要过 grad 对拍（`grad -o CROSS_ENTROPY`）。
4. 改前备份相关文件到 `recover/fused-ce/`。

---

## 5. 任务 D（2-4 天，启动前向用户确认）：fused GDN lane 并行大线

> **状态（2026-11-20 复核）：手册作者建议不启动。** 算术天花板不对——即使 grads kernel 从
> 746 ms/层 压到 100 ms/层（10×，非常乐观），18 层仍需 1.8 s，而 chunked 默认路径整个 compute
> 才 ~2.4 s；而它想吃的"元素级汤"（~400 ms/compute）并不只属于 GDN 链。
> 若仍要推进，只做 §5.2 的 **P6.4 state-cache 对拍**（半天、纯诊断、不写新 kernel）先把正确性结掉。

### 5.1 现状

- 融合前向 + 融合反向已实现且数值正确（VK vs CPU ≤1e-6；grad 套件 23112/23112），但反向 4-kernel
  行并行实现 **873 ms/层**（CPU 单线程 215 ms）——fused 路径 e2e 38 s vs chunked 默认 ~2.4 s。
  默认路径保持 chunked（`LLAMA_TRAIN_FUSED_GDN=1` + `GGML_VK_GDN_BACK=1` 才启用）。
- 逐 kernel 归因：states 62-64ms / dscan 83ms / **grads 746ms（85%）**——一行一个 invocation
  （local_size 1，780M wave64 → 63/64 空转）+ grads 内层按列访问状态矩阵（stride 512B，32× 放大）。

### 5.2 前置条件（启动前必须核完）

1. **state-cache 语义对拍（开放问题，HANDOFF P6.4）**：fused 前向与 chunked 前向首 loss 只差
   0.06%（0.16672 vs 0.16780）但一步后分开（0.1125 vs 0.1566）——疑似跨 batch/epoch 的状态缓存
   语义不同。方法：`LLAMA_TRAIN_FUSED_GDN=1 GGML_DUMP_GDN_DIR=<dir>` dump 真实训练输入 +
   `tools/gdn_real_cmp.exe` 重放，逐 batch 对拍 GDN 输出/状态；找到分叉的确切位置。
   **这个对拍不通过，fused 路径不能转正**。
2. 用户确认投入（2-4 天）。

### 5.3 实现方向（有成熟参照）

- 照 `gated_delta_net.comp`（前向，已是 LANES_PER_COLUMN=32 + subgroup 归约的成熟实现）的模式重写
  4 个反向 kernel：workgroup=(head,seq)，lane 持 i 维 4 元素，ddelta/dq/dk 用 subgroup/shmem 归约，
  j 顺序循环。grads kernel 的列访问改为行访问（转置状态切片布局或改索引）。
- bench 入口：`tools/gdn_back_bench.exe vk 128 16 16 256 1 1`（对照 873 ms/层）；
  正确性：`tools/gdn_back_probe.exe`（非均匀 grad 长期回归门）+ `gdn_real_cmp`（真实输入重放，
  CPU vs VK ≤1e-6）。
- 目标：873 → 50-100 ms/层；然后 fused e2e 对比 chunked（目标 fused < chunked），全绿后才谈默认切换。

**验收**：
1. `tools/gdn_back_bench.exe vk 128 16 16 256 1 1`：合计 ≤100 ms/层。
2. grad 套件 23112/23112（GGML_VK_GDN_BACK=1）+ 探针 ≤1e-6。
3. e2e fused 2ep loss 与 CPU 回退对齐（≤0.0003 差，浮点顺序级）。
4. state-cache 对拍结论写入 HANDOFF（这是 P6.4 遗留开放问题）。
5. 默认路径（chunked）全程零改动，md5 `3136a022…` 不变。

---

## 6. 排除清单（不要做，都有实验证据）

- transposed-A mul_mat / strided coopmat（转置已摊销，只剩 1GB 内存收益，GEMM shader 高危）。
- 训练图融合扩展（结构性失效，逐对上限 10-20ms，dispatch 引擎级大改）。
- REPEAT_BACK 残余 / SSM_CONV_BACK / CONT 激活（启动开销主导，已到顶）。
- `-ot` 把 token_embd GET_ROWS 上 GPU（0x119 已知组合）。
- 杀 `llama-speculative-simple.exe` / 全量 ninja。

## 7. 汇报格式

每完成一个任务，在 `gdn-backward-spike/` 下更新/新建报告（沿用 `EXEC-REPORT-*.md` /
`NIGHT-REPORT-*.md` 风格）+ HANDOFF 追加小节，包含：改动文件清单、验收证据（md5/套件/节点级数据）、
新基线（如有）、负结果与排除清单、备份位置。最终向用户汇报：做了什么、收益（节点级）、
遗留风险、未提交状态。

遇到与本文档不符的代码现实（行号漂移按符号重定位；训练循环结构变化；设备能力不同），
**先停下来在汇报里说明，不要强行硬改**。
