# 夜间报告：MUL_MAT 稳态归因 + transposed-A 评估 + 其它优化（2026-11-20 夜）

执行者：ZCode Agent（用户睡眠期间自主执行）。基线承接 `EXEC-REPORT-transpose-cache-repeat-back.md`
（转置缓存 + REPEAT_BACK 并行归约已落地：每 compute 约 −210 ms）。

## 0. 一句话

**20 epoch 同链对照：优化配置墙钟 0.32 vs 0.38 s/epoch（−17%），适配器 md5 逐位一致**——两项已落地
优化的首个干净墙钟证据。**MUL_MAT 的"575 ms"里约 3× 是首次编译/pipeline 选择膨胀**——稳态实测
18 层 dx GEMM 合计 ~36 ms（~1.6 TFLOP/s 正常水平），真正的稳态第一热点是 **dx tok_embd
（k=248320）单节点 ~70 ms（1.86 TFLOP/s，只有 fwd 同 flop 方向 3.5 TFLOP/s 的一半）**；split_k
实验（×1/2/4/8）证明它不是 tile 并行度问题——已记录为已知热点。**transposed-A mul_mat 评估结论：
不值得现在做**（详见 §3：上游 assert 拒绝 naive view；strided coopmat 是高危 GEMM shader 改动，
而转置成本已被缓存摊销到零，剩余收益只有 ~1 GB 内存）。预算 1536 MB 全量缓存实测无 OOM、md5
逐位稳定（推荐值）。

## 1. lsa_stage2_gpu 盘点（用户要求"看看最新改进有没有能用的"）

- **8.6 GB 的 mystery 进程有主了**：是 LSA 主线的 `llama-speculative-simple.exe`（LSA_RELEASE.md
  的构建清单含它；`b4_*.sh`/`b4ppl_*.log` 是 11-17~11-19 的 32k/128k 实验日志）。**它不是垃圾进程，
  不能杀**；它解释了此前所有墙钟噪声和一次链接 Permission denied。
- **夜间构建规则（本次起生效）**：只构建 `bin/llama-finetune.exe bin/test-backend-ops.exe` 两个目标，
  **绝不全量 ninja**——全量会重链 `llama-speculative-simple.exe`，若 LSA 实验正在运行就会链接失败。
- LSA 最近改动（DESIGN_LSA_BATCH.md 方案 B/B'、批量步稀疏读）全部在**推理侧 KV 读**（qwen35.cpp
  稀疏分支、llama-graph.cpp set_input_lsa），与训练热路径正交，无可直接复用的代码；但它确认了
  **本机墙钟永远有干扰，训练优化结论必须用节点级/计数器证据**（本次已执行）。
- `analyze_alloc.py` / `analyze_sched.py`（11-17+）是 LSA 侧的分析脚本，训练侧暂无用。

## 2. MUL_MAT 稳态归因（新工具 `tools/mulmat_steady.exe`）

方法：把训练图 Top MUL_MAT 形状抽出来单独稳态计时（5 warmup + 30 iters），绕开 perf logger
只 dump 首算 + 第 3 次 compute 即 assert 退出的限制。构建/运行：

```bash
g++ -O2 -std=c++17 tools/mulmat_steady.cpp -I$L/ggml/include -I$L/include \
  $L/build-vk/ggml/src/ggml.a $L/build-vk/ggml/src/ggml-cpu.a \
  $L/build-vk/ggml/src/ggml-vulkan/ggml-vulkan.a $L/build-vk/ggml/src/ggml-base.a \
  "C:/VulkanSDK/1.4.363.1/Lib/vulkan-1.lib" -lshlwapi -lws2_32 -lole32 -luuid -o tools/mulmat_steady.exe
tools/mulmat_steady.exe vk 30
```

### 稳态实测（f16 A × f32 B，n=256，PREC_F32，与训练完全同参）

| 形状 | 稳态 ms | 备注 |
|---|---|---|
| dx qkv k=6144, m=1024 | 1.95-2.00 | 18 层 dx GEMM 合计 ~36 ms，~1.6 TFLOP/s（n=256 的正常水平） |
| dx ffn k=3584 | 1.12 | |
| dx attn_q k=4096 | 1.29 | |
| dx attn_out k=1024 | 0.41 | |
| dx attn_k k=512 | 0.24 | |
| **dx tok_embd k=248320** | **70.4-86.4** | **单节点稳态第一热点**：130 GFLOP @ 1.86 TFLOP/s，而 fwd 同 flop 方向（lm_head）3.5 TFLOP/s——2× 差距 |
| fwd qkv k=1024, m=6144 | 1.97-13.6 | 后者为 LSA 进程干扰时段，勿比 |
| fwd lm_head k=1024, m=248320 | 36.9-47.4 | ~3.5 TFLOP/s，接近该硬件可达 |

结论：首算 575 ms ≈ **稳态 ~180 ms（dx 36 + dx tok_embd 70 + fwd 小 GEMM ~36 + fwd lm_head 37）**
+ 首次编译/pipeline 选择/时钟膨胀 ~3×。用户"当前 profile 不足以直接归因"的判断被定量证实。

### split_k 实验（`GGML_VK_FORCE_SPLIT_K`，新加的调试开关，已留在代码里）

dx tok_embd 强制 split_k ×1/2/4/8 → 86.4/83.1/84.8/87.5 ms（**无改善**）；fwd lm_head 47/64/115/150
（**严重恶化**，原启发式对它的 split_k=1 是对的）。结论：dx 方向的 2× 差距不是 tile 并行度/分片问题
（64 个 tile 各串行扫 248320 确实延迟受限，但 split_k 的 reduce 开销（512 份 [1024,256] f32 偏和）
吃掉全部收益）。该单节点列为**已知稳态热点**，若将来要压，方向是分块 k 的手工两段 GEMM+ADD
（估计也是 wash）或 transposed-A（见下）——暂不投入。

## 3. transposed-A mul_mat：评估结论 = 不做（记录全部技术事实）

用户原判断"改动和回归面明显大于权重缓存"被证实，且**缓存落地后收益只剩内存**：

1. **naive view 路线在 ggml.c 就被拒绝**：`ggml_mul_mat` 构造函数
   `GGML_ASSERT(!ggml_is_transposed(a))`（ggml.c:3416）——mul_mat 不接受转置 src0。
2. **即使放开，现引擎也只是隐式物化**：`ggml_vk_mul_mat_q_f16` 对非 dim01-连续的 f16 src0 走
   `x_non_contig` → `ggml_vk_get_cpy_pipeline(src0 → f16)` **每次调用先做一次完整转置拷贝**
   （就是我们已优化的那条 tiled transpose）→ 每调用物化，比缓存更差。
3. **strided coopmat 才是真 transposed-A**：coopmat2 的 `mul_mm_cm2.comp` 用
   `coopMatLoadTensorNV` + `tensorLayoutA`，**当前布局不带 stride**（host 强制连续化）；infra 支持
   `setTensorLayoutStrideNV`（D 布局就在用），A 的 M×K 行距=1024 元素/列距=1 恰好可用一个 stride
   表达。但：①改的是**全项目共用的 GEMM shader**（推理也走它），回归面大；②RADV 对 strided
   tensor layout 的 lowering 效率未知（可能退化为逐元素 gather）；③收益 = 省 ~1 GB 缓存内存 +
   首算一次填充（~130 ms 一次性）——**稳态 GEMM 速度不会有提升**（缓存路径的 GEMM 已在连续 A 上
   全速）。→ 结论：**除非 1 GB 显存成为瓶颈，否则不做**。技术路线已在本节记录，随时可拾起。

## 4. 其它优化尝试

### 4.1 缓存预算 1536 MB（全量 149 个）——✅ 通过，记为推荐值

`GGML_CACHE_FROZEN_TRANSPOSES_MAX_MB=1536`：materialized=**149**、稳态 **149/149 全命中**、
5ep md5 `3136a022…` 与 1024 预算逐位一致、**无 OOM**（+1.4 GB 缓存下 c=256 训练正常）。
默认保持 1024（保守，c=512 已在 7.93 GiB 堆边缘）；1536 写进文档作为推荐值。

### 4.2 REPEAT_BACK 残余

`1 64 4 16`（54 节点）13.2 ms、`1 256 16 1`（36）11.0 ms——并行核已命中但每节点仍 ~250-300 µs
（4096 目标元素 × ≥1024 长度归约）。剩余空间小（合计 ~24 ms），优先级低，未再投入。

### 4.3 元素级"汤"（ADD/MUL/ACC/SCALE ~500 ms 首算）

~12k 个小节点、每节点 0.1-0.3 ms——稳态估计合计 ~0.4-0.5 s/compute，是**当前最大的稳态桶**。
唯一有效方向是算子融合（fused GDN 链 / 更粗的算子），即已立项的"下一条大线"（lane 并行重写）。
夜间不碰。

### 4.4 20 epoch 稳定性对照（最终配置：缓存开 + 并行核开）

见 §6（后台跑完补数）。对照 HANDOFF 旧基线：20ep loss 终值 0.00796-0.00815。

## 5. 代码改动（本轮新增，全部加法式，未提交）

- `tools/mulmat_steady.cpp`（新）：MUL_MAT 稳态归因 + contA/viewA 对照 bench。
- `ggml-vulkan.cpp`：`guess_split_k` 顶部加 `GGML_VK_FORCE_SPLIT_K` 调试开关（默认 0 = 关，
  完全 gated，保留供将来实验）。
- 无其它生产代码改动。

## 6. 20 epoch 对照结果（实测完成）

| 项 | 20ep OFF | 20ep ON（缓存+并行核） |
|---|---|---|
| 适配器 md5 | `d16c36504894daa2736c379e29082cd5` | **`d16c3650…` 逐位一致** ✓ |
| loss 轨迹 | 完全一致（终值 0.00863） | 同左 |
| epoch 间隔（同时段连跑，噪声均摊） | **0.38 s/epoch** | **0.32 s/epoch（−17%）** |

- 旧 20ep 基线（串行 repeat_back）终值 0.00796-0.00815 → 新终值 0.00863，同水平（并行归约求和
  顺序漂移在 20ep 的累积，无趋势异常）。
- **−17% 墙钟与两项优化的预期（−210 ms / ~1.3 s compute ≈ 16%）吻合**——这是首个干净的墙钟级
  证据（同链同时段连跑抵消了 LSA 进程的干扰）。

## 7. 明日建议（按价值排序）

1. **保持现状**：两项已落地优化（缓存 + 并行归约）每 compute ≈ −210 ms；预算 1536 可选。
2. **元素级融合 / fused GDN lane 并行**（单独立项的"下一条大线"）是剩余最大稳态桶的唯一解法。
3. dx tok_embd GEMM（70 ms）若要压：分块 k 手工两段 GEMM+ADD 实验半天可试，期望值不确定。
4. transposed-A：除非显存成为瓶颈（1 GB），否则不做；路线见 §3。
5. 观察点：若 LSA 实验与训练并行跑，所有性能对比用节点级证据（墙钟不可信）。
