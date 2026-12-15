# 测量方法（固化版）：三条硬规则 + 现成工具

> 目的：让任何一个"这个优化是否真的有效"的问题，都能在半小时内得到**可复现、不被工具自身污染**
> 的答案。本文是本项目唯一认可的测量口径；与它冲突的历史数字一律以本文方法重测为准。
>
> 背景：2026-11-20/21 期间有三条"已知事实"被推翻，全部是同一类错误——**拿首算或跨时段的数字
> 当稳态**。三条规则就是从这三次错误里长出来的。

---

## 规则 1：图内成本只用"重复 dispatch 差分"测，不用 perf logger

**为什么**：`GGML_VK_PERF_LOGGER` 在每个节点前后各写一次 `eAllCommands` 时间戳并插全局 barrier，
对**单个大节点会放大 2.6×**（实测 dx tok_embd：logger 口径 172.6 ms vs 墙钟差分 143 ms）。
它还会在首算里包含 pipeline 编译（膨胀约 3×），只能 dump 前两个 compute。

**怎么做**：

```bash
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
# 基线：1 个 epoch 的墙钟
GGML_VK_REPEAT_MM=248320 GGML_VK_REPEAT_MM_N=0 $L ... --epochs 1 ...
# 变体：同一个 epoch，额外多做 1 次该形状的 dispatch
GGML_VK_REPEAT_MM=248320 GGML_VK_REPEAT_MM_N=1 $L ... --epochs 1 ...
# 单次成本 = (wall_N - wall_0) / (每 epoch 该形状的 dispatch 次数)
```

- `GGML_VK_REPEAT_MM=<min_k>`：对 `k >= min_k` 的 mul_mat 额外重复 dispatch
- `GGML_VK_REPEAT_MM_N=<n>`：重复次数（默认 2）
- 重复 dispatch 写同一个输出，**结果不变**，所以可以在真实训练里直接测。

**注意**：这个差分本身不稳定，实测同一个 shape 在不同时段给出 **143 / 274 / 340 ms**。
原因是"再加一点同质负载"的边际成本随持续负载上升。**报数必须给区间，并声明配对方式。**

---

## 规则 2：结论必须同时有"决策证据"和"环境证据"

**为什么**：图内慢 2.7× 时，可能是配置不同（tile/split_k/对齐），也可能是环境不同（并发/显存/
缓存状态）。没把两者分开就会追错方向。dx tok_embd 的 2.7× 最后证明是**两者都不是**——是 DRAM 流量。

**怎么做**：`GGML_VK_DEBUG_MM=<min_k>` 会对每个 `k >= min_k` 的 mul_mat 打印一行决策 + 每个
操作数的 buffer 属性：

```
MMDBG k=248320 m=1024 n=256 A=f16/248320 B=f32 acc=f32 ytype=f32 qy=0 xnc=0 yref=0
      aligned=1 kpad=248320 splitk=1 pipe=matmul_f16_f32_aligned_1 mis=0/0/0
      Abytes=508559360 maxRange=4294967295 off=0 nb1=496640/993280/4096
  MMX A: size=970.0 MiB off=0 props=0x7 hostptr=1
  MMX B: size=970.0 MiB off=762839040 props=0x7 hostptr=1
  MMX D: size=1023.9 MiB off=3415044 props=0x7 hostptr=1
  MMX queue: uma=1 single_queue=0 async_use_transfer_queue=0 serialize=0 has_transfer_queue=1
```

判读顺序（缺一不可）：

| 先看 | 说明 | 典型结论 |
|---|---|---|
| `pipe=` / `splitk=` / `aligned=` / `mis=` / `nb1=` | 两次运行的**决策**是否逐字段相同 | 相同 → 不是配置问题，别再翻 selector |
| `MMX *: props=` / `off=` / `size=` | 操作数是否在同一类显存、是否同一块大 buffer | 相同 → 不是显存类型问题 |
| `MMX queue: uma/async_use_transfer_queue` | 队列拓扑 | 本机 `uma=1` 时 transfer queue 本来就关 |
| `GGML_SCHED_TIMING=1` 的 `async=` / `SYNC wall=` | host 录制 vs GPU 等待 | `async` 大 → 提交串行化；`SYNC` 大 → GPU 受限 |

---

## 规则 3：流量模型必须在 ≥3 个无关形状上同时成立才算数

**为什么**：我上一版用"最小必需流量"（A 读一次 + B 读一次）算出 dx tok_embd 只有 8.7 GB/s，
据此**错误地排除**了带宽。漏掉的是 tiled GEMM 的 tile 重读：

```
traffic = A_bytes × (n / BN) + B_bytes × (m / BM)
```

**怎么验证**：把同一个模型套到形状差异很大的 3 个以上算子上，看有效带宽是否收敛。

实际做出来的样子（本机 BM=BN=64 时的 m tile）：

| 形状 | A×重读 | B×重读 | 总流量 | ms | GB/s |
|---|---|---|---|---|---|
| dx tok_embd k=248320 m=1024 n=256 | 4× | 16× | 6.10 GB | 87.4 | **69.8** |
| dx qkv k=6144 m=1024 n=256 | 4× | 16× | 0.15 GB | 2.15 | **70.2** |
| dx tok_embd k=248320 m=1024 n=64 | 1× | 16× | 1.53 GB | 21.84 | **69.9** |
| fwd lm_head k=1024 m=248320（B 仅 1 MB 驻留） | 4× | — | 2.03 GB | 46.0 | 44（算力受限）|

三个形状的 m/n/k/tile 数完全不同却落在 69.8-70.2 —— 这才是"墙"。**单形状拟合出的模型不可信。**

**配套动作**：模型的预测要在落地前写成可证伪的形式。例如"BM=BN=128 应该流量减半→~44 ms"，
实测 57 ms 就要解释差异（16 workgroup 占用不足），而不是修改模型去迎合数据。

---

## 现成工具

| 工具 | 用途 |
|---|---|
| `tools/perf_agg.py <dump> [--skip-graphs N] [--step-wall S]` | 聚合 `GGML_VK_PERF_NODES` dump：按 op/shape/name 出表 |
| `tools/fuse_analyze.py <dump>` | 依赖感知的融合分析（需 dump 里的 `D` 行） |
| `tools/dx_diag.cpp` | 隔离 / 形状扫描 / 同流量不同 tile / 漂移 / roofline |
| `tools/binop_steady.cpp` | elementwise 的 f32 vs f16 带宽与派发成本 |
| `tools/mulmat_steady.cpp` | 训练图里各 GEMM 形状的稳态计时 |
| `tools/gpu_stat.sh` | **测量前必跑**：确认没有别的训练进程占用 GPU |
| `tools/ab_pair.sh` | 交错 A/B 配对（含失败重试与 md5），输出每对差值 |

## 环境开关速查（全部默认关闭，零行为变化）

| 开关 | 作用 |
|---|---|
| `GGML_VK_PERF_LOGGER=1` + `GGML_VK_PERF_NODES=<file>` | 逐节点时间戳 + `N`/`D` 行 dump（**只用于相对归因**）|
| `GGML_VK_DEBUG_MM=<min_k>` | 打印 matmul 决策与操作数 buffer 属性 |
| `GGML_VK_REPEAT_MM=<min_k>` + `_N=<n>` | 重复 dispatch，用于规则 1 的差分 |
| `GGML_VK_FORCE_MM_TILE=<0/1/2>` | 强制 tile 变体（s/m/l）|
| `GGML_VK_FORCE_SPLIT_K=<n>` | 强制 split_k |
| `GGML_VK_ALLOW_L_TILE=1` | 解除 AMD 专有驱动对 128×128 变体的禁用 |
| `GGML_VK_MM_LARGE_K=<k>` | 仅对 k≥阈值 用最大 tile（小 k 时把 l 从候选隐藏）|
| `GGML_VK_MM_L_BM/_BN` | 实验性 reshape l tile（BN 必须 ≤ WN=64）|
| `GGML_VK_SSM_BACK_X=0` / `_W=0` | 单独跳过 SSM_CONV_BACK 的两个 pass（归因用）|
| `GGML_VK_SSM_BACK_W_FAST=0` | 回退 SSM_CONV_BACK w pass 的旧核 |

---

## 每次结论前的检查清单

1. **GPU 空闲**：`bash tools/gpu_stat.sh` —— 有别的训练进程时任何墙钟都不可信。
2. **有对照**：至少 A/B/A 三跑，或两组交错配对；单跑数字只用于排错，不写进结论。
3. **md5 对得上**：默认路径必须仍 `3136a022…`（5ep toy_one）；若确实改了数值，走容差规则
   （5ep loss 最大 |Δ| ≤ 0.002 且单调下降，记新基线 + `GGML_VK_REPEAT_BACK_PARALLEL=0` 对照）。
4. **首跑是冷的**：每次矩阵的第一条会慢 ~11 s（shader 编译 + 页缓存），**必须丢弃**。
5. **套件**：改了任何 backend 代码就跑 CONT / OUT_PROD / MUL_MAT / SSM_CONV·CROSS_ENTROPY·
   REPEAT_BACK·GDN 的 grad 套件。
6. **已知偶发**：全量 grad 套件偶尔报 `SUM(...) MAA=nan`（23112-23115 之间波动），
   单独跑 `grad -o SUM` / `-o ADD1` 全绿即判既有偶发，不要归因给本次改动。
7. **记录产物**：dump/log 一律落盘（`nodes_*.txt` / `run_*.log`），结论里写清文件名。

---

## 附：本方法在本会话的实际命中记录（为什么值得固化）

| 被推翻的"已知事实" | 错在哪 | 用哪条规则纠正 | 纠正后的事实 |
|---|---|---|---|
| "每节点 1.1 ms，只能靠减少节点数" | perf logger 首算 | 规则 1 + 稳态 dump | 140 µs/节点；当天 −28% 全部来自 kernel/调度 |
| "dx tok_embd 2.7× 是并发/调度问题" | 跨时段比 + 工具放大 | 规则 1（差分）+ 规则 2（决策打印）| 真实 1.65×，且根因是 tile 重读流量 |
| "带宽已排除（最小流量 8.7 GB/s）" | 单一口径、漏掉 tile 重读 | 规则 3（≥3 形状收敛）| 三个形状同落 ~70 GB/s，确认带宽墙 |
| "缓存是 −7~−18% 负收益" | 只在 serialized 下测过 | 配对 + 记录提交模式 | async 下是 **+5.8%**，逐位一致 |

共同点：**每一条都不是"算错了"，而是"测错了口径"**。所以规则的价值不在精确，而在**可证伪**。

---

## 附二：新增两个必须检查的口径（2026-11-21，来自两份外部报告的复核）

### 附二.1 跨 `c` 比较不能看 "epoch 墙钟"

不同 `-c` 时每 epoch 的 item 数不同，token 数也不同：

| 配置 | items/epoch | tokens/epoch |
|---|---|---|
| `-c 256`（toy_5x） | 14 | 3584 |
| `-c 512`（toy_5x） | 6 | 3072 |

"c=512 的 epoch 也是 14 s"看起来持平，换成 **tok/s** 后 c=512 慢 8-14%。
**跨配置一律换算成 tok/s（或 ms/step），并同时报告 tokens/step。**

### 附二.2 单个 op 的 standalone 计时会高估小算子 5-10×

`mulmat_steady` / `thin_gemm_probe` 这类工具是"一次 compute 跑一个 op"，小算子每轮付一次
submit + fence，且没有相邻算子可重叠。实测对照（m=8, k=1024, n=256）：

| 测量方式 | 每个 m=8 的成本 |
|---|---|
| standalone（一次一个 op） | 0.344-0.362 ms |
| 10 个同 graph 里，每个 | **0.036 ms** |
| 训练图内（`GGML_VK_PERF_NODES`） | **0.170 ms** |

三个数彼此差 5-10×。所以：
- **standalone 只能用来做"同一工具内的相对比较"**（例如 m=8 vs m=32 的形状曲线）；
- **绝不能拿它去估训练图里的绝对收益或绝对占比**；
- 训练图内的占比必须用 `GGML_VK_PERF_NODES` 的 dump 求和。

推论：说"把 10 个算子 concat 起来能省多少"，正确比法是
**同样 10 个逻辑算子的总成本**（分开 0.361 ms vs 合并 0.207 ms = 1.74×），
而不是拿"一个 m=8 单跑"去比"一个 m=80 单跑"。
