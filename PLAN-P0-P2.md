# 规划：P0 / P1 / P2（2026-11-20 晚，规划者：ZCode Agent）

> 口径声明：本文把 **P0/P1/P2 当作"优先级三档"** 来排（P0 = 不先做就无法验收后面任何东西；
> P1 = 有明确收益、1-2 天内可交付；P2 = 2-4 天的大线、有硬前置）。若你指的是别的编号体系，
> 说一句我按那个重排。
>
> 规划依据全部来自本目录已落盘的实测（文件末尾列了出处）。**这不是执行手册**——每档开工前
> 会单独写执行手册（沿用 `EXEC-MANUAL-*.md` 格式）并交你确认。

---

## 0. 动笔前发现的一个账本矛盾（它决定了 P0 是什么）

拿本轮刚存的日志核步时间：

- `tp_c256a.raw`：`toy_5x.txt`、c=256，进度条 14 个 item 共 **21 s** → **1.5 s/步**；
  与 5 ep wall 110.85 s（扣 ~13 s 启动 + 首算编译）→ 185 tok/s ≈ 160.8 tok/s 的 wall 口径自洽。
- 而 `NIGHT-REPORT-1120-mulmat-tA.md` §6 的 "20ep **0.32 s/epoch**"（ON/OFF 0.32 vs 0.38）——
  0.32 s 训 256 token 等于 **800 tok/s**，比所有墙钟实测高 4-5 倍，推不出同一个步时间。

结论：**现有性能数字不成账**（首算 3× 膨胀、跨时段比、epoch 口径混用各占一部分）。
上一轮我已经因为口径问题撤回了一个 +17.3%，这次不再拿旧数字当基线——先修账本，再谈优化。

当前唯一可信的既有事实（都经同链 warm 重复验证过）：

| 项 | 值 | 出处 |
|---|---|---|
| 推荐配置 | `-c 256 -b 256 -ub 256`、无 env、缓存关闭 | VERIFY §8 |
| 5ep md5（默认） | `3136a02269be43e62d2a5b6fd49aeec6` | 手册 §1.2 |
| 稳态步时间 | **~1.5 s/步**（256 token，≈171 tok/s） | `tp_c256a.raw` |
| 每 compute 候选构成（**首算口径，有 3× 膨胀，仅作排序**） | MUL_MAT ~180 ms（dx tok_embd 70）> OUT_PROD ~120 ms > 元素级 ~400 ms > CONT/REPEAT/SSM/CE ~210 ms | 手册 §1.2 |

按首算口径加总约 0.9 s，而稳态步时间 1.5 s ——**差值里有多少是 GPU 真忙、多少是 host/dispatch 空隙，
目前无人知道**。这是 P1 选哪条的唯一依据，所以必须先测。

---

## 1. P0（今天，0.5–1 天）：把"每步时间账本"做实

**目标**：任何一次优化都能用同一条命令、同一套口径验收——`步时间 = GPU busy 总和 + host/同步空隙`，
三项可加、两次重复差 <5%。

| # | 任务 | 做法 | 工时 |
|---|---|---|---|
| P0.1 | **未提交改动快照** | 把训练相关 9 个文件（`ggml.c`、`ggml-vulkan.cpp`、`ggml-vulkan-types.h`、`vulkan-shaders-gen.cpp`、`ggml-backend.h`、`ggml-opt.cpp`、`finetune.cpp`、`out_prod.comp`、`repeat_back_parallel.comp`）拷到 `recover/plan-p0-snapshot/` + md5 清单。**只拷不删，不动 LSA 文件** | 15 min |
| P0.2 | **跨步 perf 采样** | 现 `GGML_VK_PERF_NODES` 只 dump 前 2 次 compute、第 3 次 compute 断言退出（手册 §1.4）。加 env 门控：`GGML_VK_PERF_NODES_SKIP=<n>`（跳过前 n 个 graph）、`GGML_VK_PERF_NODES_STEPS=<m>`（只写 m 个 graph 后正常退出，不再断言）。默认未设 env 行为**完全不变** | 半天 |
| P0.3 | **聚合脚本** | `tools/perf_agg.py`：读 node dump → 按 (op, shape) 聚合稳态均值；输出 `GPU busy 总和 / graph 数 = 每步 GPU 时间`，再与同一跑法的步时间相减得 gap | 1 h |
| P0.4 | **三方账本验收** | 同一条命令跑 12 步（toy_5x，c=256），重复两次：①GPU busy 两次差 <5%；②busy + gap ≈ 步时间 ±10%；③把 `GGML_SCHED_TIMING=1` 的 reserve/submit/alloc 三段与 gap 对齐 | 1 h |

**P0 的产出**：`PROFILE-1120-steady.md`（新权威基线表：步时间 / GPU busy / gap / top-20 节点），
以及手册 §1.2 的"每个图计算构成"一行改成稳态口径。

**止损**：若 P0.2 的断言来源查不清（不是 query pool 尺寸问题），就退回"只采第 2 个 graph + 用
`GGML_VK_PERF_LOGGER_FREQUENCY` 控打印"的降级方案，不强改 perf 代码超过 30 行。

**为什么 P0 是它**：最近 5 个结论里 3 个被测量口径推翻（+17.3%、MUL_MAT 575 ms、"元素级汤 400 ms"），
且现在 0.32 s vs 1.5 s 自相矛盾。没有账本，P1/P2 的每一分投入都无法验收。

---

## 2. P1（P0 之后 1–2 天）：按账本二选一，最多做两条

### P1-A（低风险，优先）：吃掉 host/dispatch 空隙 —— ✅ **已完成，比预期大得多**
**实测**：空隙不是 25%，而是"CPU 录制与 GPU 执行完全串行"（AMD 默认 serialized submissions）。
改成 async 后 5ep 墙钟 **−20%**（113.4/116.6 s → 90.7/92.0 s，md5 逐位一致），已落地为
`finetune.cpp` 的进程内默认。详见 `PROFILE-1120-steady.md` §1。

> 后续 A/B：`GGML_VK_MAX_NODES_PER_SUBMIT` 100/256/1000 在 async 下无差别（49.2 vs 46.2 ms 录制），
> 这个杠杆已无效，不必再试。

### P1-B（中风险，条件触发）：元素级"汤"的真身 —— ❌ **已关闭（负结果）**
**触发条件确实满足**（EW 合计 307.9 ms = busy 的 24%），但归因做完后两条路都封死：

- **内核无余量**：EW 在图内实测 57.4 GB/s；同 harness 独立 bench 显示 3 流的 add 达到 44 GB/s，
  反比 2 流的 cpy（39 GB/s）更高——57 GB/s 这个参考值只适用于 1 GB 大 buffer，这些 1-6 MiB
  小张量本来就拿不到。
- **融合天花板 21.8 ms/step（1.7% 墙钟）**：加依赖 dump（`D` 行）+ 新工具 `fuse_analyze.py` 做
  真指针依赖判定，elementwise 4883 节点里只有 936 个在真依赖且同形的链上（427 条，最长 4），
  全融合只省 elementwise 流量的 6.8%。
- **结论**：为 1.7% 写融合 pass 不成立。EW 占全步流量 14.07/24.09 GiB = 58%，且已在带宽上——
  这一步是**DRAM 流量受限**，不是 dispatch 受限，也不是算力受限。
- 唯一还能大幅减流量的手段是 **f16 中间张量**（EW 流量减半 → 理论 −150 ms ≈ −12%），但改变数值、
  破坏 md5 门禁，只能按容差规则另立基线 → **需要用户决策，不在本规划内自行推进**。
- 材料：`PROFILE-1120-steady.md` §11、`tools/binop_steady.cpp`、`tools/fuse_analyze.py`、
  `nodes_dep2.txt`。

### P1-C（能力线，**需你点头**）：sparse CE → 放行 c=768
**触发条件**：你的真实 SFT 数据有 >512 token 的样本需要整段训练。**与吞吐无关**（c 越大越慢，已实测）。
- 两个 CE shader 各 2-3 行（数学逐位等价）+ host 分支 + labels 尺寸，半天到 1 天。
- 风险：c=768 峰值 ~7.4 GiB / 7.93 GiB 堆，余量 ~0.5 GiB。

### P1-D（半天，纯诊断）：P6.4 state-cache 对拍
不写新 kernel，只回答"fused 前向与 chunked 前向为什么一步后分叉"。**这是 P2 的开门条件**；
不做 P2 就不必做它。

---

## 3. P2（2–4 天）：fused GDN lane 并行（单一大线）

**前置（缺一不开工）**：①P1-D 对拍结论"语义一致，差异只是浮点顺序"；②P0 账本证明 GDN 链在
稳态里确实 ≥400 ms/步（不是首算膨胀）；③你明确确认投入 2-4 天。

- 范围：只重写 4 个反向 kernel 的并行方式（照 `gated_delta_net.comp` 的 LANES_PER_COLUMN=32 模式），
  默认 chunked 路径零改动；`LLAMA_TRAIN_FUSED_GDN=1 + GGML_VK_GDN_BACK=1` 保持 opt-in。
- 验收：`gdn_back_bench` 873 → ≤100 ms/层；grad 23112/23112；e2e fused ≤ chunked（否则不转正）。
- 止损：若 lane 并行版 3 天内压不到 ≤200 ms/层，按逆向 Edit 撤销并写负结果。

**P2 的期望值要提前说清**：即使 grads kernel 提速 10×，18 层仍 ~1.8 s，而 chunked 整个 compute
才 ~2.4 s（旧口径）。所以 P2 更可能是"持平或小胜"，不是翻盘。它值不值得做，取决于 P0 账本里
GDN 链的真实占比——这也正是 P0 先行的原因。

---

## 4. 明确不做（都有实验证据，别再翻）

| 项 | 证据 |
|---|---|
| 开冻结转置缓存当优化 | 5 次 warm 运行全部更慢（−7%~−18%），显存只涨 0.91 GiB 未触顶 → 不是容量问题 |
| 改 c=512 提吞吐 | c=512 −6%，多占 ~2 GiB（warm A/B/A 重测） |
| dx tok_embd 大 K GEMM | 4 组实验（tile 变体/关 coopmat/shader 审查/split_k）全负，硬件边界 1.86 vs 3.5 TFLOP/s |
| transposed-A mul_mat | naive view 被 assert 拒；真路线是共用 GEMM shader 高危改动，稳态速度无提升 |
| 训练图通用融合 | 结构性失效（use_count 约束 + 梯度累加边不连通），`DISABLE_FUSION=1` A/B 零差异 |
| REPEAT_BACK 残余 / SSM_CONV / CONT 激活 | 合计 ~24 ms，启动开销主导 |
| 全量 `ninja` / 杀 `llama-speculative-simple.exe` | 会重链用户 LSA 长跑；见红线 |

另：`plan-sess_…transpose` 那份计划（f16 二维转置核）**已落地**（CONT 权重转置 79.7 → 46.8 ms），
不在本规划范围内。

---

## 5. 红线（沿用手册 §0，规划期同样有效）

1. 禁 `git checkout --` / `restore` / `reset --hard`；撤销只用逆向 Edit，改前备份到 `recover/`。
2. 加法式改动，不碰 LSA 相关行；跑 exe 带 winlibs PATH 前缀。
3. 只构建 `bin/llama-finetune.exe bin/test-backend-ops.exe`，绝不整包 ninja。
4. 不杀 LSA 进程、不改系统 env、不读 API key、不擅自 commit。
5. 长跑后台；iGPU 出现驱动重置（0x119）立即停并汇报。
6. 负结果照样写进 HANDOFF（含对照表 + 已排除清单）。

---

## 6. 时间盒与决策点

| 时点 | 交付 | 你的决策 |
|---|---|---|
| T+0.5 天 | P0 快照 + perf 采样开关能跨步 | —— |
| T+1 天 | `PROFILE-1120-steady.md` 三方账本 | **P1 选 A 还是 B（或都跳过）** |
| T+2 天 | P1 交付（或负结果） | 要不要 P1-C（768 能力）/ P1-D |
| T+3 天 | P1-D 结论 | **P2 开不开工**（需明确说"开"） |
| T+7 天 | P2 要么达标转正、要么撤销收档 | —— |

任何一步的结论与预期相反，就地记负结果、不硬推。

---

## 7. 出处

`tp_c256a.raw` / `tp_c512a.raw`（本轮流量原始日志）、`VERIFY-1120-taskABC-and-ctx-scaling.md` §8、
`NIGHT-REPORT-1120-mulmat-tA.md` §2/§4.3/§6、`HANDOFF-gdn-backward.md`（缓存、任务 A/B/C、更正小节）、
`EXEC-MANUAL-next-optimizations.md` §0/§1.2/§1.4/§6。
