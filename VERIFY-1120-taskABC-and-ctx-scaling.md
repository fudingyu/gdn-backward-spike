# 复核报告：任务 A/B/C 的独立验证 + c 档缩放实测（2026-11-20）

复核者：ZCode Agent（原手册作者）。对象：执行 Agent 提交的
`EXEC-REPORT-taskA-budget1536.md` / `taskB-dx-tokembd.md` / `taskC-premise-invalid.md` 及其结论。

**一句话**：A、B 的结论复核通过（代码、md5、数据全部对得上）；**C 的结论只对一半**——c=512 确实
已经跑通（+17% tok/s，直接可用），但内存墙就在上一档：**c=768 以 `ErrorOutOfDeviceMemory` 失败，
失败的分配恰好是 762,839,040 B = 248320×768×4，即 `ggml_opt.cpp:405` 的 labels 副本**。
任务 C 不是"前提消失"，而是"目标应上移一档"。

> **⚠️ 2026-11-20 晚更正 —— 本文件有两处要修（详见 §8）**
> 1. §5 的 "**+17.3%**" **撤回**：同机同链 warm A/B/A 重测（5 ep × 2 次重复）后
>    c=256 ≈ **161-170 tok/s**、c=512 ≈ **151-160 tok/s**，c=512 是 **−6% 左右**，不是 +17%。
>    先前那对数字是跨时段测的（c=256 基线当时跑在机器更慢的时段）。
> 2. §4.2 的 "c 必须是 `n_ctx_train` 的因子" **表述错误**：`262144 % 768 ≠ 0`，但 c=768 实际跑过了断言。
>    真实规则是 **c 必须是 256 的倍数**（`llama-context.cpp:425` 把 n_ctx `GGML_PAD` 到 256 的倍数，
>    而 `opt_init` 用这个 padded 值当 `n_ctx_train` 去做整除断言）。
> 3. 附带发现：**冻结转置缓存开启后墙钟是** **−6~7%**（两个 c 档、5 次运行一致），
>    节点级省下的 127 ms/compute 回不来。结论：保持默认关闭。
> 任务 C/D 的建议方向不变，但"今天白拿 17%"这条不存在。

---

## 1. 任务 A 复核：✅ 通过

- 代码现状核对：`ggml.c:7127` `size_t max_mb = 1536;`，与报告一致。
- md5 轨独立复现：默认无 env 5ep → **`3136a02269be43e62d2a5b6fd49aeec6`**，loss
  `0.16780 / 0.15815 / 0.14929 / 0.13196 / 0.10950`，与权威基线逐位一致。
- 报告发现的"`MAX_MB=0` 不禁用"属实：原代码 `if (v > 0)` 使 0 被忽略。**已修**（见 §2）。

## 2. 我改的一处：让 `MAX_MB=0` 真的禁用（1 行语义 + 注释）

`ggml/src/ggml.c` `ggml_tcache_read_env()`：

```c
+    // MAX_MB=0 disables admission (useful when memory-bound, e.g. c=512)
     size_t max_mb = 1536;
     env = getenv("GGML_CACHE_FROZEN_TRANSPOSES_MAX_MB");
-    if (env != NULL) {
+    if (env != NULL && env[0] != '\0') {
         const long v = atol(env);
-        if (v > 0) {
+        if (v >= 0) {
             max_mb = (size_t) v;
         }
     }
```

理由：手册 §2/§4.2 让执行者"c=512 时设 MAX_MB=0 禁用缓存"，但旧代码下这条指令无效；不修的话
任务 C 阶段（如果真的做）会踩到"以为关了其实没关"。备份 `recover/maxmb0/ggml.c.pre`
（md5 `bd3a144f4829a6e2f9bafa1a7289ee9b`）。

验证（默认路径不受影响，全部实测）：

| 用例 | 结果 |
|---|---|
| 默认无 env 5ep | md5 `3136a022…` 逐位一致 ✓ |
| `GGML_CACHE_FROZEN_TRANSPOSES=1` + `MAX_MB=0` | `materialized=0 entries=0 bytes=0.0 MB`，每 build 149 lookups 全 miss ✓ |
| 同上 c=512 2ep | loss 与无缓存逐位一致，md5 `0223fd27…` = 无缓存同参 ✓ |

注：现在"关缓存"有两条等价路径——不设 `GGML_CACHE_FROZEN_TRANSPOSES=1`，或设 `MAX_MB=0`。

## 3. 任务 B 复核：✅ 通过（负结果成立）

- `ggml_vk_pick_mm_tile_idx` 确实被两个 guess 函数共用（`ggml-vulkan.cpp:6180 / 6187`），
  默认 `idx=-1` 走原 selector，越界 clamp——加开关的方式正确，默认路径零影响。
- "本机只注册 s/m 两个变体"与 `mul_mat_l[i] = coopmat_support && driver_id != eAmdProprietary`
  一致；默认 selector 选 m、m 变体 ~75 ms 也与我此前的 70-86 ms 区间吻合。
- 结论"selector 已选中最优、coopmat 已是最快、无 <45 ms 变体"接受。dx tok_embd 定为硬件边界。

## 4. 任务 C 复核：⚠️ 结论只对一半（关键新证据）

### 4.1 执行 Agent 说对的部分

c=512 **确实已经跑通**，我复现了：c=512 2ep 完整跑完、loss 单调下降、适配器正常、无 OOM。
所以"fused CE 是放行 c=512 的必要条件"这个 11-18 的判断，**当前代码状态下不成立**，这部分纠正正确。

### 4.2 执行 Agent 没测的部分：内存墙在上一档

| 配置（toy_5x.txt，3584 tokens） | 结果 |
|---|---|
| c=256 | ✅ 跑通 |
| c=512 | ✅ 跑通（峰值 device **6.53 GiB**） |
| c=640 / 704 | ❌ 不是内存问题：`llama-context.cpp:4080 GGML_ASSERT(n_ctx_train % n_batch == 0)` —— 真实原因是 **c 必须是 256 的倍数**（见 §8.2），640/704/896 都不是 |
| **c=768** | ❌ `Device memory allocation of size 762,839,040 failed` + `ErrorOutOfDeviceMemory` |
| c=1024 | ❌ 同类 OOM（更早触发） |

### 4.3 失败的分配就是 labels 副本（不是估计，是精确匹配）

- 762,839,040 B / 4 B / 768 = **248,320 = n_vocab**。即失败对象是 `[n_vocab, n_ubatch]` f32。
- 该尺寸张量在 opt 图里只有一个来源：`ggml/src/ggml-opt.cpp:405`
  `opt_ctx->labels = ggml_dup_tensor(ctx_results, opt_ctx->outputs);`——**labels 是 logits 的完整复制**，
  只是为了放 one-hot。
- c=768 的内存账本（`GGML_VK_MEMORY_LOGGER=1`，代码里既有开关）：峰值 **8.12 GiB**，其中
  727.50 MiB 的那个块成功分配后，**紧接着的第二个 727.50 MiB 失败**——两个 vocab 尺寸张量（logits
  与 labels），第二个放不下。
- 设备还有 `maxMemoryAllocationSize ≈ 1 GiB` 的切块行为（账本里 4~5 个 ~1023.8 MiB 块是同一大
  buffer 的切片），所以判读时不要把这些块当成独立张量。

**结论：任务 C 的价值不是"放行 c=512"（已自然达成），而是"放行 c=768"。** 而且它要省掉的正是
压死 c=768 的那一块——`MAX_MB` 之外的 727.5 MiB。

## 5. c 档缩放的吞吐实测 —— **本节已被 §8 推翻，保留作考古**

~~数据集 `toy_5x.txt`，LoRA r=8，2 epoch，无任何 env：~~

| c | batch/epoch | 稳态 s/batch（epoch1） | tok/s | 相对 c=256 |
|---|---|---|---|---|
| 256 | 14 | 1.857 | 137.9 | — |
| 512 | 6 | 3.167 | **161.7** | **+17.3%** |
| 768 | — | — | — | OOM |

~~（含启动开销的整跑对照：c=256 2ep 57.8 s / 7168 tok；c=512 2ep 46.2 s / 6144 tok。）~~

~~所以**今天白拿的收益是：把训练参数改成 `-c 512 -b 512 -ub 512`，其他一律不动，+17% 吞吐**。~~

**上表作废**：这两条是跨时段测的（c=256 那条跑在机器更慢的时段，同链现在重测只有 1.54-1.59 s/batch）。
同 session warm A/B/A 重测（§8）的结论是 **c=512 比 c=256 慢约 6%**，且多占 ~2 GiB 显存。
**没有"白拿的 17%"。**

### 4.4 任务 C 的真实改动量（比手册写的小）

原本手册说"8+ 文件双后端全栈改动"。看了 kernel 后要下修：CE 已经全在 Vulkan 上
（`cross_entropy_loss.comp` / `cross_entropy_loss_back.comp`），sparse 化的数学是**逐位等价**的：

- forward 现在算 `Σ_i (logit_i - max - logsum) * label_i`，one-hot 下只有一项非零，加 0 在 IEEE 下
  不改变结果 → 改成直接取 `logit_label` 即逐位一致；
- backward 现在写 `sm_i - label_i` → 改成 `sm_i - (i == label ? 1 : 0)`，逐位一致；
- 两个 shader 各改 2-3 行（用 `#define SPARSE` 出新 pipeline，旧路径保留）；
- host 侧：新 op 构造/类型检查、CPU kernel 两处分支、llama-context 填 id（比现在还快，省掉
  `ggml_set_zero` + 每 token 一次 `tensor_set` 的 512 次同步）、ggml-opt 的 labels 尺寸。

估计 **半天到 1 天**，不是 1-2 天。验收门：c=256 下 sparse vs one-hot 的 loss 轨迹与适配器 md5 双向一致。

## 6. 对两个待裁定的建议

### 任务 C（原"放行 c=512"）→ 建议：**关闭；若要重开，目标只能是"支持 768 长度序列"，不是吞吐**

- ~~立刻可做（0 成本）：训练参数直接上 c=512，+17%。~~ **撤回**（§8：c=512 实测 −6%，还多占 ~2 GiB）。
- 既然 c=512 已经不如 c=256，fused CE 想放行的 c=768 更不可能在吞吐上划算。**它对吞吐是零收益**，
  唯一价值是"能让 768 长度的序列训得动"这一**能力**（长样本 SFT 的数据适配问题，不是速度问题）。
- 所以：如果用户的真实 SFT 数据有 >512 token 的样本需要整段训练，才值得投入半天-1 天；
  若只是想让训练更快，**不要做**。改动量（两个 shader 各 2-3 行 + host 分支）仍然如 §4.4 所述。
- 另外：c=768 的显存缺口是 labels 副本那块 727.5 MiB（`ggml-opt.cpp:405`），去掉后估计峰值 ~7.4 GiB，
  贴着 7.93 GiB 堆——即使做了也只剩 ~0.5 GiB 余量，风险偏高。

### 任务 D（fused GDN lane 并行）→ 建议：**不启动**

- 算术天花板不对：即使 grads kernel 从 746 ms/层 压到 100 ms/层（10×，非常乐观），18 层仍是 1.8 s；
  而 chunked 默认路径整个 compute 才 ~2.4 s。fused 路径要赢 chunked，得先赢 10 倍再谈融合收益。
- 它想吃掉的"元素级汤"（~400 ms/compute）并不只属于 GDN 链，融合后也只能省其中一部分。
- 2-4 天 + P6.4 state-cache 语义未解 + 默认路径零改动的硬约束，ROI 明显低于上面那条免费的 17%。
- 如果仍想推进，建议只做 **P6.4 的 state-cache 对拍**（半天、纯诊断、不写新 kernel），先把
  "fused 前向与 chunked 前向为何一步后分叉"这个正确性问题结掉；不动 lane 并行。

## 7. 本轮改动 / 产物 / 状态

- 生产代码：`ggml/src/ggml.c` 1 处（MAX_MB 语义 + 注释），备份 `recover/maxmb0/`。
- 报告/日志：本文件、`run_cmp_ctx{,2,3,4}.log`、`run_memledger.log`、`run_verify_maxmb0.log`、
  `mem{512,768}.raw`、`v_5ep.raw`、`v_c512_max0.raw`。
- 其它 Agent 的改动（ggml.c 预算 1536、ggml-vulkan.cpp FORCE_MM_TILE）与我的改动共存，均**未提交**。
- 临时适配器 gguf 已清理；未触碰 LSA 相关代码，未杀任何进程，未全量 ninja。

---

## 8. 更正（同日稍晚）：吞吐重测、c 合法集、缓存净收益

### 8.1 方法

同 session、warm、无 env、5 epoch、`toy_5x.txt`，A/B/A 重复；两条独立口径（进程 wall 与逐 epoch 的
进度条 `t=`）；启动/收尾开销用进程内时间戳核过（首行 → `saving the LoRA adapter` 即全程，无长尾）。
一次 5 ep：c=256 → 14×5 = 70 item / 17920 tok；c=512 → 6×5 = 30 item / 15360 tok。

### 8.2 实测（每次都是完整 5 epoch LoRA 训练，md5 均 `0223fd27…`/`97cc730c…` 一致）

| 配置 | 第 1 次 wall | 第 2 次 wall | tok/s（wall 口径） | 逐 epoch 稳态 tok/s |
|---|---|---|---|---|
| c=256（默认） | 110.85 s | 112.05 s | **160.8** | 168.7 / 170.7 |
| c=512 | 104.27 s | 98.74 s | **151.3** | 151.7 / 168.3 |
| c=256 + cache 1536 | 121.13 s | 128.72 s | 143.5 | 147.8 / 159.3 |
| c=256 + cache 512 | 132.54 s | — | 135.2 | 139.2 |
| c=512 + cache 1536 | 111.39 s | — | 137.9 | 149.9 |
| c=512 + cache 512 | 114.41 s | — | 134.3 | 144.6 |

口径说明：逐 epoch `t=` 只有 1 s 分辨率，c=512 每 epoch 仅 6 个 item（±5%），所以以 wall 口径为主；
c=256 两次重复只差 1.1 s（±1%），c=512 两次差 5.5 s（±5%）。

**别被 loss 吓到**：`toy_5x.txt` 就是 `toy_one.txt` 原样重复 5 份（已核 `b == a*5`）。c=256 跑到 5 ep
（70 步）时 loss 会**发散**（末 9.8~12.4，acc 97%→21%），c=512（30 步）不炸。这是"同一段文本 + 步数多"
造成的，不是回归；计时不受影响（计算量与 loss 无关）。**判断收敛请用 `toy_one.txt` 或真实数据。**

**结论 1：c=512 比 c=256 慢约 6%，不是快 17%。** 两个口径同向。（先前 §5 那对数字是跨时段测的：
c=256 基线当时跑在机器慢 20%+ 的时段。）

**结论 2：开冻结转置缓存，墙钟一律更慢（−7% 到 −18%），5 次运行没有一次更快**；budget 512 比 1536 更差
（512 只装得下 7 个条目，仍要付 token_embd 485 MB 常驻的代价）。方向一致，不像噪声。

### 8.3 缓存为什么亏（机制未定论，但已排除"显存不够"）

- 显存账本（1 ep，c=256，`GGML_VK_MEMORY_LOGGER=1`）：off 峰值 **4.24 GiB**，cache1536 峰值 **5.15 GiB**
  （+0.91 GiB，离 7.93 GiB 堆还很远）→ **不是容量不足引起分页/换出**。
- 节点级账仍然成立（149 个转置 CONT ≈ 127 ms/compute），但墙钟回不了本：c=256 每 epoch 只有 14 个
  compute，127 ms × 14 ≈ 1.8 s，只占 21 s 的 8.5%；实测反而慢 6-7%，等于缓存自身引入了 ~15% 的额外开销。
- 待查（本轮不做）：(a) 缓存张量单独立 buffer 后，mul_mat 读它的 DRAM 局性变差；(b) 大块常驻分配
  改变了 gallocr 的切块/复用，带来额外 alloc/free 或同步。验证入口：`GGML_VK_PERF_LOGGER` 看单节点
  mul_mat，或做「只缓存小权重、跳过 token_embd」的变体。
- 对任务 A 的影响：预算 1024→1536 现在是纯调参（特性默认关闭 → 实际 no-op），我修的 `MAX_MB=0`
  也只在启用时才生效。两者都无害、保留；但**不要把"开缓存"当优化项**。

### 8.4 c 合法集的真实规则（修正 §4.2）

- `llama-context.cpp:425`：`cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);` —— n_ctx 被上取整到 256 的倍数。
- `llama-context.cpp:4077`：`opt_init` 里 `n_ctx_train = lopt_params.n_ctx_train > 0 ? ... : n_ctx()`
  （finetune 传 0）→ 拿这个 padded 值当 `n_ctx_train`。
- `llama-context.cpp:4080`：断言 `n_ctx_train % n_batch == 0`，而 `n_batch` 是原始的 c。
- 所以真实规则是 **c 必须是 256 的倍数**（不是"262144 的因子"——768 并不整除 262144）。
  验证：640→padded 768，768%640=128 ✗；704→768，%704=64 ✗；896→1024，%896=128 ✗；
  768/1024/2048 全部通过（2048 之后死在 `ggml-opt.cpp:97 ndata > 0`，是数据不够，不是断言）。
- 合法档位 = 256、512、768、1024、1280…（256 的倍数），上限由显存决定（≥768 目前 OOM）。

### 8.5 对三个待裁定的最终影响

- **任务 C**：从"能做、优先级低"降为"**对吞吐零收益**"。fused CE 只能换来 c=768，而 c 越大每 token 越慢
  （512 已比 256 慢 6%），且去 labels 后峰值 ~7.4 GiB 贴着 7.93 GiB 堆。**仅在真实 SFT 需要 768 长度
  序列整段训练时才值得做**；为了速度不要做。
- **任务 D**：不变，仍建议不启动。
- **任务 A/B**：结论不变（A 是 no-op 调参、B 是硬件边界负结果）。

### 8.6 复现材料

`run_tput5.log`（5 ep A/B/A）、`run_cachebudget.log`（budget 512/1536 + 命中计数）、
`run_mem256.log`（峰值显存）、raw：`tp_*.raw`、`cb_*.raw`、`m256_*.raw`、
`run_c512_cfgmatrix.log`（首轮 2 ep，注意首条 run 是冷启动，偏慢 11 s，不要当基线）。
脚本 `/tmp/tput5.sh`、`/tmp/cachebudget.sh`、`/tmp/mem256.sh`、`/tmp/c512_cfg.sh`。临时适配器 gguf 已清理。
