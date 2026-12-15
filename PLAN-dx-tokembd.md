# 方案：dx tok_embd（k=248320, m=1024, n=256）

> 规划者：ZCode Agent。依据全部来自实测（`PROFILE-1120-steady.md` §5/§13/**§14**）。
>
> **结论：这是 tiled GEMM 的 tile 重读把 DRAM 读带宽打满——B（梯度 254 MB）被 16 个 m-tile
> 各重读一次，实际搬 6.10 GB 而最少只需 0.76 GB。三个形状各异的 GEMM 都精准落在 ~70 GB/s，
> 这就是本机 DRAM 读墙。**
>
> **因此修法是把 tile 做大以减少重读**，而最小改动的那条路（恢复被驱动门禁挡掉的 BM=BN=128
> 变体）已有定量预测：standalone 87 → ~44 ms（×2.0），墙钟 **≈−4.5%**。

---

## 1. 已确立的事实（全部实测，不要再重复验证）

| 项 | 值 | 出处 |
|---|---|---|
| 图内成本（墙钟差分，**给区间，单点不可信**） | **143-340 ms/dispatch** | §13.4/§14.2 |
| 图内成本（perf logger 口径，偏高，勿用） | 172.6 ms | §13.4 |
| standalone 成本 | 87 ms（1.49 TFLOP/s） | §13.3 |
| 同形状 fwd 方向（k=1024） | 46.0 ms（**2.83 TFLOP/s**） | §13.3 |
| tile 数 64 / 1024 / 2048 | 1490 / 1412 / 1829 GFLOPS（**与 tile 数无关**） | §13.3 |
| **按 tile 重读算的有效带宽** | **69.8 / 70.2 / 69.9 GB/s（三个不同形状同值）** | **§14** |
| transfer queue | 本机 `uma=1` 该路径本来就关；强制打开无差异 | §14.3 |
| 已排除 | async/serialized、降频、A 刚写完、显存类型、split_k、tile 强制 s/m、冻结转置缓存、对齐、f16 B、transfer queue | §5/§12/§13/§14.3 |

### 机制（一句话）

`traffic = A×(n/BN) + B×(m/BM)`，本机 **BM = BN = 64** →
dx tok_embd 要搬 `2.03 + 4.06 = 6.10 GB`，而"最少必需"只有 `0.508+0.254 = 0.76 GB`（**8× 放大**）。
按 70 GB/s 算 = 87 ms，与实测 87.4 ms 吻合。
fwd lm_head 之所以能到 2.83 TFLOP/s，只是因为它 B 只有 1 MB、能驻留 cache，不走这条墙。

---

## 2. 方案 A —— ✅ **已执行并落地（2026-11-21）。实测中位 −9.0%，md5 逐位不变**

结果（详见 `PROFILE-1120-steady.md` §15）：

| 项 | 结果 |
|---|---|
| standalone dx tok_embd | 81.0 → **57.1 ms（1.42×）**，1.61 → 2.28 TFLOP/s（低于预测 ×2.0，因 16 个 workgroup 对 12 CU 偏少）|
| 图内 5ep toy_5x | 五对配对全同向：−4.2 / −8.1 / −9.0 / −17.0 / −13.8%，**中位 −9.0%** |
| 20ep toy_one | 30 s → 26.2 s |
| md5 | **逐位不变**（5ep `3136a022…`、5ep toy_5x `6aa20886…`、20ep `d16c3650…`）|
| 套件 | 全绿（2426/93/71/23115×4）|
| 稳定性 | 20ep 后系统事件日志无 41/1001 |

**实施要点（踩到的坑，必读）**：仅"注册 l 变体"会让默认 selector 给**所有** GEMM 都选 l
（连 k=1024 的节点都变成 `_aligned_2`，且 md5 会变）。必须再加 `GGML_VK_MM_LARGE_K=<min_k>`，
在 k < min_k 时**把 l 从候选向量里隐藏**，让 selector 完全按老逻辑在 s/m 里挑。

已落地为训练默认（`finetune.cpp` 进程内 env，用户显式设置优先；`GGML_VK_ALLOW_L_TILE=0` 可退出）。

以下为原始设计记录，保留。

---

### 2.0 原始设计（BM=BN=128 的 l 变体）

### 定量预测（这次的预测是从流量模型推的，不是拍的）

| 配置 | 流量 | 预测 | 相对 |
|---|---|---|---|
| 现状 BM=BN=64 | A×4 + B×16 = 6.10 GB | 87 ms（实测） | 1.00× |
| **方案 A：BM=BN=128** | A×2 + B×8 = 3.05 GB | **~44 ms** | **×2.0** |
| 假想 BM=BN=256 | A×1 + B×4 = 1.52 GB | ~22 ms | ×4.0（仅 4 个 workgroup，占用不足）|

墙钟：图内 2.0 s/epoch → 若 ×2.0 得 ~75 ms/dispatch → 省 ~0.95 s ≈ **−4.5%**。

### 为什么这个变体存在却没用上

上游已编好 l（`l_wg_denoms = {128,128}`），但 `ggml-vulkan.cpp:4848` 一行把它在 AMD 专有驱动上
关掉了。**task B 当年"s/m 两档无赢面 → 硬件边界"的结论是在 l 未注册的前提下得出的，对 l 不成立。**

### 做法（严格加法式，默认零行为变化）

1. 备份 `ggml-vulkan.cpp` 到 `recover/dx-l-tile/`。
2. 在 `ggml-vulkan.cpp:4848` 附近加 env 覆盖：
   ```cpp
   // GGML_VK_ALLOW_L_TILE=1 lifts upstream's AMD-proprietary gate on the BM=128x128 variant,
   // for measurement. The gate stays in force by default.
   const bool allow_l = getenv("GGML_VK_ALLOW_L_TILE") != nullptr;
   device->mul_mat_l[i] = device->coopmat_support &&
       (allow_l || device->driver_id != vk::DriverId::eAmdProprietary);
   ```
3. 重建 `bin/llama-finetune.exe`；用已有的 `GGML_VK_FORCE_MM_TILE=2` 强制 l。

### 测量与判据

| 测量 | 命令 | 判据 |
|---|---|---|
| 真用上 l 了吗 | `GGML_VK_ALLOW_L_TILE=1 GGML_VK_FORCE_MM_TILE=2 GGML_VK_DEBUG_MM=248320` 看 `pipe=` | 必须是 l 的名字（不是 `..._aligned_1`）|
| standalone | `tools/dx_diag.exe 5` roofline 第一行 / `tools/mulmat_steady.exe vk 20` | **≤50 ms** 命中（预测 44）；≥75 ms 判负 |
| 正确性 | `test-backend-ops test -o MUL_MAT -b Vulkan0` | 全绿 |
| 默认路径 | 不加 env 的 5ep md5 | 必须仍 `3136a022…` |
| 图内 | `GGML_VK_REPEAT_MM=248320 ..._N=1` 的墙钟差分 | 增量 ≤90 ms |

### 决策

- **命中** → 落成条件启用（`k ≥ 65536 && n ≤ 512 && l 已注册`），保留 env 回退；
  再按"BM/BN 变化不改变每输出的 k 累加顺序"验证 md5 是否仍逐位一致（**必须实测确认**，
  不能假定——不同 tile 尺寸可能改变 shared 分块内的归约顺序）。
- **不命中** → 记负结果，转方案 B。

### 风险

- l 变体被上游禁用可能有**稳定性**动机（本机有 0x119 前科）。首次只做 standalone 短测，
  不上长跑；一旦驱动重置立即停并撤销。
- 若 l 因 shared memory 检查没被注册，`FORCE_MM_TILE=2` 会 clamp 回 m —— 用 `pipe=` 确认，
  别把"没测到"当"测了没收益"。

---

## 3. 方案 B（半天，仅当 A 不命中）：换 BM/BN 组合或 BK

流量模型给出了明确的下一个靶子：**任何能减少 `n/BN` 与 `m/BM` 的重读的改动都值**。
若 l（128×128）不奏效，说明重读模型需要修正，此时才做：

1. 读 `mul_mm.comp` 的 tile 选取，确认 128×128 在本机为何可能不佳（occupancy：m=1024/128 ×
   n=256/128 = 8×2 = 16 个 workgroup，对 12 CU 的 780M 偏少，可能需要在 k 方向切 split_k 补占用。
   **注意 §5 说 split_k 曾被认为无效，但那是在 BM=64 下测的，要重测。**）
2. 试 `BM=128, BN=64`（A×4 + B×8 = 4.07 GB，预测 ~58 ms）——比 128×128 流量多但 workgroup 翻倍。
3. BK=64 变体对照，看是否还有同步开销可省。

判定表：只要某组合的 standalone ≤60 ms 就值得落地。

---

## 4. 方案 C（2-4 天，**只有 A/B 都不达标时**）：B-stationary 自定义 kernel

- 设计：一个 workgroup 覆盖 BM_eff=128-256 行、BN=32-64 列，B 切片常驻 shared。
  本质就是"把 BM 做大以压 B 重读"，与方案 A/B 同方向，只是不受上游 tile 表限制。
- 按流量模型，BM=256/BN=64：A×4 + B×4 = 3.05 GB → ~44 ms；BM=256/BN=128：A×2 + B×4 = 2.03 GB
  → ~29 ms。
- **但方案 A 只花 1 小时就能拿到 ×2**，所以 C 只有在"想要 ×3"时才值得；且占用率风险高
  （workgroup 数 = (m/BM)×(n/BN)，我们的 m·n 很小）。

---

## 5. 图内 1.65× 惩罚（独立问题，**有更新**）

§13 时我写"信息不足"。§14 的流量模型给了一个新解释：**图内惩罚可能就是负载叠加导致的带宽竞争**
（图内它周围有 24 GB/步的其他流量）。但 transfer queue 已被排除，且两个独立进程并发只让总吞吐
+19%——两条都指向"这台机器的 DRAM 墙在并发下更早到达"。

**这条现在不值得单独立项**：方案 A 若命中，惩罚会按比例缩小；若不命中，说明墙的位置是硬的，
再怎么组织也躲不开。建议 A/B 之后再回看。

---

## 6. 红线与验收

- 禁 `git checkout/restore/reset`；撤销只用逆向 Edit；改前备份 `recover/dx-l-tile/`。
- 只构建 `bin/llama-finetune.exe bin/test-backend-ops.exe`；不整包 ninja；不杀 LSA 进程。
- 默认路径 5ep md5 必须仍 `3136a022…`（env 未设时零行为变化）。
- 先 standalone 短测 → 图内 → 长跑；0x119 立即停。
- 负结果同样进 PROFILE + HANDOFF。
- **环境坑**：强杀 `llama-finetune.exe` 后立刻重跑可能瞬时 OOM（970 MiB 分配失败），
  等几秒重试即可；这不是代码问题。

---

## 7. 时点与决策点

| 时点 | 交付 | 你的决策 |
|---|---|---|
| +1 h | 方案 A 的 standalone 数字 + `pipe=` 确认 | **命中就落地（−4.5%），不命中转 B** |
| +0.5 天 | 方案 B 的 BM/BN/BK 组合结论 | 收档 or 上 C |
| +2-4 天 | （仅点头后）方案 C | —— |


## 2. 方案 A（首推，~1 小时）：打开被驱动门禁挡住的 l tile 变体

### 为什么先试这个

上游已经编好了更大 tile 的变体（`l_wg_denoms = {128,128}`，即 BM=128×BN=128），但 AMD 专有驱动
被一行代码挡掉了（`ggml-vulkan.cpp:4848`）：

```cpp
device->mul_mat_l[i] = device->coopmat_support && device->driver_id != vk::DriverId::eAmdProprietary;
```

于是本机 f16 只注册 s(0)/m(1)，selector 选 m（BM=64×BN=64 → m_tiles=16）。**task B 当年扫
"s/m 两档无赢面"是在 l 根本没有注册的前提下得出的，所以"硬件边界"这个结论对 l 变体不成立。**

l 变体同时改两件事，正好对应 §13 的两个观察：
1. **每 workgroup 的输出 tile 从 64×64 → 128×128（4× 工作量）** → 每个 workgroup 内的 MMA 有更多
   独立累加器 → 若瓶颈是 k 循环的 ILP/依赖链，这一条直接命中；
2. m_tiles 16 → 8，B 的 DRAM 重读从 16× 降到 8×（若 §13.3 的带宽敏感性也有一部分贡献）。

### 做法（严格加法式）

1. `recover/dx-l-tile/` 备份 `ggml-vulkan.cpp`。
2. 在 `ggml-vulkan.cpp:4848` 附近加一个 env 覆盖（**不改默认行为**）：
   ```cpp
   // GGML_VK_ALLOW_L_TILE=1 lifts the AMD-proprietary gate on the BM=128x128 variant for
   // measurement. Default keeps upstream's policy (l disabled on this driver).
   const bool allow_l = getenv("GGML_VK_ALLOW_L_TILE") != nullptr;
   device->mul_mat_l[i] = device->coopmat_support && (allow_l || device->driver_id != vk::DriverId::eAmdProprietary);
   ```
3. 重建 `bin/llama-finetune.exe`；用已存在的 `GGML_VK_FORCE_MM_TILE=2` 强制 l。

### 测量（三档，全部现成工具）

| 测量 | 命令 | 判据 |
|---|---|---|
| standalone | `GGML_VK_ALLOW_L_TILE=1 GGML_VK_FORCE_MM_TILE=2 tools/dx_diag.exe 5` 的 roofline 第一行 / `tools/mulmat_steady.exe vk 20` | 目标 ≤58 ms（≥1.5×） |
| 是否真的用上 l | `MMDBG` 的 `pipe=` 应为 `matmul_f16_aligned_2` 或对应 l 名字 | 必须是 l |
| 正确性 | `test-backend-ops test -o MUL_MAT -b Vulkan0` | 全绿 |
| 训练 | 默认路径 5ep md5 | 必须仍 `3136a022…`（env 未设） |
| 图内 | `GGML_VK_REPEAT_MM=248320 GGML_VK_REPEAT_MM_N=1` epoch 墙钟差分 | 增量 ≤100 ms |

### 决策

- **命中（standalone ≤58 ms 且图内增量 ≤110 ms）** → 落地为"仅当 k ≥ 65536 且 n ≤ 512 且
  l 变体已注册时启用"的条件选择，env 保留回退；然后按容差/逐位规则复验（BM/BN 变化不改变每个
  输出的 k 累加顺序，**预期 md5 逐位不变**，这点必须实测确认）。
- **不命中（≥75 ms）** → 记负结果，进入方案 B 的判定，不硬推。

### 风险

- l 变体在 AMD 专有驱动上曾被上游禁用，动机可能是**稳定性**（本机有 0x119 前科）。**首次运行只用
  standalone 短测，不要直接上长跑**；一旦驱动重置立即停、撤销 env 覆盖。
- 若 l 因 shared memory 检查（`ggml_vk_matmul_shmem_support`）本来就没注册，`FORCE_MM_TILE=2` 会
  clamp 回 m——用 `MMDBG` 的 `pipe=` 确认，别把"没测到"当成"测了没收益"。

---

## 3. 方案 B（半天）：k 循环本身

仅当方案 A 不命中时做。目标是把 §13.3 的因果再钉死一层。

1. 读 `mul_mm.comp` 的 k 循环：BK=32 写死、`shared` 双缓冲、每迭代 barrier 数、`coopMatLoad` 次数。
2. 做 **BK=64 的变体**（shader-gen 加一个编译参数，出新 pipeline，旧的不动），对比同形状。
   - 若 BK=64 明显更快（≥1.3×）→ 说明是"每迭代的同步/索引开销"占主导，可按 k 阈值选 BK；
   - 若无变化 → 说明是 coopmat 在这种长 K 下的固有吞吐，**直接收档，写负结果**。
3. 顺带确认 `l` 变体在 shader 层的 `WM/WN/WMITER`，看是否有更合适的组合（只读，不改）。

**这一档的产出即使全是负结果也有价值**：它给 HANDOFF 留下"dx 方向的 1.5 TFLOP/s 是硬件/驱动
特性"的最终判据，以后不必再翻。

---

## 4. 方案 C（2-4 天，**不建议**）：自研 B-stationary / 多累加器 shader

- 设计：一个 workgroup 覆盖 BM_eff=128-256 个 m 行、BN=32-64 列，B 切片常驻 shared，m 方向循环，
  保持 k 累加顺序不变（→ 逐位一致）。
- 预期：B 重读从 16× 降到 4-8×，若带宽确有贡献可到 40-60 ms。
- 但 §13.2 已证带宽不是主因（8.7 GB/s 远低于峰值），**所以这条大概率只能拿到 1.2-1.5×**，
  折到墙钟 1.5-2.5%。**投入产出不成立，除非方案 A/B 恰好都指向带宽。**

---

## 5. 与"图内 1.7× 惩罚"的关系（独立问题，别混在一起）

图内 143 ms vs standalone 87 ms 的 1.65× 差距**与 kernel 无关**（小图复现不出来、串行也仍在、
不降频、显存类型相同）。它值得单独立项，但现在**信息不足**：唯一已知的事实是"任何并发负载都会
让这个形状变慢 1.6-1.9×"（两个进程 131/162 ms；加 REPEAT 也递增）。

若方案 A 命中，这 1.65× 会按比例留在原地；若想再吃掉它，需要 GPU 计数器（本机没有 GPUPerfAPI
接入），或用二分法把训练图裁到最小可复现规模。**建议放到方案 A/B 之后再评估，不要先动。**

---

## 6. 红线与验收

- 禁 `git checkout/restore/reset`；撤销只用逆向 Edit；改前备份 `recover/dx-l-tile/`。
- 只构建 `bin/llama-finetune.exe bin/test-backend-ops.exe`；不整包 ninja；不杀 LSA 进程。
- 默认路径必须保持 5ep md5 `3136a022…`（env 未设时零行为变化）。
- 任何改动都先 standalone 短测，再图内，再长跑；出现 0x119 立即停并汇报。
- 负结果同样写进 PROFILE + HANDOFF（含对照表与已排除清单）。

---

## 7. 时点与决策点

| 时点 | 交付 | 你的决策 |
|---|---|---|
| +1 h | 方案 A 的 standalone 数字 + `pipe=` 确认 | **命中就落地（+3-4%），不命中就决定要不要做方案 B** |
| +0.5 天 | 方案 B 的 BK 结论 | 收档 or 进方案 C |
| +2-4 天 | （仅在你点头后）方案 C | —— |
