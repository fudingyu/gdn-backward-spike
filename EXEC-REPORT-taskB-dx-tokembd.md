# EXEC-REPORT：任务 B — dx tok_embd 大 K GEMM 细查

执行时间：2026-11-20。执行者：执行 Agent（按 EXEC-MANUAL-next-optimizations.md §3）。
工作区：`C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp`（未提交）。
备份：`gdn-backward-spike/recover/taskB-mm/`（ggml-vulkan.cpp.pre md5 `8d9a369e…` + md5.txt）。

## 0. 结论

按手册四步实验清单全部执行完（实验 4 按门槛跳过）。**无赢面**：dx tok_embd 75-86 ms 的
2× 差距不是 tile 选择、不是 coopmat 路径、不是 shader 结构可调参数能解决的——selector 已选中
本机唯一最优变体，coopmat 路线已是最快，KHR k-loop 结构健康。该热点列为**本机硬件特性下的
已知边界**，不再深入（符合 §6 排除清单精神：全局 GEMM shader 高危改动且收益不确定）。

## 1. 代码改动（加法式调试开关，默认关闭）

文件：`ggml/src/ggml-vulkan/ggml-vulkan.cpp`（唯一生产代码改动）。
新增 `ggml_vk_force_mm_tile_idx()`（读 `GGML_VK_FORCE_MM_TILE`，static 一次）与
`ggml_vk_pick_mm_tile_idx()`，两个 `ggml_vk_guess_matmul_pipeline*map` 统一走它。
env 未设置时 `idx=-1` 完全沿用原 selector；仅非-id matmul 生效；idx 越界 clamp 到 size-1。
改前 md5 `8d9a369e2eb27b7ac4b3c981b9346eda`（备份 `.pre`）。

## 2. 设备/代码事实（先摸清再实验）

- 设备：`AMD Radeon 780M Graphics (AMD proprietary driver)`，warp 64，**matrix cores: KHR_coopmat（非 coopmat2）**，shared mem 32768 B。
- dx tok_embd 形状：A=F16 [k=248320, m=1024] 连续（转置缓存），B=F32 [k, n=256]，`PREC_F32` → f16acc=false → 走 `matmul_f16_f32_cm1` + `tc_mm`。
- **本机只注册 s/m 两个 tile 变体**：`mul_mat_l[i] = coopmat_support && driver_id != eAmdProprietary`（4847 行）→ AMD 专有驱动禁 l；`filter_tc` 只放行 s(0)/m(1)。手册所说的"多个 BM/BN/BK 变体"在 780M 实际只有 2 个。
- 非 coopmat2 selector（2866 行）：`m>32 && n>32 && size==2 → return 1` → **dx tok_embd 已选中 m 变体（idx1）**。

## 3. 实验与结果

### 实验 1：tile 变体强制扫描（`GGML_VK_FORCE_MM_TILE`）

工具 `tools/mulmat_steady.exe vk 20`，逐变体抓 dx tok_embd / fwd lm_head 稳态（20 iter，5 warmup）：

| 变体 | dx tok_embd k=248320 | fwd lm_head k=1024 | dx qkv k=6144 | checksum(dx) |
|---|---|---|---|---|
| 默认 selector（→m） | 75.715 ms | 39.075 ms | 1.833 ms | 325258679.809204 |
| FORCE idx0 (s) | **138.750 ms**（慢 1.8×） | 67.307 ms | 2.392 ms | 325258679.809204 |
| FORCE idx1 (m) | 74.741 ms | 38.903 ms | 1.821 ms | 325258679.809204 |
| FORCE idx2 (l，未注册→clamp m) | 75.967 ms | 38.575 ms | — | 325258679.809204 |

- **无变体 <45ms 目标**；默认 selector 选中的 m 就是最优。checksum 全等 → 求和顺序不变。
- 日志：`mm_tile_{default,s0,m1,l2,5}.log`。
- 注：工具末尾 `verify_case` 的 viewA 分支触发 `GGML_ASSERT(!ggml_is_transposed(a))`（ggml.c:3416，§1.5 已知 transposed-A 被拒），故 EXIT=127；**计时数据在 assert 前已全部打印，不受影响**。

### 实验 2：scalar 路线探针（`GGML_VK_DISABLE_COOPMAT=1`）

matrix cores 变 `none`，走 scalar/subgroup matmul：

| 形状 | coopmat（默认） | scalar | 比值 |
|---|---|---|---|
| dx tok_embd | 75.7 ms | **82.1 ms** | 慢 8% |
| fwd lm_head | 39.1 ms | **51.2 ms** | 慢 31% |

- **假设证伪**：coopmat 在超大 K 没有退化，它已是该硬件最快路径。日志 `mm_scalar.log`。

### 实验 3：KHR matmul shader k-loop 结构审查（人读 `mul_mm.comp`）

- f16/f32 路径 `BK=32` 硬编码（172-174 行）；k-loop（341 行）每轮处理 BK=32；coopmat 内层
  368 行 `for(i=0; i<BK; i+=TK)`，TK 来自 warptile 第 10 字段 `tk=device->coopmat_k`（硬件 KSize，780M KHR coopmat 16×16×16 家族）。
- 每轮 k：load_a/load_b 各 BM/BN×loadstride 次全局→shared 拷贝 + barrier + `coopMatLoad`×TM×TN + `coopMatMulAdd`；结构健康、有 shared 复用，无冗余。
- 对比 fwd（k=1024）：同样 shader，fwd 3.5 TFLOP/s vs dx 1.86。差异来自 **work 分解**：dx 只有 64 个 tile（16×4），fwd 有 15520 个；dx 每 CU 扛 ~7760 次 BK 迭代（248320/32），延迟隐藏不足。
- 可调参数审查：BK 是 `#define` 硬编码，改它属**全项目共用 GEMM shader 的高危改动**（§6 排除项），且 shared mem 已 40KB 附近（上限 32768 B 需核对 spec），无证据表明增大 BK 有收益；不改。TK 由硬件 coopmat_k 决定，不可软件调。
- 结论：k-loop 结构无 bug、无可低风险调整的参数；2× 差距是 work 分解 + 超大 K 的硬件特性，split_k 已证伪"加并行度"路线。

### 实验 4：手工两段 k GEMM+ADD

**跳过**（手册门槛：仅当实验 1/3 发现 reduce 或调度层面的具体原因才做）。三段实验均未提供此类原因；
split_k=2（GGML_VK_FORCE_SPLIT_K）已隐式测过等效物（86.4→83.1 ms，无改善）。如实记录跳过。

## 4. 双轨验收

- **md5 轨**：FORCE_MM_TILE 开关默认关闭下重编后 5ep = `3136a02269be43e62d2a5b6fd49aeec6` 逐位一致；loss 0.16780/0.15815/0.14929/0.13196/0.10950 全等。✓
- **容差轨**：本任务未改求和顺序（仅加默认关闭的调试开关），无数值漂移，无需启动容差轨。所有变体 checksum 逐位相等即为证。

## 5. 改动文件清单 / 备份 / 未提交

- `ggml/src/ggml-vulkan/ggml-vulkan.cpp` — 新增 FORCE_MM_TILE 调试开关（默认关闭，加法式）。
- 备份：`recover/taskB-mm/ggml-vulkan.cpp.pre` + `md5.txt`。
- 报告/日志：`EXEC-REPORT-taskB-dx-tokembd.md`、`mm_tile_*.log`、`mm_scalar.log`、`debug_coopmat.log`、`build_taskB_{switch,tool}.log`。
- **全部未提交**。撤销开关：逆向 Edit 删 `ggml_vk_force_mm_tile_idx`/`ggml_vk_pick_mm_tile_idx` 两个 helper 并还原两个 guess 函数即可。
