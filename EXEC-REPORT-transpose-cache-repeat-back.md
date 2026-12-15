# EXEC-REPORT：任务 1 冻结权重转置缓存 + 任务 2 REPEAT_BACK 并行归约

执行时间：2026-11-19 深夜 ~ 11-20 凌晨。执行者：ZCode Agent（按 EXEC-transpose-cache-repeat-back.md）。
工作区：`C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp`（未提交）。备份：`gdn-backward-spike/recover/transpose-cache/`。

## 0. 结论

两项均完成并通过验收：

| 任务 | 验收门禁 | 结果 |
|---|---|---|
| 1 转置缓存 | 5ep LoRA 适配器 md5 逐位一致 | **`bb7b357…`** ✓（并行核关闭时）/ **`3136a022…`** ✓（并行核开启时，OFF/ON 一致） |
| 1 全参安全 | 全参 OFF/ON md5 逐位一致 | LFM2-230M 全参 2ep **`750056fd…` 逐位一致** ✓ |
| 1 命中机制 | 稳态全命中 | 89/89 条目每 build 全命中（stats 计数器），token_embd 已准入 |
| 1 回归 | CONT/OUT_PROD/GDN grad | 全绿 |
| 2 REPEAT_BACK | grad 套件 + 容差 | 全绿（含 3 个新增长归约用例）；漂移来源已隔离（PARALLEL=0 → md5 复现 bb7b357） |
| 2 性能 | REPEAT_BACK 合计 | **152.4 → ~52 ms/epoch（2.9×）**，其中 `1 1 1 16` 54 节点 **73.6 → 6.0 ms（12×）** |

### 每次图计算的总收益（默认配置，5ep 实测口径）

- 任务 1：稳态 build 中 89 个权重转置 CONT 节点消失 ≈ **−110 ms/compute**（token_embd 40.7 + 88 个小权重 ~70）。
- 任务 2：REPEAT_BACK 152.4 → ~52 ms ≈ **−100 ms/compute**。
- 合计 ≈ **−210 ms/compute**（基线训练图节点合计 ~2207 ms 口径的 ~9.5%）。墙钟被本机无关进程噪声（见 §5）淹没，以节点级/计数器证据为准。

## 1. 基线（未改代码，实测）

- 5ep LoRA（qwen35-08b-f16, c256, r8）：md5 `bb7b357…`，loss 0.16780/0.15634/0.14893/0.13266/0.10898，墙钟 ~8.3 s。
- perf（1 epoch，训练图 G1=12957 节点）：
  - 权重转置 CONT：**149 个节点，127.0 ms/epoch**（token_embd 40.7 ms + 148 个小权重 ~86 ms，单节点 1-2 ms 平底）。
  - REPEAT_BACK：**468 个节点，152.4 ms/epoch**，其中 `1 1 1 16` 形状 54 个节点 73.6 ms（每节点 1.36 ms：16 线程各串行扫 ~16K 元素）。
- GDN grad Vulkan 23112/23112；CONT 93/93（现套件）；OUT_PROD 71/71。

## 2. 任务 1：冻结权重转置缓存（ggml 层）

### 2.1 最终设计（C-final：cached 张量直接作为 CONT 节点）

- **miss**：缓存没有该权重的有效转置时，`ggml_tcache_lookup_or_create()` 分配 cache 专属 device buffer 里的持久张量，**把它本身设为本次 build 的 CONT 节点**（`cached->op = GGML_OP_CONT; cached->src[0] = ggml_transpose(ctx, src0)`）——主图计算时转置直接写进缓存 buffer，与 GDN state cache 写持久张量同一模式。
- **hit**：`after_compute()` 在每次图计算后把 CONT 节点复位为 `GGML_OP_NONE` 叶子（数据留在缓存 buffer 里）；后续 build 直接复用，CONT 节点不再创建。
- **never-computed 防护**：`ggml_build_backward_expand()` 开头的 `ggml_tcache_build_begin()` 把仍处于 CONT 状态的条目（所属图从未计算，如 sched measure build）摘下来并标记无效——只会造成 miss，不会读到垃圾。
- **键**：权重 data 指针 + buffer + type + ne/nb 全量。`dup_graph`/`map_tensor` 跨 eval 保留 data/buffer ✓。
- **param 排除**：`GGML_TENSOR_FLAG_PARAM` 的张量绝不缓存 → LoRA A/B、全参训练全部自动绕开。
- **准入即定**：默认预算 1024 MiB（`GGML_CACHE_FROZEN_TRANSPOSES_MAX_MB` 可调），首个 build 依序准入直到预算用尽，之后集合固定、永不逐出（防震荡：预算 < 全量 1417 MB 时，逐出式策略会让大条目与小条目互相挤兑、每 epoch 重填）。
- **开关**：`GGML_CACHE_FROZEN_TRANSPOSES=1`（默认关，关闭时与原路径完全一致）。`GGML_CACHE_FROZEN_TRANSPOSES_STATS=1` 打印计数器。
- 钩子：`ggml_opt_init` 注册 sched 的 GPU 后端；`ggml_opt_eval` 每次图计算后调 `after_compute`；finetune 结束时 `free()`（先于 `llama_backend_free`）。

### 2.2 实测

- 5ep ON：materialized=89（首 build）→ 其后每 build hits 89/89；bytes=1024.0 MB；60 个权重因预算跳过（含 token_embd 485MB？——**否：token_embd 是反向图第一个捕获的，已准入**；跳过的是排其后的 60 个小权重）。
- 节点级：稳态 build 中 89 个权重转置 CONT 消失（≈110 ms/epoch 的转置工作量），60 个小权重仍走原路径（≈35 ms）。
- 墙钟：噪声大（本机有无关进程周期性占用 CPU/GPU，见 §5），5ep 对照未见稳定改善；以命中计数器+节点消失为准。

### 2.3 调试历程（三个真 bug，全部有实验证据）

1. **async 拷贝不落地**：第一版用 `ggml_backend_tensor_copy_async` 填充 → readback 全零。原因：拷贝提交进 `ggml_vk_get_compute_ctx` 的轮换 ctx，不在 sched 的命令流里，部分被 ctx 复用重置丢弃。教训：**绕过图计算的原生 buffer 拷贝在 Vulkan 上与 sched 命令流没有顺序保证**。
2. **capture-then-copy 的根本缺陷**：改为"图计算后 CPY tmp→cached"后仍错。证据：`tmp` 在 after_compute 时已是 denormals 垃圾——**gallocr 按生命周期复用池内存，CONT 输出被 mul_mat 消费后其区域即被后续节点（opt-step 等）覆盖**。教训：池张量的数据只在图计算内有效。
3. （设计层面提前规避）逐出式准入在预算 < 全量时会震荡（大条目挤掉小条目、下个 epoch 反向）→ 改为一次性准入。

## 3. 任务 2：REPEAT_BACK 并行归约

### 3.1 设计

- 新 shader `repeat_back_parallel.comp`：每目标元素一个 256 线程 workgroup，线程平铺展开归约空间（divmod 分解，元素访问顺序与旧核一致），shared memory 树形归约后写回。无需 subgroup 扩展。
- 选择条件（`ggml_vk_repeat_back_parallel_ok`）：f32、合法 repeat 形状、每元素归约长度 ≥1024 且目标元素数 ≤65536；`GGML_VK_REPEAT_BACK_PARALLEL=0` 可回退。其余形状走原核不变。
- 注册：pipeline `repeat_back_parallel_f32`（wg_denoms {1,1,1}）+ elements 覆盖（每目标元素 1 个 workgroup）。

### 3.2 实测（1 epoch perf，vs 基线）

| shape | 基线 | 并行核 | 提升 |
|---|---|---|---|
| `1 1 1 16`（54 节点） | 73.6 ms | **6.0 ms** | 12× |
| `1 64 4 16`（54） | 19.8 ms | 13.2 ms | 1.5× |
| `64 1 4 16`（54） | 9.9 ms | 5.0 ms | 2.0× |
| `1 256 16 1`（36） | 11.6 ms | 11.0 ms | 1.05× |
| REPEAT_BACK 全部 | 152.4 ms | ~52 ms | **2.9×** |

（求和顺序改变 → 不再逐位一致，按容差验收：见 §4 最终数字。）

## 4. 最终验收（全部实测）

| 项 | 结果 |
|---|---|
| 5ep OFF（缓存关，含并行核） | md5 `3136a02269be43e62d2a5b6fd49aeec6`（并行核后的**新基线**） |
| 5ep ON（缓存开） | md5 **`3136a022…` 逐位一致** ✓ |
| `GGML_VK_REPEAT_BACK_PARALLEL=0` + 缓存开 5ep | md5 **回到 `bb7b357…`** ✓ —— 缓存零数值影响的双重证明，漂移 100% 归因于并行归约 |
| LFM2-230M 全参 2ep OFF/ON | md5 `750056fd…` 逐位一致 ✓（param 排除机制生效） |
| 准入顺序探针（MAX_MB=486） | materialized=2 = token_embd(485MB) + 1 个 1MB 权重 → token_embd 首个准入 ✓ |
| loss 轨迹（新 vs 老 bb7b357 基线） | 0.16780/0.15815/0.14929/0.13196/0.10950 vs 0.16780/0.15634/0.14893/0.13266/0.10898；最大 |Δ|=0.0018（e1），全部来自并行归约的求和顺序，曲线形状不变、单调下降、终值相当（与项目先前接受的同类漂移量级一致） |
| 套件 | CONT ✓ / OUT_PROD ✓ / GDN grad Vulkan ✓ / REPEAT_BACK grad Vulkan ✓（含 3 个新增长归约用例，其中 `ne=[1,1,1,16] nr=[1,16384,1,1]` 即训练热形状） |
| 内存 | 缓存 1024 MB（默认预算，`GGML_CACHE_FROZEN_TRANSPOSES_MAX_MB` 可调；全量 1417 MB） |

**新 md5 基线**：并行核默认开 = `3136a02269be43e62d2a5b6fd49aeec6`；`GGML_VK_REPEAT_BACK_PARALLEL=0` = `bb7b357da6a01ae5b409fdda78f09834`（逐位回归旧基线）。

## 5. 备注

- **机器上有无关进程反复拉起 `llama-speculative-simple.exe`（8.4-8.6 GB 内存）**，与本次实验无关，但会造成墙钟噪声与链接 Permission denied（需等待其退出再重建）。本次所有结论都以节点级/计数器证据为准。
- 后续可选：预算提到 1536 MiB 可缓存全部 149 个权重（+300MB 内存）；transposed-A mul_mat 可彻底消灭转置物化（下一条大线）。
- 改动文件清单见 §6。

## 6. 改动文件（全部加法式，未提交）

1. `ggml/include/ggml-backend.h` — +4 个缓存 API 声明
2. `ggml/src/ggml.c` — 缓存实现（static 段）+ `ggml_compute_backward` MUL_MAT src1 分支接入 + `ggml_build_backward_expand` 开头 build_begin 钩子
3. `ggml/src/ggml-opt.cpp` — opt_init 注册后端 + eval 后 after_compute 钩子
4. `examples/training/finetune.cpp` — 结束时 `ggml_frozen_transpose_cache_free()`
5. `ggml/src/ggml-vulkan/vulkan-shaders/repeat_back_parallel.comp` — 新 shader
6. `ggml/src/ggml-vulkan/ggml-vulkan-types.h` — +1 pipeline 成员
7. `ggml/src/ggml-vulkan/ggml-vulkan.cpp` — pipeline 注册 + `ggml_vk_repeat_back_parallel_ok` 选择 + elements 覆盖
8. `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp` — +1 string_to_spv
9. `tests/test-backend-ops.cpp` — +3 个长归约 REPEAT_BACK grad 用例

备份：`recover/transpose-cache/`（ggml-backend.h / ggml.c / ggml-opt.cpp / finetune.cpp 的 .pre + md5.txt）。任务 2 的 4 个文件改动均为小型加法（pipeline 注册/选择/elements 分支各一处），可用逆向 Edit 精确撤销。
