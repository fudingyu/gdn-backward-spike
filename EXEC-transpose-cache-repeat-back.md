# 执行文档：训练热路径优化（任务 1 冻结权重转置缓存 → 任务 2 REPEAT_BACK 并行归约）

> 交接对象：执行 Agent。本文档自包含，执行前不需要原会话上下文。
> 执行顺序强制：**先完成任务 1 并通过全部验收（含 md5 逐位一致门禁），才允许开始任务 2**。
> 融合 GDN 反传的 lane 并行重写是"下一条大线"，**单独立项，本文件不做**（见 §6）。

---

## 0. 工作区红线（任何一条违反即视为执行失败）

1. **禁止运行 `git checkout --`、`git restore`、`git reset --hard`**。此前发生过用这类命令销毁未提交工作的事故。撤销实验只能用"逆向 Edit"，且改前先备份到 `recover/`。
2. 改动保持**加法式**：不重构无关代码，不触碰 LSA 相关行。本 fork 是用户进行中的 LSA 工作区。
3. **不修改系统/用户环境变量**；只允许在单条命令前临时加 env 前缀（如 `GGML_...=1 ./xxx`）。
4. **未经用户要求不得 commit / push**。完成后保持工作区未提交状态并汇报。
5. 不读取、不复述任何 API key 明文。
6. 长任务（训练、整测）必须后台运行（run_in_background），防止阻塞。
7. 运行 exe 需 winlibs PATH 前缀（见 §2.3）；重建前先 `taskkill` 占用旧 exe 的进程。
8. iGPU 有 TDR 崩溃风险（0x119 VIDEO_SCHEDULER_INTERNAL_ERROR）：避免前台长循环压测；一旦驱动重置立即停止并汇报。
9. 汇报必须如实：测试失败贴原始输出；跳过的步骤写明；不确定的结论标注"未验证"。

---

## 1. 背景与目标

Qwen3.5-0.8B SFT 训练在 AMD 780M iGPU（Vulkan 后端）上运行。前几轮已完成：手写缺失的反传算子、OUT_PROD 寄存器分块优化（322→130 ms/epoch）、f16 平铺转置核（13→23.5 GB/s）。

当前剩余的两个明确热点：

| 热点 | 每 epoch 成本 | 本轮目标 |
|---|---|---|
| 冻结权重的 `cont(transpose(W))`（token_embd 46.8 ms + 18×qkv ≈ 22 ms，CONT 窗口合计 215.9 ms） | ~68 ms | 缓存后近零成本（首 epoch 付一次拷贝） |
| REPEAT_BACK 串行归约（54 个节点 × ~0.9 ms，"grad for g_last_exp_t-*"） | ~49 ms | 并行归约后 ≤ 8 ms |

**关键事实**：权重转置来自本 fork 自己的代码——MUL_MAT 反传的 src1 分支为了用 `mul_mat` 计算 `dx = W^T·grad`，主动执行 `ggml_cont(ggml_transpose(src0))`。曾验证 out_prod 替代路线慢 ~25×，所以保留转置路线，本轮直接把结果缓存起来。

**关键约束**：任务 1 是精确拷贝的复用，**训练结果必须逐位一致**（适配器 md5 = `bb7b357da6a01ae5b409fdda78f09834`）。任务 2 会改变求和顺序，**不再要求逐位一致**，改用容差验收。

---

## 2. 环境速查

### 2.1 目录

- llama.cpp fork 根目录：`C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp`
- 本 spike 工具/文档目录：`C:\MyData\Development\ZCode\gdn-backward-spike`
  - 必读：`HANDOFF-gdn-backward.md`、`NIGHT-REPORT-1119.md`（含 5ep 训练的准确命令、基线记录）
  - 备份目录：`recover/`（本轮新建 `recover/transpose-cache/`、`recover/repeat-back/`）
  - 现成 bench 工具参考：`tools/transpose_cmp.cpp`、`tools/outprod_bench.cpp`（含编译链接行）
- 热点代码位置（行号可能漂移，按符号再定位）：
  - `ggml/src/ggml.c` ≈7269-7289：`mm_via_transposed_weight`（MUL_MAT 反传 src1 分支，`ggml_cont(ggml_transpose(src0))` 就在这里）
  - `ggml/src/ggml.c` ≈7410-7413：TRANSPOSE 反传的 `cont(transpose(grad))` —— **grad 每步都变，不可缓存，不要动**
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` ≈6180：`ggml_vk_get_cpy_pipeline`（平铺转置核 `pipeline_cpy_transpose_tiled_16` 的选择逻辑）

### 2.2 基线（动手前必须先复现并记录）

| 项 | 基线值 |
|---|---|
| 5 epoch LoRA 适配器 md5 | `bb7b357da6a01ae5b409fdda78f09834` |
| 5ep 墙钟 | ~12.0 s（噪声大，仅参考；以 perf logger 节点级数据为准） |
| `test-backend-ops test -o CONT -b Vulkan0` | 93/93 |
| OUT_PROD 测试 | 71/71 |
| GDN grad 套件（Vulkan） | 23112/23112 |
| perf logger：token_embd CONT | 46.8 ms/次 |
| perf logger：qkv CONT | ~1.2 ms/次 × 18 |
| perf logger：REPEAT_BACK | 54 × ~0.9 ms ≈ 49 ms/epoch |

**第一步**：不改任何代码，先跑一遍上述全部基线（训练命令从 HANDOFF/NIGHT-REPORT 里找，**不要猜命令**；找不到就停下来问用户），把结果写进 `EXEC-REPORT` 的"基线"一节。后续所有对比以这份实测为准，不以本文档引用的数字为准。

### 2.3 构建与运行

```bash
# PATH 前缀（所有 exe 运行/构建命令都需要）
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"

# 构建（复用现有 build-vk，ninja）
cd /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp
ninja -C build-vk
```

- 若 `vulkan-shaders-gen.exe` 报 0xc0000139：把 winlibs 的 `libstdc++-6.dll`、`libgcc_s_seh-1.dll`、`libwinpthread-1.dll` 拷进 `build-vk/Release/`（exe 目录优先搜索，可覆盖陈旧 DLL）。
- 重建前 `taskkill` 掉占用 `test-backend-ops.exe` / 训练 exe 的进程。
- perf logger 用法：`GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_NODES=<输出文件路径> <训练命令>`。注意其总计含每节点时间戳/屏障开销（约 +40%），**只做相对归因，不做绝对 e2e 结论**。

### 2.4 已知 shader/build 陷阱（前几轮踩过的坑）

- `[[unroll]]` 需要 `#extension GL_EXT_control_flow_attributes : enable`。
- `out` 是 GLSL 关键字，不能当标识符。
- `(int)` 显式转换需要 `GL_NV_explicit_typecast`；用 uint 比较代替。
- 循环内数组式 unroll 会把累加器落进 Function 存储导致性能崩；要手写展开的标量累加器。
- `ggml_vk_dispatch_pipeline` 的 `wg_denoms` 会做除法：**dispatch elements 传原始维度，不要传 tile 数**。

---

## 3. 任务 1：冻结权重转置缓存

### 3.1 目标与范围

把 MUL_MAT 反传里 `ggml_cont(ggml_transpose(W))` 的结果按权重缓存复用，使稳态训练中这些 CONT 节点消失。

**只缓存"派生自非训练权重的转置"**。以下一律不缓存：
- 任何被标记为可训练参数的张量（LoRA A/B、全参训练中的所有权重）；
- 激活/梯度类张量（每步都变）；
- TRANSPOSE 反传里的 `cont(transpose(grad))`。

### 3.2 设计（推荐实现：capture-then-copy，全部用公开 ggml backend API）

核心思路：**不在图构建期强行把持久张量塞进 CONT 节点**（会踩 per-iteration context 生命周期、backend sched 兼容性两个大坑），而是：

1. **命中**：缓存里已有该权重的转置 → 直接返回缓存张量（图里连 CONT 节点都不建）。
2. **未命中**：走原路径建 `cont(transpose(src0))`，同时把 (src0, 该临时张量) 登记到 pending 列表。
3. **图计算完成后**：训练循环调用一次 `ggml_frozen_transpose_cache_after_compute()`，把 pending 的临时张量 `ggml_backend_tensor_copy` 进持久缓存张量并标记有效。每 epoch 每个权重只多付一次 D2D 拷贝。

缓存条目与键：

```c
struct transpose_cache_entry {
    const ggml_tensor * src;      // 键 1：源张量指针
    const void       * src_data;  // 键 2：src0->data（防 ABA）
    ggml_backend_buffer_t src_buf; // 键 3：src0->buffer（防换模型后指针复用）
    enum ggml_type     type;      // 键 4
    int64_t            ne[4];     // 键 5
    size_t             nb[4];     // 键 6
    ggml_tensor          * cached;  // 持久转置结果（own context + own backend buffer）
    ggml_backend_buffer_t buf;
    bool                 valid;    // 数据已填充
    bool                 pending;  // 已登记等待 after_compute 拷贝
    uint64_t             lru;      // 最近使用计数
};
```

规则：
- **启用开关**：env `GGML_CACHE_FROZEN_TRANSPOSES`，默认 **0（关）**。关闭时代码路径与现状完全一致。训练启动脚本/命令里显式设 1。
- **param 排除**：查清楚本 fork 标记可训练参数的机制（grep `ggml_set_param` / `GGML_TENSOR_FLAG_PARAM` / `is_param`，以实际代码为准），src0 是参数就直接不缓存。这是"绝不缓存 LoRA A/B"和"全参训练自动安全"的根保障。
- **pending 语义**：条目存在但 `pending || !valid` 时 lookup 返回 NULL（走原路径），避免梯度累积"先建多张图后计算"时读到未填充数据。
- **容量**：LRU，条目数上限 64、字节上限默认 1 GiB（token_embd ≈ 497 MiB + 18×qkv ≈ 227 MiB ≈ 724 MiB，留余量）。超限驱逐最久未用条目（`ggml_backend_buffer_free` + 从 cache context 释放）。
- **统计**：env `GGML_CACHE_FROZEN_TRANSPOSES_STATS=1` 时在 `flush/free` 时向 stderr 打印 hits/misses/bytes，便于验收。

### 3.3 实现步骤

1. **备份**：`ggml/src/ggml.c`、`ggml/include/ggml.h`（若改）等将改动文件拷到 `recover/transpose-cache/`（`.pre` 后缀）并记 md5。
2. **审计**：`grep -n "ggml_cont(ctx, ggml_transpose(" ggml/src/ggml.c`，逐一分类"权重侧（可缓存）/梯度侧（不可缓存）"。确认 `mm_via_transposed_weight` 的命中条件（f16/f32/bf16 连续 src0、`grad->ne[1]>=8`、`ne0*ne1>=64*1024`）——缓存严格嵌在这条已有条件之内，不放宽。
3. **新增缓存实现**（建议直接作为 ggml.c 内的 static 段 + ggml.h 里 3 个公开入口，避免动 CMake 源列表）：

```c
// ggml.h（公开 API，供训练循环调用）
void ggml_frozen_transpose_cache_set_backend(ggml_backend_t backend);
void ggml_frozen_transpose_cache_after_compute(void);   // 每次图计算后调用
void ggml_frozen_transpose_cache_flush(void);           // 清空（含释放 buffer）
void ggml_frozen_transpose_cache_free(void);            // 进程退出前
```

   内部：cache 专用静态 `ggml_context`（no_alloc）里 `ggml_new_tensor_4d(type, ne1, ne0, ne2, ne3)` 建持久张量；`ggml_backend_alloc_buffer(backend, nbytes)` 分配显存；手工设 `t->buffer / t->data`（参照 `ggml_backend_alloc_ctx_tensors` 的做法）；填充用 `ggml_backend_tensor_copy(tmp, cached)`。
4. **接入反传**：`mm_via_transposed_weight` 处改为：

```c
ggml_tensor * src0_t = NULL;
if (ggml_frozen_transpose_cache_active()) {          // env 开 && backend 已注册
    src0_t = ggml_frozen_transpose_cache_lookup(src0); // 命中返回缓存；未命中/待定返回 NULL
    if (!src0_t) {
        src0_t = ggml_cont(ctx, ggml_transpose(ctx, src0));   // 原路径
        ggml_frozen_transpose_cache_capture(src0, src0_t);    // 登记 pending
    }
} else {
    src0_t = ggml_cont(ctx, ggml_transpose(ctx, src0));
}
```

   命中返回的缓存张量在返回前把 `op` 复位为 `GGML_OP_NONE`、`src[0..2]` 清空，防止图遍历踩到上一轮图的悬垂 src 指针。
5. **接入训练循环**：找到 finetune/训练主循环（先读 HANDOFF 确认具体文件），在 backend 初始化后调用 `set_backend`；每次 `ggml_backend_graph_compute`（或 sched compute）之后调用 `after_compute()`；训练结束/模型卸载时 `flush()` + `free()`。
6. **构建** + 全量回归（见 §3.5）。

### 3.4 陷阱清单

- 缓存张量**绝不能**分配在 per-iteration 的图 context 里（会被随图释放）。必须放 cache 自己的静态 context + 自己的 backend buffer。
- 键里必须含 `data 指针 + buffer 指针`：防"模型卸载后新模型复用同一地址"的 ABA 错缓存。
- 梯度累积若"先建 N 张图再逐个计算"：pending 机制保证第二张图不会命中未填充条目（走原路径，仅慢一点，不会错）。
- 图构建是单线程的；若本 fork 存在多线程建图（大概率没有），加一把静态互斥锁再交付。
- backend 设备丢失/重置后缓存即失效——训练进程通常随之退出，不深究，但 `flush/free` 要能安全空跑。
- perf logger 里稳态 epoch 的 token_embd/qkv CONT 节点会**消失**（首 epoch 保留一次），对比时要说明这是预期。

### 3.5 验收标准（全部满足才算完成）

1. **env 关（默认）零影响**：不设 env 跑 5ep，适配器 md5 == `bb7b357da6a01ae5b409fdda78f09834`，墙钟/loss 与基线一致。
2. **env 开，LoRA 5ep 逐位一致**：md5 仍 == `bb7b357...`，loss 轨迹完全一致。
3. **性能**：perf logger 稳态 epoch 中 token_embd/qkv 的 CONT 节点消失；CONT 窗口合计 215.9 ms → **≤ 155 ms**；墙钟参考 ~12.0 s → ≤ 11.6 s（噪声大，作辅助指标）。
4. **参数排除生效**：编写最小验证（单测或在训练日志里打印）——被标记为 param 的张量 lookup 一律 miss。若训练工具有全参模式：env 开跑 1 epoch 全参，与 env 关的 1 epoch 全参结果**逐位一致**（因为参数全被排除，等于走原路径）。
5. **回归不破**：CONT 套件 93/93、OUT_PROD 71/71、GDN grad 23112/23112（以 §2.2 实测基线为准）。
6. **内存**：报告缓存实际占用字节数；训练全程无 OOM/驱动重置。
7. 统计开关输出 hits>0、misses==权重数（首 epoch 后不再增长）。

---

## 4. 任务 2：REPEAT_BACK 并行归约

> 前置：任务 1 全部验收通过。此项改变求和顺序，**验收从"逐位一致"切换为"容差一致"**。

### 4.1 现状

- 热点：54 个 REPEAT_BACK 节点（名如 `g_last_exp_t-*`），单节点 ~0.9 ms，合计 ~49 ms/epoch。
- 现有核是"每个输出元素一个线程、串行扫 ~16K 个源元素"。先在 `ggml-vulkan.cpp` 找 `case GGML_OP_REPEAT_BACK` 定位 kernel 与对应 `.comp` 文件，**读懂现有索引公式**（哪个维度是广播/reduce 维、shape `1 1 1 16` 具体指 src 还是 dst），再动手。**不要凭本文档的猜测写索引。**

### 4.2 设计

每输出元素一个 workgroup、块内树形归约（256 线程，shared memory 两段归约，无需 subgroup 扩展， portable）：

```glsl
// 伪代码骨架：真实索引以现有 repeat_back kernel 为准
const uint dst_idx = gl_WorkGroupID.x;              // 一个 workgroup 负责一个输出元素
float acc = 0.0;
for (uint i = gl_LocalInvocationID.x; i < REDUCE_LEN; i += gl_WorkGroupSize.x)
    acc += load_src(dst_idx, i);                    // 按现有核的展开公式
sh[gl_LocalInvocationID.x] = acc;
barrier();
for (uint s = gl_WorkGroupSize.x / 2u; s > 0u; s >>= 1u) {   // 树形归约
    if (gl_LocalInvocationID.x < s) sh[gl_LocalInvocationID.x] += sh[gl_LocalInvocationID.x + s];
    barrier();
}
if (gl_LocalInvocationID.x == 0u) dst[dst_idx] = sh[0];
```

- 派发：每输出元素 1 个 workgroup，`local_size = 256`。输出元素数很少（~16），并行度来自 workgroup 数 × 256 线程。
- 归约长度很小（< 256）时保留旧核（新核无优势）。
- env 门禁 `GGML_VK_REPEAT_BACK_PARALLEL`（默认 1，保留 0 供 A/B）。
- 注册三件套照旧：`vulkan-shaders-gen.cpp` 加 `string_to_spv`、`ggml-vulkan-types.h` 加 pipeline、`ggml-vulkan.cpp` 加 create_pipeline + elements 分支（**传原始维度，别传 tile 数**）。
- 累加一律 f32；若源是 f16，读入后转 f32 再加。
- 改前备份到 `recover/repeat-back/`。

### 4.3 验收标准

1. `test-backend-ops` 中 REPEAT / REPEAT_BACK 相关 grad 测试（Vulkan）全绿（套件本身是容差比较）。
2. GDN grad 套件（Vulkan）通过与基线相同数量（23112/23112 或以实测基线为准）。
3. 5ep LoRA：**逐 epoch loss 曲线与基线记录对比**，最大绝对差 ≤ 1e-3（或相对差 ≤ 0.1%）。适配器 md5 会变——把新 md5 记录为**新基线**写入 HANDOFF。
4. 性能：perf logger 中 REPEAT_BACK 合计 49 ms → **≤ 8 ms/epoch**。
5. 无其他套件回归（CONT/OUT_PROD 维持任务 1 完成时的水平）。

---

## 5. 总回归与交付

按顺序跑完并记录：

1. 基线复现（§2.2，未改代码前）。
2. 任务 1：env 关 5ep → env 开 5ep → 全参/param 排除验证 → 套件回归。
3. 任务 2：bench/单测 → 5ep 容差对比 → 套件回归。
4. 每步改代码前：备份到对应 `recover/` 子目录；只做加法式 Edit。
5. 交付物：
   - `EXEC-REPORT-transpose-cache-repeat-back.md`（基线实测、每项验收证据、perf logger 前后对比表、缓存统计、新 md5 基线、遇到的问题）。
   - `HANDOFF-gdn-backward.md` 追加一节（做了什么、新基线、如何开关）。
   - 工作区保持**未提交**；清理临时 gguf/中间产物。

---

## 6. 本文件不做（下一条线，单独立项）

- **融合 GDN 反传的 lane 并行重写**：现状行并行 ~873 ms/层、fused VK 38 s/epoch vs 分块默认 ~2.4 s/epoch。方向是照 `gated_delta_net.comp` 的 `LANES_PER_COLUMN=32` + `subgroupAdd` 模式重写 `gdn_back_dscan/states`，目标 50–100 ms/层。工作量大（2–4 天），bench 入口 `tools/gdn_back_bench.exe vk 128 16 16 256 1 1`。默认路径保持分块。
- MUL_MAT 尾部长尾调优、transposed-A mul_mat（可彻底消灭转置物化，但改动面大）。

---

## 7. 汇报格式（最终输出给用户）

```
任务1：完成/受阻。md5=（env off / env on 两个值）；CONT 窗口 X→Y ms；缓存 X MiB，hits/misses=…；回归：CONT 93/93、OUT_PROD 71/71、GDN 23112/23112。
任务2：完成/受阻。REPEAT_BACK X→Y ms；5ep loss 最大偏差 Z；新 md5=…；回归同上。
改动文件清单（含新增）；备份位置；未提交说明；遗留风险。
```

遇到与本文档假设不符的代码现实（例如训练循环不是逐图 build+compute、找不到 `mm_via_transposed_weight`、param 标记机制对不上），**先停下来在汇报里说明，不要强行硬改**。
