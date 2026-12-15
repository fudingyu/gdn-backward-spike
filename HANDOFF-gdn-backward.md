# GDN Backward Spike — 交接（2026-11-18）

## 一句话状态
llama.cpp fork（QoderTest\lsa_stage2_gpu\llama.cpp，0.9.0/cd959ba）GDN 训练链 backward 已全部补齐并通过
CPU+Vulkan 双后端 test-backend-ops grad 闸门；CPU 端到端 finetune 烟测 loss 递降；Vulkan 全参 finetune
被 780M DeviceLocal 堆（7.93 GiB）卡死——出路是 LoRA 训练 API（P6）。

## 权威记忆
Qoder 侧 memory\project-gdn-backward-spike.md（本文件的镜像+更新版），含全部坑清单。

## 本次会话两大真 bug（均已修+独立复现验证）
1. ssm_conv_back_x.comp 无符号下溢：`max(0u, o+1u-n_t)` 在 o+1<n_t 时回绕 → grad_sx 全零。
   修复：`(o+1u >= n_t) ? (o+1u-n_t) : 0u`。
2. 两条 back pipeline wg_denoms {32,32,1}/{64,1,1} 与 LocalSize 1×1×1 纯 GlobalInvocationID
   索引错配 → dispatch 压成 1 workgroup 只算 1 invocation。修复：wg_denoms {1,1,1}。
   验证：raw Vulkan 探针（probe_vk_raw.cpp，绕过 ggml 直接喂 SPIR-V）修复前 o=0 写 0/o=1 写 33，
   修复后 22/33 全对；66×2048×4 大形状 sweep 0 bad。

## 其他关键修复/发现
- mem_hybrid::set_input 缺 self_k_idxs/self_v_idxs buffer 判空（training 图跳过 cpy_k 时
  idxs 不分配 → NULL 解引用 crash）——补上与 attn_kv 相同的 guard（llama-graph.cpp:1279 区）。
- opt_init 接线：fused_gdn_ch/fused_gdn_ar=false（禁 FA 同款日志），训练图走 chunked 组合链。
- 上游测试 gap 逐个补：xielu 无 backward→除名；FILL backward 是有意 no-op→grad_expect={0}；
  SOLVE_TRI 对角 floor 0.1→1.0（0.1 时逆 1e5 超 Vulkan f32 matmul 的 f16 输入 range
  →间歇 NaN，上游 RDNA3+ dot2 路径 OpFConvert 输入 tile 到 f16，|x|>65504→inf/NaN，
  CPU 干净）；OPT_STEP_SGD 补进 eval_grad 排除表（上游只排除 ADAMW）；GDN_CHUNKED maa 2e-2。
- CPY-family SUM 包装行 MAA 1.2e-4~7.3e-4 vs 默认 1e-4 = f32 FD 舍入噪声，非规则错。

## P5 硬边界（已定性）
vulkan.hpp 实测 780M：heap0 host 3.97 GiB + heap1 DeviceLocal 7.93 GiB，maxAlloc 2048 MiB。
全参 f32 finetune：weights 2.8 + grads 2.8 + AdamW m/v 5.6 = 13.5 GiB ≫ 7.93；SGD 7.9 ≈ 边缘
（256KB 分配即 OOM）。248k 词表 CE 栈再 +0.6~1.9 GiB。-ot emb→CPU 仍超。
出路（P6）：LoRA 训练 API（joelteply #30085 已有 Qwen3.5-0.8B 实战）/ fused CE / bf16 grads。

## P6.1 LoRA 训练（2026-11-18，已完成并双后端实测）

**为什么**：全参 f32 AdamW 要 13.5 GiB，780M 只有 7.93 GiB。LoRA 冻结基座 → 没有 base 的
grads/m/v，只剩适配器（rank 8 → 6.3M 参数 / 25 MB）+ 前反向激活。

**新 API（fork 内，全部加法式）**：
- `llama_adapter_lora_create_training(model, rank, alpha, targets)`（llama-adapter.h/.cpp + llama.h）
  - 遍历 `model->tensors_by_name`，取走 `build_lora_mm()` 能触达的 2-D 权重；
    排除 token_embd/rope_freqs/`*conv1d.weight`（不是 matmul）；默认再排除 output.weight
    （lm_head 的 delta 会物化整个 [248320, n_tokens] 张量，太贵；`--lora-targets "*"` 可打开）
  - a = [k_in, rank] ~ U(-1/√k_in, 1/√k_in)，b = [rank, n_out] = 0（起点=基座，严格 no-op）
  - 两个张量 `ggml_set_param`；按基座权重的 buft 建 per-buft ggml ctx + 一个 buffer
- `llama_adapter_lora_save(adapter, path)`：写标准 adapter GGUF（general.type=adapter /
  general.architecture / adapter.type=lora / adapter.lora.alpha + `{base}.lora_a|b`），
  数据用 `ggml_backend_tensor_get` 取回，元信息张量 + `gguf_set_tensor_data`
- `llama_opt_param_filter_none`：让 `llama_set_param` 一个基座权重都不标（只留适配器的 PARAM）
- `llama-finetune` 新参数：`--lora-r N`（0=全参）、`--lora-alpha`（0=2r）、`--lora-targets`
  （逗号分隔名字片段，`*`=全部）。结束时自动存适配器而不是整个模型

**实测（CPU，f32 基座 2.81 GiB，c=512，lr 1e-5，2ep）**：train 0.25578→0.24785、val 0.37401→
0.37082、适配器 25.2 MB；`llama-completion --lora lora_cpu_out.gguf` 加载成功（形状校验过，
exit 0）。注意 llama 库的 INFO 日志被示例默认 WARN 级过滤，看不到 "loaded N tensors" 正常。

**实测（780M Vulkan，f16 基座 1.41 GiB，c=256）**：单 shard 4 epochs / lr 1e-4 →
loss **0.16780 → 0.15659 → 0.14725 → 0.13236**（单调降，32 s/epoch）；lr 1e-3 会发散
（同配置 3 epochs：0.49 → 0.61 → 12.4）。6 个 shard 的 epoch 也能跑完并存适配器 25.2 MB。

**性能：发现并修掉一个大头（6.1×）**
- 现象：c=256 一个 batch（256 token）要 210 s。
- 诊断：`GGML_SCHED_DEBUG=2` + 节点归属统计 → 29500 个节点里 **1019 个 OUT_PROD 被派到 CPU**，
  sched 切成 **1691 个 split**，每个 split 一次设备同步 + 拷回。
- 根因：Vulkan `supports_op(OUT_PROD)` 要求 src0/src1 都 `ggml_is_contiguous`，而 mul_mat 反传
  `ggml_out_prod(src1, grad)` 喂的是 delta-net chunked 链的 **view**（`k_cumdecay (view)` 等）。
  但 `out_prod.comp` 本来就是按 nb 步长索引两个操作数的（misalign 走 `init_pushconst_tensor_offsets`），
  连续性限制是多余的。
- 修复：`ggml-vulkan.cpp` supports_op OUT_PROD 只保留类型检查（f32×f32→f32），去掉两条 contiguous。
- 结果：210 s → **32 s/batch（6.1×）**，且 6 个 shard 的 loss **逐位相同**（证明 Vulkan out_prod 与
  CPU 回退数值等价），`test-backend-ops test -o OUT_PROD -b Vulkan0` 71/71 过。
- 残留：还有 183 个 OUT_PROD + 36 GET_ROWS 在 CPU（`token_embd.weight` 在 Vulkan_Host buffer，
  GET_ROWS 连带把尾层拉回 CPU），402 splits；再往下的收益要动 embedding 放置/GET_ROWS Vulkan 化。

**速度对比（同一份数据、c=256、256 token/batch，均单独运行无并发）**

| 配置 | 每 batch | 折算 tok/s |
|---|---|---|
| CPU LoRA（f32 基座，8 线程） | 6-7 s | ~40 |
| CPU 全参（f32 基座） | 16 s | ~16 |
| 780M Vulkan LoRA（f16 基座） | 32 s | ~8 |
| 780M 推理 pp（fused GDN，对照） | — | 1771 |

注：更早记录的 CPU 全参 178 s/batch（c=512）是**在 grad 全量闸门跑批同时进行**时测的，别再用那个数。

**结论（2026-11-18 口径，已被 11-20/21 优化部分推翻）**：当时 0.8B + c≤256 确实 CPU 更快
（LoRA 5×、全参 2×）——Vulkan 侧被 ~30k 个小算子的 dispatch 开销压住（每节点 ~1 ms）。
**2026-11-21 更新**：经 async 提交（−20%）、f16 OUT_PROD 默认、OUT_PROD block4+K 展开、
SSM_CONV_BACK w pass、dx tok_embd 128×128 大 K tile、冻结转置缓存等一整轮优化后，
**本机 780M LoRA 已达 282 tok/s（~908 ms/步，c=256），反超 CPU ~53 tok/s 的 5.3×**；
md5 闸门（toy_one 5ep `3136a022…`）逐位通过，HARP 真实数据（pilot_v8 渲染文本）训练/
生成/协议评测三链冒烟全过。**"LoRA 在 iGPU 上能跑但不划算"的旧结论不再成立**；
全参 f32 AdamW（~14 GiB）仍是 16 GiB 机器的主菜，本机 7.93 GiB 堆放不下。

**780M 内存边界（更新）**：c=256 通过；~~c=512 反向图 OOM~~ **c=512 已可跑通**（11-20 复测
峰值 6.53 GiB；OUT_PROD 修复+gallocr 生命周期复用后内存格局已变），但吞吐与 c=256 持平
（有缓存时还慢 8%），**推荐档位仍是 c=256**。
16 GiB iGPU 机器跑 c=512 无压力。

**坑（新）**：`-c 128` 会被抬到 n_ctx=256、`-c 384` 被抬到 512（fork 按 256 取整），于是
`n_ubatch != n_ctx` → `cparams.training=false`（k/v 不吃梯度），且训练图容量按非训练估算 →
`ggml.c:7659 GGML_ASSERT(n_nodes < size)` 或 `llama-context.cpp GGML_ASSERT(n_ctx_train % n_batch == 0)`。
**finetune 必须 `-c == -b == -ub` 且取 256 的整数倍**（780M 上就是 256）。另外
`graph_max_nodes` 的 LoRA 节点预算原来只加在非 arch-specific 分支里（Qwen3.5 走专用分支），已移出；
训练倍率保持 ×4。

## 命令备忘
- 闸门：`test-backend-ops.exe grad -o "<family>"`（CPU 与 build-vk 双份；exe 需 winlibs PATH 前缀）
- CPU 全参 finetune 烟测：`llama-finetune.exe -m qwen35-08b-f32.gguf -f toy_train.txt -c 512 -b 512
  -ub 512 --epochs 2 -lr 1e-5 -t 8 -ngl 0 -o ft_cpu_out.gguf`（-o 必须显式）
- **CPU LoRA**：同上 + `--lora-r 8 -lr 1e-3 -o lora_cpu.gguf`（LoRA 用 1e-3 量级，不是全参的 1e-5）
- **Vulkan LoRA（780M 实测可行）**：`llama-finetune.exe -m qwen35-08b-f16.gguf -f toy_train.txt
  -c 256 -b 256 -ub 256 --epochs 3 --val-split 0 -lr 1e-3 -t 8 -ngl 99 --lora-r 8 -o lora_vk.gguf`
  → 32 s / 256 token batch（修 out_prod 前 210 s）；~~c=512 超 7.93 GiB 堆~~
  （11-20 更新：c=512 已可跑通，峰值 6.53 GiB，但吞吐持平，仍推荐 c=256）
  **（11-21 更新：当前默认栈实测 ~908 ms/batch = 282 tok/s，为上数 1/35；用
  HANDOFF-real-model-run.md §2 的推荐命令与 md5 闸门复核。）**
- 加载/推理验证适配器：`llama-completion.exe -m <base> --lora <adapter.gguf> -p hi -t 8`
- f32 模型：qwen35-08b-f32.gguf（2.81 GiB，Q8_0 --allow-requantize → F32）；
  f16 基座：qwen35-08b-f16.gguf（1.41 GiB，`llama-quantize --allow-requantize ... F16`）
- 重编译前先 taskkill 持锁进程（linker Permission denied）

## P6 候选（按价值排序；2026-11-21 状态刷新）
1. ~~LoRA 训练 API 移植~~ **已完成**（见 P6.1；780M 上 c=256 可训，16 GiB 机器 c=512+）
2. ~~fused GATED_DELTA_NET_BACK Vulkan kernel~~ **已完成（P6.3/P6.3.2/P6.4）**；但账本级
   复核确认 GDN 全链 <100 ms/step（<8%），fused 后向**不再作为性能项推进**（保留 opt-in）。
   "训练 8 tok/s vs 推理 1771"的旧差距口径已过时：当前默认栈 **282 tok/s**（c=256），
   瓶颈已转移到 dx tok_embd GEMM（128×128 tile 已修，−9%）、elementwise 流量（57 GB/s
   硬底）与 9.3k 节点结构（详见 ANALYSIS-new-directions.md / PROFILE-1120-steady.md）。
3. ~~fused CE（放行 c=512/768）~~ **动机已消失**：c=512 无 fused CE 也跑通（one-hot 仅
   508 MB），且 c=512 吞吐持平/更慢——fused CE 只剩"训 768 长序列"能力价值，默认不做。
4. ~~OUT_PROD f16 变体~~ **已完成并默认开启**（f16×f32 类型门消除，E1c 10-12 s/epoch）。
   当前剩余可做项（ANALYSIS §5）：瘦 GEMM 8×256 簇 concat（~5% 天花板，需 graph 层同 k
   同 B 分组）、sparse CE（~1-1.5%）、c=512 复测（**已完成：持平，关闭**）。

## P6.2 换小模型 + 219 根因（2026-11-18 晚，进行中）

**用户裁定**：不用 `--prune-layers`，改用 LFM2.5-230M（ModelScope LiquidAI/LFM2.5-230M-GGUF）做全参路径 + c 缩放；先分析架构是否可行再决定方向。完整分析在 `P6.2-DIRECTION.md`。

**LFM2 结论**：架构 `lfm2`（fork 原生支持），14 层 = 8 shortconv + 6 attention，词表 65536，F32 921 MB，可训练 162.58M（token_embd 被 set_param 跳过，tied output）。Vulkan 全参 c=256 已实测 2-3 s/batch（CPU 5 s），保存/重载 OK。它能验"全参路径 e2e"和"c 摊销机制"，**不能**判 iGPU 值不值（230M 太小），**不覆盖 GDN**（GDN 已由 0.8B LoRA + grad 闸门覆盖）。短卷积用 PAD(left=1)/MUL/ADD/VIEW，PAD 左侧梯度已补有限差分闸门（E0.2：CPU+Vulkan 23080/23080 全过）。

**219 节点根因修正（重要）**：不是 token_embd 在 Vulkan_Host。真因是 **Vulkan OUT_PROD 只支持 f32×f32**，f16 基座的每个 LoRA 适配 matmul 反向都是 `out_prod(f16 权重, f32 梯度)` → 183 个独立类型门。证据：LFM2-F32 的 token_embd 同样在 Vulkan_Host，但 head OUT_PROD 在 Vulkan 上；Qwen f16 的 `-ot` 只把 2 个 GET_ROWS 拉回 GPU，183 个 OUT_PROD 一个不动。

**E1 实测（同一命令：qwen35-08b-f16、toy_one、c=256、2 epochs、LoRA r8、lr 1e-4、-v + GGML_SCHED_DEBUG=2）**：

| run | 配置 | epoch 时间 | 训练图 CPU 节点 | splits | loss |
|---|---|---|---|---|---|
| E1a | 基线 | 40/39 s | 183 OUT_PROD + 2 GET_ROWS | 368 | 0.16780→0.15659 |
| E1b | `-ot token_embd=Vulkan0` | 37/35 s | 183 OUT_PROD | 367 | 逐位相同 |
| E1c | f16×f32 OUT_PROD 变体 | **10/12 s** | 2 GET_ROWS | **2** | 逐位相同 |
| E1d | 变体 + `-ot` | **11/9 s** | **0** | **1** | 逐位相同 |

`test -o OUT_PROD -b Vulkan0`：71/71 → **87/87**（64 个 f16×f32 用例）。结论：类型门假设证实；纯节点地板 **~10 s**（不是 1-4 s，也不是 20-30 s）；fused 反向（12.8k→4-6k）预计再降到 3-5 s。

**E2 CPU-only（LFM2 全参，lr 1e-4，2 epochs）**：c=256/512/1024/2048 → tok/s **69.7/76.4/74.5/67.6**，T_batch **3.67/6.71/13.75/30.29 s**，拟合 `T = -0.79 + 14.99 ms/token × c`（截距≈0，CPU 无摊销）。c=512/1024/2048 loss 降（0.70→0.41 / 0.28→0.19 / 0.58→0.23）；c=256 因 70 步/epoch 在 lr 1e-4 发散（收敛判据用 c≥512 或 lr 1e-5）。`lfm_cpu_c1024.gguf`（921 MB）已重载出字。

**稳定性事故**：2026-11-18 20:52:59 蓝屏 **0x119 VIDEO_SCHEDULER_INTERNAL_ERROR**，21:02 重启，dump `C:\WINDOWS\Minidump\111826-16500-01.dmp`；近 7 天仅此一次。时间紧接 E1d（f16 变体 + token_embd 上设备）。**处置**：f16 变体改为 `GGML_VK_OUT_PROD_F16=1` 显式开启，默认关闭，已重编。**受控复现（8 次短跑）**：全量变体无 `-ot` 3/3 稳定（10 s）；K-cap 无 `-ot` 3/3 稳定（22-25 s）；K-cap + `-ot` 3/3 稳定（21-22 s）；只有"全量变体 + `-ot`"（E1d）蓝屏。⇒ 0x119 需要**长头部 shader（K=248320）+ token_embd 在设备**两个条件同时成立；最快稳定配置 = `GGML_VK_OUT_PROD_F16=1 GGML_VK_OUT_PROD_F16_MAX_K=0` 且**不加** `-ot`（10 s）。变体仍默认关闭；E2 已改 CPU-only 完成（见上）。

**命令备忘（新）**：
- LFM2 F32：`models/LFM2.5-230M-F32.gguf`（921 MB，F16 462 MB 转换）；数据集 `toy_lfm.txt`（toy_train ×8，9313 token，c=256 时 70 batches）。
- CPU 全参：`llama-finetune -m models/LFM2.5-230M-F32.gguf -f toy_lfm.txt -c C -b C -ub C --epochs 2 --val-split 0 -lr 1e-4 -t 8 -ngl 0 -o lfm_cpu_cC.gguf`
- 变体复测（仅在有人盯着时）：**最快稳定** = `GGML_VK_OUT_PROD_F16=1 GGML_VK_OUT_PROD_F16_MAX_K=0` 且不加 `-ot`（10 s）；若必须 `-ot`，用默认 `MAX_K=4096`（21-22 s）；**不要**用 `MAX_K=0` + `-ot`（0x119 组合）。

## P6.3 fused GATED_DELTA_NET_BACK（2026-11-18 深夜，CPU 参考完成）

**新算子**：`GGML_OP_GATED_DELTA_NET_BACK`（ggml.h 枚举+API、ggml.c 构造+反向规则、ops.cpp CPU kernel、ggml-cpu.c 分发/wdata/n_tasks）。输出为打包 f32 张量 `[dq | dk | dv | dg | dbeta | dstate]`；`ggml_compute_backward` 的 `GGML_OP_GATED_DELTA_NET` 规则用 6 个 view 切包并 `ggml_add_or_set`（为此给 backward 函数补了 `src3/src4/src5` 与 `isrc3..isrc5`）。`GGML_OP_COUNT` 103→104（两处 static_assert 同步）。

**CPU kernel = 单线程参考**（`n_tasks=1` + `if (params->ith != 0) return;`）：先重放前向存 `S_{-1..T-1}`（wdata `(T+3)*S_v² + 4*S_v` floats），再逆序扫描累加 dq/dk/dv/dg/dbeta/dstate；快照梯度按 slot=T-1-t 累加进 dS_t。数学：`G=diag(alpha)S_{t-1}`、`delta=beta(v-Gᵀk)`、`S=G+k·deltaᵀ`、`o=scale·Sᵀq`。

**两个真 bug（已修）**：①逆序传播的 dS_prev 被每步 `memset/覆盖` 丢掉——快照与 o 路径必须**累加**到未来传来的 dM 上（t=0 的 k/v/g/beta/dstate 全错的根因）；②`n_tasks=1` 但 CPU 框架对每个线程都调 kernel，8 线程 → 梯度 ×8（加 ith guard）。

**闸门**：
- `test-backend-ops grad -o GATED_DELTA_NET -b CPU`：**23110/23110**。用例为 30 个 per-input 掩码（q/k/v/g/beta/state × base/v_repeat+K2/KDA/2seq/scalar），`grad_eps=1e-3` + 5 点 + `max_maa_err=5e-2`——harness 的 MAA 是 `|a-b|/(a+b)` 相对不对称指标，在 exp(g)/beta 的小梯度上病态，只当结构性错误闸门。
- **直接探针** `tools/gdn_back_probe.cpp`（S=2, Hq=1, Hv=2, T=2, K=2，确定性输入）：解析 vs FD 全部 ~1e-5（这是紧闸门）。

**e2e**：`opt_init` 改为 `LLAMA_TRAIN_FUSED_GDN=1` 才允许训练走融合 GDN（默认仍 chunked）。Qwen3.5-0.8B f32 LoRA c=256 2 epochs：融合路径 loss **0.16491 → 0.08496，与 chunked 组合链逐位相同**。CPU 上融合 12 s vs chunked 5-7 s/256token（back op 单线程，符合预期；收益在 GPU）。

**下一步 = Vulkan shader（估 2-3 天）**：逆序扫描需要前向状态 S_{t-1}。设计选项：①分块重算（chunk C≈16，scratch C·S_v²·H floats，18 层各一块 ≈16 MB/层@c=256）②Sherman-Morrison 逆推 S_{t-1}（O(S_v²)/token 无存储，但 `1-β‖k‖²→0` 病态，k 已 L2 归一化）③两遍：先算各 chunk 边界状态再逐块逆序。推荐 ①/③。kernel 结构可照 `gated_delta_net.comp`（一 workgroup/(head,seq)，lane 持 state shard，token 循环内 barrier）。

## P6.3.2 Vulkan shader（2026-11-19，功能完成、性能待并行化）

**实现**（全在 build-vk，CPU/CPU-only 形状自动回退）：
- 反向拆成两 op：`GATED_DELTA_NET_BACK_STATES`（scratch：`[dS S_v²HB][alpha T·S_v·HB][vsum/delta/ddelta 3·S_v·HB][states (T+1)·S_v²·HB]` floats，c=256 约 270 MB/层，gallocr 按 lifetime 复用）+ `GATED_DELTA_NET_BACK`（读 scratch 写打包梯度）。反向规则两 op 都建。
- shader：`gdn_back_states.comp`（重放前向存状态+alpha）+ `gdn_back_scan.comp`（逆序扫描写六梯度）。**一 invocation/(head,seq)，local_size {1,1,1}** —— 正确性参考级，无 lane 分片。
- v1 要求 **v_repeat == 1**（scan 写互不重叠的输出切片，GQA 累加是 CPU-only）；v_repeat>1 自动回退 CPU。
- push constants：`vk_op_gdn_back_push_constants`（29 words，含全部 stride/heads/rk3）。spirv-opt 对 `gdn_back*` 跳过（`-O` 会挂死在动态三重循环上——generator 已加 name 过滤）。

**闸门**：`grad -o GATED_DELTA_NET -b Vulkan0` 全过（48 掩码用例 OK，v_repeat=2/标量形状正确 skip）。FD 逐元素对比（探针 vk 模式）：解析 vs FD ≤1.4e-4，**与 CPU 解析逐位一致（≤1e-6）**。

**调试中修掉的 4 个 shader/接线 bug**（都有代表性）：
1. GLSL 不支持指针（`const float* x = buf + off` 语法错误）→ 全部改索引。
2. push constant 字段名写错（`p.B` 不存在，应为 `p.n_seqs`）→ glslc 吐 100+ 级联错误、**表现为挂死 40 分钟**，实际是错误风暴；generator 加 `-O` 跳过后依旧挂是因为错误风暴，修字段名后秒编。
3. **scratch 构造器尺寸漏了 dS 区域**（`(T+1)` 应为 `(T+2)` 个 S_v²·HB 切片）→ 最后一个 token 的状态切片落在分配区外（Vulkan 上表现为越界写丢弃/CPU 上被 galloc 后的垃圾盖住），症状是"只有 t=0 的状态被写入"。
4. **states kernel 的 host 把 nk1/rk3 填 1**（"scan 才用"）→ GQA 时 head 1 用了 head 0 的 k → S_0/S_1 错、只有 q 梯度错。以及 scan shader 的 **dg/dbeta token 步长漏乘 H**（(h=1,t=0) 与 (h=0,t=1) 撞槽）。
- 调试利器：`tools/gdn_back_probe.cpp` 已支持 `cpu|vk` 双后端 + 全切片 dump，一次运行定位错在哪个梯度哪个 head。

**e2e（Vulkan，f16 基座 LoRA c=256 2 epochs）**：`LLAMA_TRAIN_FUSED_GDN=1` + `-ngl 99` → loss **0.16672 → 0.11251 递降**、无 NaN、adapter 保存成功（chunked 参照 0.16780→0.15659；首个 loss 差 0.06% 来自融合/组合链前向的浮点顺序差，两链各自通过 FD 闸门）。**耗时 34 s vs chunked 35 s——v1 无提速**：states/scan kernel 单 invocation/(head,seq)，GPU 并行度没用上（正确性参考级）。

**下一步（性能）**：①states kernel 照前向 shader 分 (head,seq,col) workgroup 并行（直接改自 gated_delta_net.comp，~1 小时）②scan kernel 的并行化（dq/dk 的 j 归约可 subgroup 化，或拆 dq 为独立 kernel）③跑通后测 fused vs chunked 的真实吞吐（目标 12.8k→4-6k 节点、10s→3-5s）。

## P6.4 夜间重写：4-kernel 行并行（2026-11-19 凌晨；数值全对、性能回退、已默认关闭）

把 v1 的两个单 invocation 内核重写成 4 个行并行内核（alpha 预处理 / states 前向重放 / dscan 逆序扫描 / grads 组装），目标是把 (head,seq) 级的串行变成 (head,seq,row) 级的并行。

**修掉的 5 个 bug（全部有 FD/逐位证据）**：
1. **dS 种子覆盖**：`dS_t = seed_write ? qd : dS_t+qd` 在 t=T-1 时把先写入的快照梯度整体覆盖 → dq 对、其余五个梯度全错（dq 是唯一不依赖 dS 的梯度）。CPU 与 dscan shader 同一 bug；改成「先 assign 快照（slot<K）/清零，再 += q⊗dO」。
2. **v_repeat>1 写竞争**：dq/dk 按 v head 循环时用 `=` 覆盖，v_repeat=2 时后一个 v head 覆盖前一个。CPU 改 `+=`；Vulkan grads shader 改为 **leader 归约**（`h < nq1` / `h < nk1` 的 invocation 内部遍历映射到同一 q/k head 的 v heads），无原子操作。
3. **alpha 只写了 i=0**：标量门控 g（gne0=1）时 alpha 需要广播到 S_v 维，原 dispatch 只发 T·H·B 个 → alpha[i>0]=0，states 全错。改为 dispatch T·H·B·S_v、`gi = (gne0==S_v)? i : 0`。
4. **dscan 的 v binding 被反射剔除**：shader 里声明但未使用的 VBuf 使 SPIR-V 参数数=5 而 host 传 6 → `parameter_count == infos.size()` 断言。删除 VBuf 并把 binding 重编号 0..4（k,q,beta,grad,scratch）。
5. **`ggml_vk_gdn_back_scan` 的 push constant 漏了 `sg1,sg2,sg3` 三个字段**：26 个初始化器填 29 字段，后面所有字段整体错位（`nq1` 读到 0/`nk1` 读到 0/`scale` 读到 0）→ grads 内核的 dq leader 分支永不进入、dst 写不进去。症状极具迷惑性：dst[0..15] 保持哨兵值而 dst[16..] 有写入。

**闸门（全绿）**：
- `test-backend-ops grad -o GATED_DELTA_NET -b CPU`：**23110/23110**
- `GGML_VK_GDN_BACK=1 test-backend-ops grad -o GATED_DELTA_NET -b Vulkan0`：**0 FAIL，Vulkan ×3 连续稳定**
- 探针 `tools/gdn_back_probe.cpp`（S=16,Hq=1,Hv=2,T=8,B=1,K=2）：CPU 解析 vs FD ≤5.4e-4；**Vulkan 解析 vs CPU 解析 ≤1e-6（打印精度级）**
- 新增 `tools/gdn_supports_probe.cpp`（真实形状 supports_op）与 `tools/gdn_back_bench.cpp`（真实形状内核计时）

**性能量化（真实单层形状 S_v=128, Hq=Hv=16, T=256, B=1, K=1）**：

| 实现 | states | scan+grads | 合计/层 | 18 层/step |
|---|---|---|---|---|
| Vulkan 4-kernel 行并行 | 58.8 ms | 814.6 ms | **873 ms** | ~15.7 s |
| CPU 单线程参考 | 14.2 ms | 201.2 ms | **215 ms** | ~3.9 s |

根因：一行一个 invocation（local_size 1）+ 内层循环 i 的跨行 stride 访问，**访存指令放大 ~32×**（每个线程只用到 128B cacheline 的 4B）。GPU 版比 CPU 还慢 4 倍。

**处置：默认关闭 GPU 后向**（`supports_op` 里 `GGML_VK_GDN_BACK` 未设置 → false，回退 CPU）。v1 的两个内核与本次 4 内核都保留，用 `GGML_VK_GDN_BACK=1` 显式开启。

**e2e（Qwen3.5-0.8B f16 LoRA r=8 c=256, toy_one, 2 epochs, 780M）**：

| 配置 | 首个 loss | 末 loss | 每 epoch |
|---|---|---|---|
| chunked 组合链（默认） | 0.16780 | 0.15659 | **27 s** |
| fused 前向 + fused 后向 CPU 回退 | 0.16672 | 0.11251 | **9 s**（f16 OUT_PROD） |
| fused 前向 + fused 后向 Vulkan（4-kernel，修复后） | 0.16672 | **0.11280** | **38 s** |

> 修复前 fused+VK 在训练图里给 0.15343（与 CPU 回退 0.11251 差很多），根因见下节 `dO[j]` 索引 bug。
> 修复后 VK 与 CPU 的差 1e-6 级（loss 差 0.0003 来自浮点顺序，经 AdamW 放大），已对齐。

**开放问题（重要）**：首个 loss 只差 0.06%（0.16672 vs 0.16780），但 2 个 epoch 后 fused 0.11251 vs chunked 0.15659——差距随训练放大，不能只用浮点顺序差解释。fused 前向与 chunked 前向在**跨 batch/epoch 的 state cache 语义**上可能不同（fused 直接把 s 当作输入/输出张量，chunked 走 build_rs 视图），需要单独对拍（同 batch 序列逐步比较 GDN 输出/状态）。这直接影响 fused 路径能否用于正式训练。

**关键教训**：这套 GDN 反向（LoRA 默认 targets 覆盖 GDN 投影）**确实在训练图里**——调度器 debug 里能看到 18×522M（BACK_STATES scratch）与 18×7M（BACK packed）节点都在 Vulkan split 里。之前 perf logger 表里看不到它们，是因为 perf logger 在第三次 graph compute 前就断言退出（`GGML_ASSERT(ctx->compute_ctx.expired())`），表只覆盖了前向。

**下一步（性能项，非默认路径）**：dscan/states 的 **lane 并行重写**（照 `gated_delta_net.comp` 的 `LANES_PER_COLUMN=32` 模式：workgroup=(head,seq)，lane 持 i 维 4 个元素，ddelta 用 subgroupAdd 归约，j 顺序循环）。修复 `dO[j]` bug 后数值已可信，但行并行版仍是 873 ms/层（fused+VK e2e 38 s/epoch，CPU 回退 9 s/epoch）；预期 lane 并行后压到 ~50-100 ms/层，fused 后向才能在 e2e 上快过 CPU 回退。做完用 `tools/gdn_back_bench.exe vk 128 16 16 256 1 1` 对比。**在此之前 fused 路径保持 opt-in（默认 chunked + f16 OUT_PROD，4 s/epoch）。**

**系统层定位（已做，结论改变了优先级）**：给 `ggml_backend_sched_graph_compute_async` 加 env 门控计时（`GGML_SCHED_TIMING=1`，保留为诊断）后，27 s/step 的构成是：
- `nodes=12804 splits=368`，其中 **184 个是 CPU 上的单节点 `OUT_PROD` split**（20-210 ms 每个），Vulkan split 只有 0.1-10 ms；
- 每个 CPU split 都要把梯度从 GPU 拉回 → **强制全管道 drain**，合计 ~18 s；这就是 P6.2 的 f16×f32 OUT_PROD 类型门；
- 打开已实现的 f16 OUT_PROD 变体（`GGML_VK_OUT_PROD_F16=1 GGML_VK_OUT_PROD_F16_MAX_K=0`，不用 `-ot`）：
  `splits=2`、**27 s → 4 s/epoch（6.75×）**、loss 逐位相同（0.16780→0.15659）；
- **更正（2026-11-19 复测）**：`compute=315 ms` 是 `compute_splits` 的**提交/录制墙钟**，不是 GPU 执行时间。
  当前默认训练一步：提交 540 ms（12 802 节点 Vulkan split），随后 `SCHED_SYNC` 再等 **4.4 s** 才完成 →
  **4 s/epoch 是 GPU 真在跑 12.8k 个 chunked 小节点**（平均 ~0.34 ms/节点，约 0.2 TFLOP/s，~5% 峰值），
  不是调度开销。f16 OUT_PROD 消掉的是 184 个 CPU split 造成的管道 drain（27→4 s 的来源），
  剩下的 4 s 只能靠减少/加速节点（fused 后向或更粗的算子）来降。
- 因此 **GDN 反向 kernel 不是当前默认路径的主项**（默认走 chunked 组合链），但 fused 后向 kernel 本身
  仍比 CPU 慢 4×，见下节"为什么慢"的逐 kernel 归因。

**为什么 fused 后向慢（逐 kernel 归因，2026-11-19 实测）**：
- 方法：给 `ggml_vk_gdn_back_scan` 加 `GGML_VK_GDN_BACK_SKIP`（bit1 跳 dscan、bit2 跳 grads，仅供计时），
  用 `tools/gdn_back_bench` 相减：states 单独计时，再分别测 dscan-only / grads-only / both。
- 真实单层（S=128,H=16,T=256,B=1,K=1）：

| 部分 | Vulkan | CPU 单线程 | 占 VK 总时 |
|---|---|---|---|
| back_states（alpha+前向重放） | **62-64 ms** | 16.9 ms | 7% |
| dscan（反向递推） | **83 ms** | —（CPU 只测合计） | 9% |
| grads（六梯度组装） | **746 ms** | —（dscan+grads 合计 226.5 ms） | **85%** |
| 合计 | **~880 ms** | 243 ms | 3.6× |

- 标度：`scan+grads` 随 T 线性（T=64/128/256 → 262/458/847 ms，~3.3-4.1 ms/token），随 S 平方
  （S=64 → 212 ms，正好 4.0×）；与 CPU 的差距是稳定的 ~4×，说明是**每工作项的 lane 效率问题**，不是算法复杂度。
- 机制（两层）：
  1. 三个 shader 都是 `local_size_x=1` → 每个 workgroup 只有 1 个 invocation；780M 的 warp/subgroup=64，
     等于**每条 wave64 只有 1 个活跃 lane，63/64 的 SIMD 槽位空转**。GPU 只能同时跑 ~48 条 wave
     （12 CU × 4 SIMD），有效并行度约等于 48 个延迟受限的标量线程，所以反而不如一个乱序 CPU 核。
  2. grads 的内层循环按 **列** 访问 S_v×S_v 状态矩阵（stride=512 B，每条 cacheline 只用 4 B → 32× 放大），
     每个 (t,h) 还要做 ~5·S_v² 次标量 MAC（整层 ~336 M MAC）；states/dscan 是行连续访问，所以它们的 4×
     差距主要来自 (1)，grads 的 746 ms 是 (1)+(2) 叠加。
- 修复方向：lane 并行重写（workgroup=(head,seq)，32 lane 各持 i 维 4 个元素，j 顺序循环，ddelta/dq/dk 用
  subgroup/shmem 归约）。这能把 63/64 的空转直接变成有效算力，预期 880 → ~30-80 ms/层；
  完成前 fused 后向保持 opt-in。
- **补充（fused 前向也不快）**：同一个 bench 里 `forward alone` = **14.4 ms/层**（CPU 单线程 3.8 ms，3.8×）。
  前向 kernel 已经是 `LANES_PER_COLUMN=32` + subgroup 归约的成熟实现，仍慢，说明瓶颈不止 lane 利用率：
  GDN 每层状态工作集 = S²·H·4B = **4 MB**，能进 CPU 的 16 MB L3，但超出 iGPU 的 L2（~2 MB），
  串行 T 递推每步都要回 DRAM → GPU 对这类 recurrence 没有优势；它的优势在大的 GEMM（投影/attention/lm_head）。
  这也解释了为什么 **chunked（把递推变成 chunk 级 matmul）是当前默认且最快**。
- **与 CPU torch 基线对比**：默认 4 s/256 token ≈ **57 tok/s**，CPU torch 基线 **53 tok/s** —— 经过 6.75× 提速后
  只是持平。双方有效算力都约 **0.25 TFLOP/s**（~3% 的 780M f16 峰值）；这个规模下训练是
  **小算子/访存受限**，不是 FLOP 受限，iGPU 的峰值算力用不上。再往上需要更大的有效 batch（显存受限）
  或更粗的算子/更少节点，而不是继续抠单个 kernel。

**已修（2026-11-19）：训练图里 VK 后向与 CPU 后向数值不一致（曾误报为"全零"）**。
- 现象：`GGML_VK_GDN_BACK=1` + fused 前向时，2 epoch loss 0.16672→0.15343；全 CPU 回退是 0.16672→0.11251。
  单 op 闸门（23110/23110）与探针（VK vs CPU ≤1e-6）全绿，因为二者都用 **均匀输出梯度**（`sum(out)` / ones）。
- 复现：`GGML_DUMP_GDN_DIR=<dir>` 在 `ggml_opt.cpp` 里 dump 训练图第一个 BACK 节点的 q/k/v/g/beta/state/grad
  （以及 BACK_STATES 的 scratch），新增 `tools/gdn_real_cmp.cpp` 用真实数据重放 BACK（CPU vs VK）并做
  T=1/2/3/4/…/256 截断扫描。真实数据复现：dq 逐位一致，dk/dv/dg/dbeta/dstate 大错；T=1 时 dstate 对 j **完全不变**。
- 根因：**`gdn_back_dscan.comp` 的 dS 种子用了 `data_grad[dO_off + i]`，应为 `data_grad[dO_off + j]`**
  （dO 是每行 j 的标量；CPU 参考用 `dO[j]`）。均匀梯度时 `dO[i]==dO[j]`，故 op 闸门/探针全部漏检。
  该错误污染 dS→ddelta→dk/dv/dg/dbeta/dstate；dq 直接读 states，所以始终正确。
- 修复：dscan 里先取 `const float dO_j = data_grad[dO_off + j];` 再在 i 循环里用 `dO_j`。
- 验证：
  - `tools/gdn_real_cmp.exe gdn_dump 128 16 16 256 1 1`：六个梯度 CPU vs VK max|d| ≤ 4.8e-6（f32 噪声）。
  - `gdn_back_probe` 改为**非均匀 grad**（`0.3+0.7 sin`）后重跑：CPU 解析 vs FD ≤2.6e-4；VK vs CPU ≤1e-6。
  - e2e fused+VK：0.16672 → **0.11280**（CPU 回退 0.11251，差 0.0003 来自浮点顺序经 AdamW 放大）；
    复跑 loss 轨迹与适配器 md5 **完全一致**（`780185eb…`），kernel 确定。
  - `test-backend-ops grad -o GATED_DELTA_NET`：CPU 23110/23110、Vulkan（GGML_VK_GDN_BACK=1）0 FAIL。
- 诊断钩子（保留，默认关）：`GGML_VK_GDN_DEBUG=1`（打印 BACK/BACK_STATES 的 ne/nb/contig）、
  `GGML_VK_GDN_BACK_STATES/SCAN=0|1`（per-op 后端二分）、`GGML_DUMP_GDN_DIR=<dir>`（dump 训练图真实输入）。
- 教训：**grad 闸门必须用非均匀输出梯度**。上游 `eval_grad` 用标量 `sum_of_out`，dO 恒为 1，
  对"dO 按行/列索引错位"这类 bug 完全免疫；`gdn_back_probe` 已改为非均匀权重作为长期回归门。

**已落地（2026-11-19）：f16×f32 OUT_PROD 成为 llama-finetune 训练默认**——在 `examples/training/finetune.cpp`
启动时进程内设置（不碰系统/用户环境变量）：
- 默认 `GGML_VK_OUT_PROD_F16=1` + `MAX_K=0`；显式 `GGML_VK_OUT_PROD_F16=0` 可退出；用户显式设置优先；
- 检测到 `-ot/--override-tensor`（`params.tensor_buft_overrides` 有非空 pattern）时**保持关闭**并打 WRN，
  避开 0x119 组合（变体 + token_embd 上设备）；该场景实测 37 s/epoch、正常保存、无崩溃。
- 验证：无 env 运行 2 epoch = 5 s + 4 s，loss 0.16780→0.15659，适配器与旧 fast/chunked 产物 **md5 完全一致**
  （`88982241643538ee2d1cf38e0698bc12`）；20 epoch 连续训练 loss 0.16780→0.00796，进程 exit 0。
- ⚠️ 同机 3 天事件日志显示 AMD LiveKernelEvent（P1=141 / 15f，VIDEO_ENGINE_TIMEOUT）在重的 Vulkan 训练下会偶发：
  21:05-21:14 的 LFM2 全参跑、10:45-10:46 的 20-epoch LoRA 跑各出现若干次；进程均未报 DEVICE_LOST、loss 连续。
  这是 780M 在持续满载下的 TDR/看门狗现象，与 0x119 蓝屏不是一回事，但长跑仍需盯着。
  **复核结果**：控制组慢路径 5 epoch（~2.5 min）0 事件；第二次 20-epoch fast 0 事件且适配器与第一次逐位相同
  ⇒ 不能归因于 f16 变体；c=512（6 batch，~58 s/epoch）也 0 事件。注意 toy_one 只有 ~1.4k token，
  c=512 需要 `tokens ≥ n_ctx + n_ctx/2`，否则 dataset 初始化断言（不是训练 bug）。
- 其他验证：r16 LoRA 默认路径 4 s/epoch、loss 0.16780→0.15853。

## 训练比 GPU 推理慢 9× 的根因（2026-11-19 下午，已修）

**结论：不是 GDN 反向，而是 MUL_MAT 反传的 `dX = W·dY` 走了 GGML_OP_OUT_PROD 的标量 kernel。**
Vulkan 的 out_prod shader 每线程对 K 循环、按列主序读 W（收缩维 ne1 不连续），且无 tiling：
同形状 `MUL_MAT f16 m=3584 n=256 k=1024` 1.2 ms，而 `OUT_PROD 3584×256` 25–30 ms（~25×）。
在训练图里它有 1613 个实例、占 GPU 时间 ~80%（perf logger 逐节点时间戳实测）。

- 基线：同模型 Vulkan pp256 **1578 tok/s** vs CPU 316 tok/s（5×）；训练一步 4.4 s ≈ 58 tok/s 等价，
  而 fwd+bwd≈3× 前向 FLOP 只需 ~0.49 s → 9× 效率差距。
  **（11-21 更新：该 9× 差距已被后续修复收敛——当前 282 tok/s，对推理 1578 tok/s 的比值
  从 1/27 收窄到 ~1/5.6，剩余差距主要来自训练图固有的 3× FLOP 与 backward 小算子结构，
  见 ANALYSIS-new-directions.md。）**
- 修复（`ggml/src/ggml.c`，MUL_MAT backward `src1_needs_grads`）：src0 为 F16/F32/BF16、连续、≥64K 元素、
  dY 列数 ≥8 时，用 `ggml_mul_mat(cont(transpose(src0)), grad)` + `GGML_PREC_F32`；
  matvec / padded view 保持 out_prod。第二条修复：SSM_CONV_BACK workgroup `{1,1,1}`→`{256,1,1}`
  （原先 160 万单线程 workgroup，单层 10.76 ms → 2.66 ms）。
- 结果：step **4418 → 1032/1400 ms**；perf 训练图 6.03 → 1.56 s；20 epoch 墙钟 1.6 min → 34 s；
  loss 0.16780→0.00815（基准 0.00796），epoch1 0.15634 vs 0.15659（0.16%）。
- 精度关键：Vulkan 矩阵 GEMM **默认 f16 累加**（`ggml_vk_prec_allows_f16acc` 对 UNDEFINED 返回 true），
  长 K 归约相对误差 1–2%；新后向路径必须 `GGML_PREC_F32`（否则 epoch1 loss 偏 1.3%，加了偏 0.16% 且不变慢）。
  前向仍默认 f16 累加（既有行为）：CPU 首 loss 0.16504 vs Vulkan 0.16780。
- 新工具：`tools/outprod_mm_cmp.cpp`（新/旧路径 vs f64，含 f16/f32/padded view/batch/n=1）、
  `tools/ssm_conv_back_cmp.cpp`（SSM_CONV_BACK vs f64，CPU+VK）。GDN grad 闸门 CPU 1/1、VK 2/2 通过。
- 剩余热点（perf logger，1.56 s）：MUL_MAT 575 ms、OUT_PROD 282 ms、CONT 216 ms（lm_head 转置单节点 76 ms）、
  元素级 ~243 ms、REPEAT_BACK 68 ms、SSM_CONV_BACK 48 ms。
  下一步：out_prod 4-wide、tiled transpose、GDN chunked 小 GEMM 走 mul_mat、更大 ubatch。
- 注意：perf logger 的 `Total time` 含每节点 timestamp+barrier（~1.6 s/12k 节点），比真实 e2e 慢 ~40%，
  只能用于相对归因。

## OUT_PROD 分块核实验：无收益，已放弃（2026-11-19 晚）

动机：剩余 OUT_PROD 282 ms 中，GDN chunked 小 GEMM（64/128/256 维，batch 16）约 182 ms、LoRA 窄输出（ne0=8）约 93 ms。
假设瓶颈是收缩维 A 不连续读取，做了 16×16 shared-memory tile（每 workgroup 复用 K tile），
保留原标量核兜底，用 `GGML_VK_OUT_PROD_SCALAR=1` 在同一二进制内做 A/B。

- 正确性：`test-backend-ops test -o OUT_PROD -b Vulkan0` **71/71**；所有形状 checksum 与标量逐位一致。
  （首次实现曾因 dispatch 把 tile 数又除了一次 16 而只算 1/16 输出；改为传矩阵维度后正确。）
- 性能 A/B（同 exe，50 iter，关闭 perf logger）：
  | 形状 | 标量 | tiled |
  |---|---|---|
  | 128×64×64 bs16 nr4 | 0.93 ms | 1.21 ms |
  | 64×128×64 bs16 | 0.35 ms | 0.31 ms |
  | 128×128×128 bs16 | 0.77 ms | 0.87 ms |
  | 256×256×256 bs8 | 1.94 ms | 1.99 ms |
  混合且多数持平/更慢；**结论：out_prod 的瓶颈不是全局访存合并，而是每线程只算 1 个输出、无寄存器分块**
  （每 shared load 仅 2 FLOP）。真正的加速需要 4×4/8×8 register blocking，收益不确定，暂不做。
- 代码已回退，无残留（`out_prod_tile.comp` 删除、pipeline 成员/dispatch 全部撤销）。

## ⚠️ 事故与恢复（2026-11-19 晚）：不要对未提交文件用 `git checkout --`

回退 tiled 实验时用了 `git checkout -- ggml-vulkan.cpp ggml-vulkan-types.h vulkan-shaders-gen.cpp`，
把这三个文件里**此前全部未提交改动**（SSM_CONV_BACK、f16 OUT_PROD、GDN back 管线、supports_op 放宽等）一起清掉了。
`ggml.c`、push-constants、shader 源文件未受影响。**没有任何 git stash/commit 可回退。**

恢复途径：ZCode 会话工件 `C:\Users\fdy10\.zcode\cli\artifacts\sess_*\call-*.json` 的
`files[].beforeContent` 保存了每次编辑前的完整文件。取「今天第一次 tiled 编辑之前」的快照
（UTC 06:41，本地 14:41）即可得到事故前的完整版本，已存于 `recover/*.pre`。
验证：diffstat 与事故前完全一致（types.h +7 / ggml-vulkan.cpp +438 / shaders-gen +13）；
`OUT_PROD 71/71`、GDN grad CPU OK / Vulkan 23110 例 OK、SSM_CONV_BACK 真实形状 CPU+VK OK；
5 epoch 适配器 md5 `bb7b357da6a01ae5b409fdda78f09834` 与事故前 `opt4_scalar_5ep.gguf` **逐位相同**，
loss 轨迹 0.16780/0.15634/0.14893/0.13266/0.10898 完全一致，墙钟 14.86 s vs 14.78 s（噪声）。

**后续规则**：本 fork 是用户未提交的工作区。撤销自己的实验时只能用逆向 `Edit`/`Write` 精确改回，
禁止 `git checkout --`、`git restore`、`git reset --hard` 等路径级回滚；动手前先备份到 `recover/`。
（`recover/` 下的三份 `*.pre` 是本次恢复的原始快照，保留作为安全副本。）


## 4×4 寄存器分块 OUT_PROD：已落地为默认（2026-11-19 晚）

上一轮 shared-memory tile 无收益后的判断（每线程 1 输出、无寄存器分块）在本轮得到验证。实现：

- 新 shader `vulkan-shaders/out_prod_block4.comp`：每线程 4×4 输出，k 循环内 8 load + 16 FMA
  （load:FMA 由 2:1 降到 1:2），64×64 workgroup tile（16×16 线程）；四个 m 值按 16 跨步，
  使每条 load/store 指令在 16 个 x lane 上连续合并；索引 clamp、store 加 guard，k 循环无分支；
  4×4 体手工展开为标量累加器，避免驱动不做标量提升。
- 注册：`pipeline_out_prod_block4_f32`（types.h / create_pipeline / shaders-gen.cpp），
  复用 `vk_op_binary_push_constants`，`wg_denoms {64,64,1}`，dispatch `{ne0, ne1, ne2*ne3}`。
- 选择逻辑（`ggml_vk_out_prod`）：f32×f32→f32、ne0≥64、ne1≥64、输出数≥65536 时走新核；
  否则回退 scalar（LoRA ne0/ne1=8、f16 A 保持原路径）。`GGML_VK_OUT_PROD_BLOCK4=0` 可整体回退。
  支持任意 nb stride（b 转置 / padded view 已验证）。

验证：
- `tools/outprod_bench` 增加 f64 主机参考 + bmode 1/2（转置 b、k 维 padded view）：err_rel ≤ 3.9e-6；
- `test-backend-ops test -o OUT_PROD -b Vulkan0` **71/71**；
- `test-backend-ops grad -o GATED_DELTA_NET -b Vulkan0`（GGML_VK_GDN_BACK=1）**23110/23110**；
- 5 epoch LoRA（toy_one, c256, r8）：loss 0.16780/0.15634/0.14893/0.13266/0.10898 与标量一致，
  适配器 md5 **逐位相同**（`bb7b357...`；两核都是 k 升序 FMA 链），墙钟 **14.8 s → 12.5 s**。

性能（同 exe A/B，20 iter）：

| 形状 | scalar | block4 | 提升 |
|---|---|---|---|
| 128×64×64 bs16 nr4 | 0.894 ms | 0.322 ms | 2.8× |
| 64×128×64 bs16 | 0.376 ms | 0.195 ms | 1.9× |
| 128×128×128 bs16 | 0.877 ms | 0.275 ms | 3.2× |
| 256×256×256 bs8 | 2.772 ms | 0.661 ms | 4.2× |
| b 转置 128×128×128 bs8 | 0.491 ms | 0.197 ms | 2.5× |
| b padded view 同上 | 0.519 ms | 0.206 ms | 2.5× |

逐节点（1 epoch，perf logger 口径）：OUT_PROD 322.4 → 177.9 ms（−45%）；256 维 GDN 单节点
1.5–1.9 ms → 0.27–0.33 ms；全图节点合计 1832.7 → 1583.1 ms（−250 ms，含首次编译）。
剩余 OUT_PROD 中约 87 ms 是 ne0/ne1=8 的 LoRA 窄形状（仍走 scalar）；这些形状的瓶颈是
沿大维方向重复读取单一操作数（b 被 8 个 m 线程各读一遍）而不是 ILP，需要沿窄轴分块的专用核。

构建注意：`build-vk/Release` 需放当前 winlibs 的 `libstdc++-6.dll` / `libgcc_s_seh-1.dll` /
`libwinpthread-1.dll`（exe 同目录优先加载）；否则 ninja 子进程里的 shader-gen 会 0xc0000139
（见 build_vk_block4b.log）。
### 窄形状收尾：K 循环 4× 展开（同日，narrow8 实验被否）

上节「窄形状是沿大维重复读操作数（带宽）」的判断只对一半。先实现了窄轴分块核
`out_prod_narrow8`（ne0=8 时每线程算整列 8 个输出、B 每 k 只读一次）：

- 仅 n=3584 明显受益（1.17→0.68 ms），n≤1024 持平或更慢（线程数少、延迟受限）；
- 而且把标量核 K 循环做 4× 展开后，[8,3584] 标量 0.60 ms 反超 narrow8 的 0.68 ms。
- 结论：窄形状瓶颈是**访存延迟/指令并行度**，不是复用带宽；narrow8 已按逆向 Edit 完全移除
  （shader 删除、pipeline/条件/dispatch 分支撤销），构建通过且无残留引用。

真正的修复：`out_prod.comp` 的 K 循环改为 4 路展开（同一累加器、k 升序不变，一次发 8 个独立
load），覆盖标量与 f16 路径。收益（30 iter，checksum 逐位不变）：

| 形状 | 展开前 | 展开后 |
|---|---|---|
| 8×256×1024 | 0.63 ms | 0.27 ms |
| 8×1024×1024 | 0.64 ms | 0.31 ms |
| 8×3584×1024 | 1.17 ms | 0.54 ms |
| 1024×8×1024 | 0.61 ms | 0.31 ms |
| f16 16×256×1024 | 0.61 ms | 0.27 ms |

最终 1 epoch 逐节点（perf logger）：OUT_PROD 322.4 → **130.1 ms（−60%）**，其中 8×256 52.2→33.2、
1024×8 16.4→6.6、8×3584 8.3→4.2。5 epoch LoRA 墙钟 **14.8 s → 12.0 s**；loss 与适配器 md5
仍与标量基线逐位相同（`bb7b357da6a01ae5b409fdda78f09834`）。`OUT_PROD` 71/71；
GDN grad Vulkan 23110/23110。

本轮最终改动面（均为加法式）：`out_prod_block4.comp`（新）、`out_prod.comp`（K 展开）、
`ggml-vulkan-types.h`（+1 成员）、`ggml-vulkan.cpp`（pipeline 注册 + 形状选择 + elements 分支）、
`vulkan-shaders-gen.cpp`（+1 注册）。回退开关：`GGML_VK_OUT_PROD_BLOCK4=0` 关分块核；
标量展开无开关（求和顺序不变）。备份在 `recover/block4/`、`recover/narrow8/`。
## f16 二维转置核：权重转置 CONT 79.7 → 46.8 ms（2026-11-19 深夜）

**动机与定位**：每 epoch 的 CONT 245 ms 中有 ~121 ms 是权重转置。来源是本 fork 在
`ggml/src/ggml.c:7269-7289`（MUL_MAT 反传 src1 分支）为了走 `mul_mat(W^T, grad)` 主动做了
`ggml_cont(ggml_transpose(src0))`；用优化后的 out_prod 复算仍更慢（token_embd: ~290 ms vs
转置+矩阵乘 ~143 ms），所以保留路线、优化转置本身。

**旧核**：`copy_transpose.comp`（32×32 tile、32×8 线程、4 elem/thread、`shared uint[32][33]`、
全局 2B 标量访存），实测 248320×1024 f16 **79.7 ms = 13 GB/s**（同尺寸连续拷贝 57 GB/s 的 23%）。

**新核**：`copy_transpose_tiled.comp`——128(i0)×64(i1) tile、16×16 线程；源/目标都用 16 B
`uvec4` 读写（每 lane 8 个 f16），shared 以 uint 双字暂存（行距 33 字，奇数错开 bank）；
4 个相位覆盖 tile；索引 clamp/guard，z 维沿用 `gl_NumWorkGroups` 批循环。选择条件（严格）：
f16 同类型、dst 连续、ne0/ne1 为 8 的倍数、src nb[0] 与 dst nb[1] 为 16B 的倍数、两个张量基址
16B 对齐、ne0*ne1 ≥ 65536；不满足回退旧核。开关 `GGML_VK_CPY_TRANSPOSE_TILED=0`。
（试过 64×64、64×128 两种 tile：大形状都是 ~23 GB/s，仅 qkv 形状 128×64 略好，保留 128×64。）

**结果**（逐节点，同一次运行对照）：
| 节点 | 旧核 | 新核 |
|---|---|---|
| CONT token_embd.weight [248320,1024] | 79.7 ms | **46.8 ms**（23.5 GB/s） |
| CONT blk.N.attn_qkv.weight [6144,1024] ×18 | ~2.3 ms/个 | **~1.2 ms/个** |
| CONT 合计（该时间窗） | 308.6 ms | **215.9 ms（−93 ms）** |
基准工具：`tools/transpose_cmp.exe`（含 2D/4D、转置与回退形状、主机逐位对拍、纯拷贝参照）。

**验证**：`test-backend-ops test -o CONT -b Vulkan0` **93/93**（新增 {2048,8192} f16 大形状与
{300,40} f16 回退形状）；transpose_cmp 全部形状 **0 mismatch**（含 4D 批量、奇数形状、f32 旧路径）；
5 epoch LoRA loss 与适配器 md5 **逐位不变**（`bb7b357...`）；GDN grad Vulkan 23110/23110 通过。
墙钟因 GPU 时钟波动（同配置重复 11.5–14.4 s）不作为判据，收益以逐节点为准。

**边界与后续**：转置目前是连续拷贝带宽的 ~41%；三种 tile 形状上限一致，判断为 DRAM 侧的
strided 访问极限，继续调 tile 收益有限。若要再省这 ~100 ms/epoch，需要「冻结权重转置缓存」
（正确失效机制）或 transposed-A mul_mat（取消物化），均未在本轮实施。

## 冻结权重转置缓存 + REPEAT_BACK 并行归约：已落地（2026-11-20 凌晨）

详细执行记录与全部验收证据见 `EXEC-REPORT-transpose-cache-repeat-back.md`。要点：

**任务 1：冻结权重转置缓存**（默认关，`GGML_CACHE_FROZEN_TRANSPOSES=1` 开）
- MUL_MAT 反传的 `cont(transpose(W))` 按权重缓存：**miss 时 cached 张量本身成为本次 build 的
  CONT 节点**（转置直接写进 cache 专属 device buffer，与 GDN state cache 写持久张量同一模式），
  hit 时作为纯叶子复用、CONT 节点不再创建。命中后每次图计算省 89 个权重转置 ≈ 110 ms（5ep 实测
  89/89 全命中；token_embd 40.7 ms 首个准入，60 个小权重因默认预算 1024 MB 跳过）。
- 安全机制：键=权重 data/buffer/type/ne/nb 全量；param 张量绝不缓存（LoRA A/B、全参训练自动绕开，
  **LFM2 全参 2ep OFF/ON md5 逐位一致**）；never-computed 图（measure build）在
  `ggml_build_backward_expand` 开头被摘除；after_compute 把 CONT 复位为叶子。
- **逐位一致**：5ep LoRA env OFF/ON 均 `bb7b357…`；预算 1024 MB（`GGML_CACHE_FROZEN_TRANSPOSES_MAX_MB`
  可调，全量 1417 MB）；准入即定不逐出（防震荡）。
- 调试教训（有两个实验签名）：①绕过图计算的 raw buffer 拷贝（tensor_copy_async）与 Vulkan sched
  命令流无顺序保证，会丢/陈旧；②**池张量数据只在图计算内有效**（gallocr 按生命周期复用，CONT 输出
  被消费后即被后续节点覆盖——capture-then-copy 设计因此作废）。

**任务 2：REPEAT_BACK 并行归约**（默认开，`GGML_VK_REPEAT_BACK_PARALLEL=0` 回退）
- 新 `repeat_back_parallel.comp`：每目标元素一个 256 线程 workgroup，平铺展开归约 + shared 树形归约。
  选择条件：f32、归约长度 ≥1024 且目标元素 ≤65536。
- 性能（1 epoch perf）：`1 1 1 16` 54 节点 **73.6 → 6.0 ms（12×）**；REPEAT_BACK 合计
  **152.4 → ~52 ms（2.9×）**。
- **数值**：求和顺序改变 → 5ep loss 最大 |Δ|=0.0018（单调下降、曲线形状不变，与项目先前接受的同类
  漂移一致）。**新 md5 基线 `3136a022…`（并行核开）**；`GGML_VK_REPEAT_BACK_PARALLEL=0` 时逐位回到
  `bb7b357…`。grad REPEAT_BACK 全绿（含 3 个新增长归约用例）。

**改动文件**（未提交，全部加法式）：`ggml-backend.h`（+4 API）、`ggml.c`（缓存 static 段 +
MUL_MAT src1 分支接入 + backward_expand 钩子）、`ggml-opt.cpp`（注册/after_compute 钩子）、
`examples/training/finetune.cpp`（退出时 free）、`repeat_back_parallel.comp`（新）、
`ggml-vulkan-types.h`/`ggml-vulkan.cpp`/`vulkan-shaders-gen.cpp`（pipeline 注册+选择+elements）、
`tests/test-backend-ops.cpp`（+3 用例）。备份 `recover/transpose-cache/`。

**环境备注**：本机有无关进程反复拉起 `llama-speculative-simple.exe`（8.4-8.6 GB），造成墙钟噪声与
链接 Permission denied（等它退出再重建）。下一步候选：预算提到 1536 MB 缓存全部 149 个权重；
transposed-A mul_mat（彻底消灭转置物化）；fused GDN lane 并行（单独立项）。

## MUL_MAT 稳态归因 + transposed-A 评估（2026-11-20 夜，详见 NIGHT-REPORT-1120-mulmat-tA.md）

- **20 epoch 同链对照（缓存+并行核 ON vs OFF）：适配器 md5 逐位一致（`d16c3650…`），墙钟
  0.32 vs 0.38 s/epoch（−17%）**——两项优化首次拿到干净墙钟证据。20ep loss 终值 0.00863
  （旧串行核基线 0.00796-0.00815，同水平）。
- **MUL_MAT 首算 575 ms ≈ 3× 膨胀**：稳态实测（新工具 `tools/mulmat_steady.exe`）18 层 dx GEMM
  合计 ~36 ms（~1.6 TFLOP/s）、fwd 小 GEMM ~36 ms、fwd lm_head 37 ms（3.5 TFLOP/s 接近可达）；
  真正热点是 **dx tok_embd（k=248320）单节点 ~70 ms（1.86 TFLOP/s，fwd 同 flop 方向的一半）**。
- `GGML_VK_FORCE_SPLIT_K` 调试开关（默认关）：split_k ×1/2/4/8 对 dx tok_embd 无改善、对
  fwd lm_head 恶化 47→150 ms——该热点不是 tile 并行度问题，暂列已知。
- **transposed-A mul_mat：不做**。naive view 被 `ggml_mul_mat` 的
  `GGML_ASSERT(!ggml_is_transposed(a))` 拒绝；即使放开，`ggml_vk_mul_mat_q_f16` 对非连续 f16
  src0 会隐式 CPY+GEMM（每次物化，比缓存差）；真路线是 coopmat2 `mul_mm_cm2.comp` 的
  `tensorLayoutA` 加 stride（infra 在用，A 未用），但这是全项目共用 GEMM shader 的高危改动，
  且转置成本已被缓存摊销到零、剩余收益只有 ~1 GB 内存。除非显存成为瓶颈，否则不投入。
- 缓存预算 1536 MB（全量 149 个）实测无 OOM、md5 逐位稳定——**记为推荐值**，默认保持 1024。
- LSA 进程说明：`llama-speculative-simple.exe`（8.6 GB 常驻）是 LSA 主线投机解码长跑，
  **不是垃圾进程，不要杀**；墙钟有它干扰时一律用节点级/计数器证据；**构建只链目标 exe，
  不全量 ninja**（会重链正在运行的 LSA exe）。
- **dx tok_embd 2× 差距的根因排除（`tools/acc_probe.exe`）**：f32-acc vs f16-acc 同形状对比只有
  **1.15×**（180.1 vs 157.1 ms，LSA 干扰时段；dx qkv 1.00×）——**不是 f32 累加器速率问题**。
  剩余唯一显著差异是 work 分解（dx 64 tiles vs fwd 15520 tiles）+ B  operand 流量（dx 的 grad
  [248320,256] f32 = 254 MB），但 split_k 已证伪"加并行度"路线。待白天细查 KHR coopmat shader 的
  大 K k-loop 结构（BK/循环展开/每 CU wave 数）。

## 训练图融合现状调查（2026-11-20 夜，结论：结构性失效，非 bug）

- **训练图里 Vulkan 后端的全部融合模式（MULTI_ADD / MUL_MAT_ADD / RMS_NORM_MUL / SILU_MUL /
  SSM_CONV_SILU / topk_moe…）触发次数为零**（perf logger 计时 key 全是裸 op 名；前向 G0 与反向
  G1 皆然）。`GGML_VK_DISABLE_FUSION=1` A/B：5ep md5 与耗时均无差异（`3136a022…`）——证实零贡献。
- **根因（结构性，两处）**：
  1. `ggml_can_fuse_subgraph_ext` 要求中间节点 use_count == 子图内使用数——前向中间张量同时被
     "下一前向 op"和"反传规则"引用（silu_back 需要前向 silu 的 src 等）→ use_count≥2 → 前向侧
     全灭；
  2. 反传侧相邻 ADD（289 对）多是"不同张量的梯度累加"，边不连通，本来就不该融合。
- 邻接盘点（12957 节点）：ADD->ADD 289、MUL->MUL 234、SCALE->ADD 194、MUL_MAT->SCALE 185、
  MUL->ADD 130——真链（边连通）约 950 对，逐对融合上限 ~10-20 ms/compute（3-6%），而通用链融合
  是 dispatch 引擎级大改。**性价比：低**。
- **元素级汤（~0.35-0.45 s/compute，最大稳态桶）的唯一解法仍是 fused GDN 大线**（lane 并行 +
  state-cache 语义对拍），或 fused CE 放行 c=512（n 翻倍顺带改善所有小 GEMM 的 1.6 TFLOP/s
  天花板）。
- 排除记录：dx tok_embd 的 f32-acc 假设已由 `tools/acc_probe.exe` 证伪（f32/f16 acc 仅 1.15×）。

## 任务 A 完成：缓存预算默认 1024 → 1536（2026-11-20，EXEC-MANUAL-next-optimizations.md §2）

- **改动**：`ggml/src/ggml.c` 的 `ggml_tcache_read_env()` 单行 `size_t max_mb = 1024` → `1536` + 2 行注释（加法式）；改前备份 `recover/budget1536/ggml.c.pre`（md5 `1964b937…`）；未提交。
- **验收全绿**：①默认无 env 5ep md5 `3136a022…` 逐位一致、loss 0.16780/0.15815/0.14929/0.13196/0.10950；②缓存开+stats：首 build materialized=**149**（bytes 1417.0 MB，旧预算只 89 个）、其后每 build +149 hits、misses 固定 149（稳态 149/149 全命中）、无 OOM、md5 一致；③CONT / OUT_PROD 套件 2/2 passed OK。
- **证据**：`EXEC-REPORT-taskA-budget1536.md` + `run_{pre,post}1536*.log` + `test_{CONT,OUT_PROD}_1536.log` + `build_budget1536.log`。
- **⚠️ 两个与手册措辞的差异（未强行改代码）**：(1) stats 需显式 `GGML_CACHE_FROZEN_TRANSPOSES=1`（缓存默认关、after_compute 首行 early-return），手册把"默认 md5"与"stats 计数"写在同一条，实测拆两次跑，两次 md5 一致；(2) **`GGML_CACHE_FROZEN_TRANSPOSES_MAX_MB=0` 无法禁用缓存**（`if (v>0)` 不覆盖，仍用默认 1536）——任务 C 放行 c=512 时若要禁用缓存，**直接不设 `GGML_CACHE_FROZEN_TRANSPOSES=1`**，不要依赖 MAX_MB=0。注释按手册照抄，坑在此标注。

## 任务 B 完成：dx tok_embd 大 K GEMM 细查（2026-11-20，EXEC-MANUAL-next-optimizations.md §3）

- **结论：无赢面，列为已知硬件边界**。四步实验按序做完（实验 4 按门槛跳过），2× 差距不是 tile/coopmat/shader 参数可解。
- **改动（加法式，默认关闭）**：`ggml-vulkan.cpp` 新增 `GGML_VK_FORCE_MM_TILE=<idx>` 调试开关（两个 guess map 统一走 helper，env 未设时 idx=-1 沿用原 selector）；备份 `recover/taskB-mm/ggml-vulkan.cpp.pre`（md5 `8d9a369e…`）；未提交。
- **设备事实**：780M AMD Proprietary + KHR_coopmat（非 cm2）；l tile 变体被驱动禁用（`driver_id==eAmdProprietary`），**本机 f16 只注册 s(0)/m(1) 两个变体**；selector 对 dx tok_embd (m=1024,n=256) 已选中最优的 m(1)。
- **实验 1 变体扫描**（`mulmat_steady.exe vk 20`）：默认 m **75.7ms** / s **138.8ms（慢 1.8×）** / idx2 clamp 到 m 75.97ms；无 <45ms 赢面；checksum 全等。工具末尾 viewA verify 触发 `ggml_is_transposed` assert（§1.5 已知），计时数据在 assert 前已打印，不受影响。
- **实验 2 scalar（DISABLE_COOPMAT=1）**：dx 82.1ms / lm_head 51.2ms，均比 coopmat 慢 → coopmat 超大 K 无退化，假设证伪。
- **实验 3 shader 审查**（`mul_mm.comp`）：BK=32 硬编码、TK 来自硬件 coopmat_k（f16 16×16×16）、shared 40KB 附近；结构健康无可低风险调参；2× 差距根因 = work 分解（dx 64 tiles vs fwd 15520 tiles，每 CU 扛 ~7760 次 BK 迭代）+ 超大 K 硬件特性。改 BK/TK 属 §6 全局 GEMM shader 高危项。
- **实验 4 手工两段 k：跳过**（门槛未满足；split_k=2 已测等效无改善）。
- **验收**：FORCE_MM_TILE 默认关下重编 5ep md5 `3136a022…` 逐位一致、loss 轨迹全等；无求和顺序变化。证据 `EXEC-REPORT-taskB-dx-tokembd.md` + `mm_tile_*.log` + `mm_scalar.log`。

## 任务 C 前置核查：c=512 放行前提已被推翻，按红线停止（2026-11-20）

- **结论：手册 §4.1 "c=512 反向图 OOM（one-hot 物化 1.5GB）"在当前代码状态已不成立。fused CE 的动机消失，按手册"代码现实不符先停、不强行硬改"条款停止，未改任何生产代码。**
- **实测**：用 toy_5x.txt（满足 tokens≥n_ctx+n_ctx/2），`-c 512 -b 512 -ub 512` 1ep/2ep **直接跑通、无 OOM**：
  - `run_c512_probe5x.log` 1ep：loss 0.33426→0.29549 单调降、适配器 25MB 正常保存、EXIT=0。
  - `run_c512_2ep.log` 2ep：0.33426→0.29549→0.20396、~19-21s/epoch（~150-160 tok/s）、保存成功。手册 §4.2 放行验收全部自然满足。
  - `run_c512_cache.log` 开缓存（任务 A 新默认 1536，149/149 全量 1417MB）：同样跑通、loss 与无缓存逐位一致 → "one-hot 1.5GB 放不下"被彻底否定。
  - `run_c512_probe.log` 用 toy_one（token 不足）触发 `ggml.c:1812` 维度断言——HANDOFF 已知数据量坑，与 CE/显存无关。
- **原因判断**：P6.1 的"c=512 OOM"是 11-18 早期结论，之后 OUT_PROD 修复 + gallocr 生命周期复用 + f16 OUT_PROD 默认开 + 转置缓存等一整轮优化已改变内存格局；one-hot labels 仅 `[vocab,n_ubatch]` f32（c512=508MB 非 3×1.5GB），LoRA 下可容纳。
- **c=256→512 吞吐杠杆仍成立但无需 fused CE 放行**：直接设 -c/-b/-ub=512 即可（前提是用够 token 的数据）。
- **待用户裁定**：①若认可前提消失，任务 C 关闭；②若仍要 fused CE 省 508MB 内存本身（为更大 batch 腾空间），需重定目标再决定投入 1-2 天做双后端全栈改动（ggml.h/ggml.c/CPU ops/Vulkan shader+pipeline+meta/tests/finetune ≥8 文件 + 逐位对拍门禁）。详见 `EXEC-REPORT-taskC-premise-invalid.md`。

## 复核 + c 档缩放实测：任务 C 的结论要修正，MAX_MB=0 已修（2026-11-20）

复核人对执行 Agent 的三份报告做了独立验证，详见 `VERIFY-1120-taskABC-and-ctx-scaling.md`。

- **任务 A/B：通过**。代码现状（`ggml.c:7127` =1536、`pick_mm_tile_idx` 两处共用）、5ep md5
  `3136a022…`、s/m 变体扫描结论均与报告一致。
- **修正上一条"MAX_MB=0 无法禁用"**：已改代码而非只记坑——`ggml_tcache_read_env()` 由
  `if (v > 0)` 改为 `env 非空 && v >= 0`，现在 `GGML_CACHE_FROZEN_TRANSPOSES_MAX_MB=0` **真的禁用**
  （实测 materialized=0 / lookups 全 miss / 显存 0，c=512 loss 与无缓存逐位一致，md5 `0223fd27…`）。
  备份 `recover/maxmb0/ggml.c.pre`（md5 `bd3a144f…`）。默认路径不变（5ep md5 仍 `3136a022…`）。
- **任务 C：结论只对一半，目标应上移一档**。执行 Agent 证明的是"c=512 能跑"，没测上一档：
  - **c=768 直接 `ErrorOutOfDeviceMemory`**，失败分配 `762,839,040 B = n_vocab 248320 × 768 × 4`
    —— 精确等于 `ggml-opt.cpp:405` `labels = ggml_dup_tensor(outputs)` 的 **labels 副本**。
  - c=640/704/896 非法：`llama-context.cpp:4080 GGML_ASSERT(n_ctx_train % n_batch == 0)`。
    **真实规则（2026-11-20 晚更正）：c 必须是 256 的倍数** —— `llama-context.cpp:425`
    `cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256)`，`opt_init`（:4077）拿这个 padded 值当
    `n_ctx_train` 做整除断言。原表述"c 必须是 n_ctx_train 的因子"是错的（768 不整除 262144，
    却实测跑过了断言）。→ 合法档位 = 256 / 512 / 768 / 1024 / 1280 …（256 的倍数）。
  - 内存账本（`GGML_VK_MEMORY_LOGGER=1`）：c=512 峰值 **6.53 GiB**；c=768 峰值 8.12 GiB 后
    在第二个 727.5 MiB 上失败。注意设备 `maxMemoryAllocationSize ≈ 1 GiB`，账本里多个 ~1023.8 MiB
    块是同一大 buffer 的切片，别当独立张量读。
  - 因此 **fused CE 的真实收益 = 放行 c=768**（~~约再 +5~8%~~ 该估算作废：c 越大每 token 越慢）；
    它对吞吐没有正收益，只有"能训 768 长度序列"这一**能力**。
- **吞吐实测（2ep 版，已作废）**：
  ~~c=256 稳态 1.857 s/batch = 137.9 tok/s；c=512 稳态 3.167 s/batch = 161.7 tok/s（+17.3%）。
  → 今天白拿的优化：训练参数直接 `-c 512 -b 512 -ub 512`，零代码改动。~~
  **撤回**：跨时段测的；warm A/B/A 重测见本节之后的"更正"小节。
- **任务 C 改动量下修**：CE 已全在 Vulkan（`cross_entropy_loss{,_back}.comp`），sparse 化逐位等价
  （forward 的 one-hot 点积 = 取 label 项；back 的 `sm-label` = `sm-(i==label)`），两 shader 各 2-3 行
  + host 分支 + labels 尺寸 → **半天到 1 天**，不是 8 文件全栈重写。
- **任务 D：建议不启动**。grads kernel 746→100 ms/层（10× 乐观）仍是 1.8 s/18 层，而 chunked 整个
  compute 才 ~2.4 s；且"元素级汤"不全是 GDN。若要碰，只做 P6.4 state-cache 对拍（半天诊断）。
- **未提交**：本轮生产代码改动仅 `ggml/src/ggml.c` 一处；`ggml-vulkan.cpp` 的 FORCE_MM_TILE 为任务 B 遗留。

## 更正：c=512 不提速（−6%），冻结转置缓存是负收益（2026-11-20 晚，warm A/B/A 重测）

**一句话**：同机、同构建、同数据、warm、5 epoch、A/B/A 重复之后，上一节的 "+17.3%" **撤回**：
c=512 实测 **−6%**；冻结转置缓存开启 **−7%~−18%**（5 次运行无一次更快）。
**今天的推荐配置就是默认的 `-c 256 -b 256 -ub 256` + 缓存关闭**，没有"白拿的 17%"。
完整数据在 `VERIFY-1120-taskABC-and-ctx-scaling.md` §8。

### 数据（5 ep，toy_5x.txt，md5 全部与基线一致）

| 配置 | wall 第 1 次 | wall 第 2 次 | tok/s（wall 口径） |
|---|---|---|---|
| c=256（默认） | 110.85 s | 112.05 s | **160.8** |
| c=512 | 104.27 s | 98.74 s | 151.3 |
| c=256 + cache 1536 | 121.13 s | 128.72 s | 143.5 |
| c=256 + cache 512 | 132.54 s | — | 135.2 |
| c=512 + cache 1536 | 111.39 s | — | 137.9 |
| c=512 + cache 512 | 114.41 s | — | 134.3 |

逐 epoch 的 `t=` 口径同向（c=256 稳态 168.7-170.7 tok/s；c=512 151.7-168.3）。
c=256 两次重复只差 1.1 s，c=512 两次差 5.5 s（它每 epoch 只有 6 个 item，`t=` 分辨率 ±5%）。

**别被 loss 吓到**：`toy_5x.txt` 是 `toy_one.txt` 原样重复 5 份（已核）。c=256 跑到 5 ep（70 步）
loss 会发散（末 9.8~12.4，acc 97%→21%），c=512（30 步）不炸；这是数据重复+步数，不是回归，
计时不受影响。**判断收敛用 `toy_one.txt` 或真实数据。**

### 先前为什么会得出 +17%
那两条数字相隔几分钟，且 c=256 那条跑在机器慢 20% 的时段（同链现在 c=256 只要 1.54-1.59 s/batch，
当时是 1.857）。**跨时段比吞吐是无效的**——这台机器（有无 LSA 进程、GPU 时钟状态）波动 ±20%。

### 缓存为什么亏（机制未定论，但已排除"显存不够"）
- 峰值 device 显存（1 ep, c=256, `GGML_VK_MEMORY_LOGGER=1`）：off **4.24 GiB** vs cache1536 **5.15 GiB**，
  离 7.93 GiB 堆还很远 → 不是容量触顶导致换出。
- 节点级确实省了（149 个转置 CONT ≈ 127 ms/compute），但 c=256 每 epoch 只有 14 个 compute，
  127×14 ≈ 1.8 s，只占 21 s 的 8.5%；实测反而慢 6-7%，说明缓存自身引入了 ~15% 额外开销。
- 待查（本轮不做）：(a) 缓存张量以独立 buffer 分配后 DRAM 局性变差；(b) 大块常驻改变 gallocr 切块/复用。
  入口：`GGML_VK_PERF_LOGGER` 看单节点 mul_mat，或做"只缓存小权重、跳过 token_embd"变体。
- 影响：任务 A 的预算 1024→1536 是 **no-op 调参**（特性默认关）；`MAX_MB=0` 的修复也只在启用时有意义。
  两者保留无害，但**不要把开缓存当优化项**。

### c 合法集（更正）
`llama-context.cpp:425` `cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256)`；`opt_init`（:4077）把这个
padded n_ctx 当 `n_ctx_train`，再断言 `n_ctx_train % n_batch == 0`（n_batch 还是原始 c）。
→ **c 必须是 256 的倍数**（256/512/768/1024/1280…）。证据：640→768 余 128、704→768 余 64、
896→1024 余 128 全部断言失败；768/1024/2048 通过（2048 之后死于 `ggml-opt.cpp:97 ndata > 0`）。

### 对裁定的最终影响
- 任务 C：**对吞吐零收益**（c 越大越慢），只剩"能训 768 长度序列"这一能力；做的话峰值约 7.4 GiB
  贴着 7.93 GiB 堆。→ 建议关闭，除非用户明确要长序列 SFT。
- 任务 D：不变，不启动。
- 任务 A/B：不变（A no-op、B 是 dx tok_embd 硬件边界负结果）。

### 产物
`run_tput5.log`、`run_cachebudget.log`、`run_mem256.log`、`run_c512_cfgmatrix.log`，
raw `tp_*.raw` / `cb_*.raw` / `m256_*.raw` / `cfg_*.raw`；临时适配器 gguf 已清理。
代码仍只有：`ggml/src/ggml.c` 两处（预算 1536、MAX_MB 语义）+ `ggml-vulkan.cpp` 的 FORCE_MM_TILE，全部未提交。

## P0 稳态账本落地 + 训练默认切 async 提交（2026-11-20 深夜，详见 PROFILE-1120-steady.md）

- **步时间账本（首次闭环）**：c=256 稳态步 = **GPU busy 1.32 s（节点时间戳账）+ host/同步 <0.1 s**。
  节点数 **9,278 非空/步**（SCHED 的 12,957 是含 view/empty 的意图节点；旧 29,632 是优化前口径）。
- **头部集中**：top-20 节点 ≈ 50% busy。最大单节点 dx tok_embd（`grad for result_norm`）
  **206 ms/step（15.6%）**——注意与 `mulmat_steady` 独立 bench 的 70-86 ms 矛盾，优化它之前必须
  先图内复测（§5 待解释项）。其后：149×小 GEMM 315 ms、CONT 权重转置 129 ms、OUT_PROD 134 ms、
  elementwise 汤合计 ~197 ms、SSM_CONV_BACK 59 ms、CE 栈 46 ms。
- **GDN 全链 <100 ms/step（<8%）** → 任务 D（fused GDN lane 并行）账本级确认**不启动**；
  fused CE 栈 46 ms（3.6%）→ 维持关闭。
- **perf logger 现状澄清**：`GGML_VK_PERF_NODES` 现在能 dump 全部 compute（15 graph/130k 行，无断言）。
  手册 §1.4 "只 dump 前两个 compute 第 3 次断言退出"已过时（`:14706` 断言是 11-19 fused 实验期的旧行为）。
  `GGML_VK_PERF_SKIP` 不再需要，未改 vulkan 代码。聚合工具 `tools/perf_agg.py`。
- **新优化（已落地为训练默认）**：`GGML_VK_SERIALIZE_SUBMISSIONS=0`（finetune.cpp 进程内默认，
  用户显式 env 优先）。serialized 是上游为推理 mode-4 sparse prefill 设的 AMD 默认；训练图一次录制
  无重建，每个 submit 边界的 fence wait 把 CPU 录制和 GPU 执行完全串行。A/B/A 5ep×2：
  **113.4/116.6 s → 90.7/92.0 s（−20%），适配器 md5 逐位一致**（1ep `11567d31…` 6/6、
  5ep toy_one `3136a022…`、20ep `d16c3650…`、5ep toy_5x `6aa20886…` 全部逐位一致）。
  20ep async 稳态 1303 ms/epoch——旧"0.32 s/epoch"口径确认作废。
- 未提交：本轮新增 `finetune.cpp` 的 async 默认块；此前存量 `ggml.c`（预算 1536 + MAX_MB 语义）与
  `ggml-vulkan.cpp`（FORCE_MM_TILE）不变。改前快照 `recover/plan-p0-snapshot/`（9 文件 + md5）。

## dx tok_embd 图内复测 + 缓存结论随提交模式翻转（2026-11-20 深夜续，详见 PROFILE-1120-steady.md §5/§9）

- **dx tok_embd 图内确实是 ~200 ms/step（15% 墙钟），独立 bench 的 75 ms 不可用于规划**。
  5 组图内配置全部 197-236 ms：默认 / `FORCE_SPLIT_K=1` / `FORCE_MM_TILE=0,1` / 开缓存。
- **分派决策与 bench 逐字段相同**（新加 env 门控 `GGML_VK_DEBUG_MM=<min_k>` 打印）：
  `k=248320 m=1024 n=256 A=f16 B=f32 acc=f32 qy=0 xnc=0 aligned=1 splitk=1
  pipe=matmul_f16_f32_aligned_1 mis=0/0/0 nb1=496640/993280/4096 off=0 maxRange=4GiB`。
  所以差距不在 host 侧选择。
- **复现 2.7×**：让 bench 与训练进程同时跑，同一 shape 立刻从 75 → **206.8 ms**（lm_head 40 → 95.5，
  checksum 相同）。持续满载 bench（20→100→300 次）只涨到 90 ms（1.2×）；8 个满核 CPU 线程无影响。
  → 最合理解释是 **GPU 并发占用（训练进程自身 compute+transfer 两条队列叠加 24.8 GB/步流量）**，
  未进一步隔离。规划一律用图内 200 ms。
- **缓存结论翻转**：此前"开缓存 −7%~−18%"的 5 次全部跑在 **serialized** 提交下。改 async 默认后
  A/B 交错 8 次（5ep toy_5x）：关 99.52/88.17/99.37/95.35 s vs 开 90.08/85.63/90.24/87.73 s，
  四组配对差值**全部同号**，约 **−7.2%**；节点账 GPU busy **1273 vs 1320 ms/step**；md5 8/8 一致。
  20ep toy_one 复验 −2%~−5%。→ 缓存现在是**小幅正收益**，但**未改默认**（仍需显式
  `GGML_CACHE_FROZEN_TRANSPOSES=1`），是否写进 finetune 默认留待用户决定。
  **（后续已落定：见 §17，缓存已于 2026-11-21 设为训练默认，仅 n_ctx≤256 生效。）**

## SSM_CONV_BACK w pass 重写：2.36 → 0.38 ms（2026-11-20 深夜，详见 PROFILE-1120-steady.md §10）

- **归因**：新加 env 门控 `GGML_VK_SSM_BACK_X=0` / `_W=0` 单独跳过一个 dispatch → w pass（grad wrt
  kernel）占 2.36/2.89 ms（82%）。根因：`ssm_conv_back_w.comp` 的 lane 方向是 i1，而
  `sx[(i0+t) + i1*ncs]` 在 lane 方向步长 ncs≈1 KB → 每次 load 128 B 只用 4 B（5.3 GB/s）。
- **改法**：新 `ssm_conv_back_w_fast.comp`（32 通道/工作组、TC=64 token 分块、sx 窗口 shared 暂存、
  合并访存；每输出仍按 t 升序累加 → **与通用核逐位一致**）。门控 `nc==4 && n_s==1 && nr%32==0`，
  `GGML_VK_SSM_BACK_W_FAST=0` 同二进制回退；未改 `ggml.c`。
- **结果**：w pass 2.36 → 0.38 ms（6.2×，5.3 → 33 GB/s）；节点 2.89 → 1.32 ms（2.19×）；
  每步 28 ms（2.1%）。墙钟 5ep toy_5x 交错 A/B：98.21/96.38/92.22/89.87 s，两组配对 −1.8%/−2.5%。
- **验收全绿**：SSM_CONV grad 23115/23115、test 68/68、CONT 93/93、OUT_PROD 71/71、REPEAT_BACK grad
  23115/23115、GDN grad 23115/23115；**md5 全部逐位不变**（5ep toy_one `3136a022…`、20ep
  `d16c3650…`、5ep toy_5x `6aa20886…`）——求和顺序未变，满足手册的硬门禁。
- 备份 `recover/ssm-conv-back/`（3 文件 + md5）。剩余 x pass 0.94 ms 已合并访存，再压只值 0.7%，不做。

## Elementwise 汤：负结果，两条路都封死（2026-11-20 深夜，详见 PROFILE-1120-steady.md §11）

- **归因**：EW（ADD/MUL/SCALE/ACC/UNARY/SILU_BACK/SET/TRI/GLU/SUB/SQR）合计 **307.9 ms/step
  = busy 的 24%**，占全步流量 14.07/24.09 GiB = **58%**。按 shape 头三名：(128,64,4,16) 54.9 ms、
  (3584,256) 50.3、(6144,256) 50.1。
- **内核无余量**（新工具 `tools/binop_steady.exe`，同 harness/同 shape/async）：3 流的 add 达
  **44 GB/s**，反比 2 流 cpy（39 GB/s）高；图内 EW 实测 **57.4 GB/s**。57 GB/s 是 1 GB 大 buffer
  的拷贝率，1-6 MiB 小张量拿不到，所以**没有内核优化空间**。
- **融合天花板**（新工具 `tools/fuse_analyze.py` + perf dump 新增 `D` 依赖行）：elementwise 4883
  节点中，图序相邻同形 run 有 4374 个，但**真依赖（B->src 指针 == A 输出指针）且同形的只有 427 条链
  / 936 节点**（长度 2:363、3:46、4:18）。全融合只省 1194 MiB = EW 流量的 6.8% = **21.8 ms/step
  （1.7% 墙钟）**，且未计融合自身开销。→ **P1-B 关闭，不写融合 pass。**
- **结论**：这一步是 **DRAM 流量受限**（24.09 GiB/step @ ~57 GB/s ≈ 420 ms 硬底），不是 dispatch
  受限也不是算力受限。剩余可动项只有：①f16 中间张量（−150 ms 潜力但破坏 md5 门禁，需用户决策）；
  ②dx tok_embd（206 ms，3.7 GB/s，低层旋钮已全部证伪）；③接受 160 tok/s。
- 工具/材料：`tools/binop_steady.cpp`、`tools/fuse_analyze.py`、`nodes_dep2.txt`。
  生产代码仅新增 perf dump 的 `D` 行（`GGML_VK_PERF_NODES` 门控，默认零影响）。

## 用户点名的两项（f16 中间张量 / dx tok_embd f16 B）：均为负结果（2026-11-20 深夜，详见 PROFILE §12）

- **f16 中间张量：不做，收益为 0。** 关键测量（`tools/binop_steady.exe`，async，50 iter）：
  训练图实际尺寸 1–6 MiB 的 add，f32 与 f16 **耗时相同（×0.99–1.02）**；只有 64/256 MiB 才
  **×1.93–2.10**（严格随字节数减半）。⇒ 这一档是派发/指令受限，不是带宽受限；§11 的 "57 GB/s"
  是推导值不是上限（同为 6 MiB，f16 搬一半字节却花同样时间，反证）。为 0% 破坏 md5 没有道理。
  原 "−150 ms / −12%" 估算作废。
- **dx tok_embd 的 f16 B：standalone ×1.16，图内 ×1.00，已撤销。**
  - 依赖图确认 CE_BACK 输出（242 MB f32）**只有一个消费者**（dx tok_embd），因此可安全改 f16。
  - `tools/dx_f16_bench.cpp`：B=f32 77.9 ms → B=f16 67.2 ms（×1.16）；acc=f16 65.2 但 checksum
    266.7M vs 325.3M，数值不可接受。
  - 实现（`GGML_CE_BACK_F16=1` 门控 + 新 f16 CE_BACK 管线 + CPU f16 dst 分支 + supports_op 放开）
    后图内无收益：三次交错中位 **207.0（f32）vs 209.5（f16）**；loss 最大 Δ 0.0024 超 0.002 门限。
  - 注意坑：只在 shader 侧放开 f16 dst 但忘了 `supports_op` 仍要求 f32 → 该节点被赶到 CPU，
    图从 15 个变 29 个（split 暴涨）。改后端类型前必须同时改 `supports_op`。
  - **已逆向 Edit 全部撤销**（5 个文件），备份 `recover/ce-back-f16/`。撤销后 5ep md5 回到
    `3136a022…`，套件全绿（SSM_CONV grad 23115 / CONT 93 / OUT_PROD 71 / CROSS_ENTROPY grad 23115 /
    REPEAT_BACK grad 23115）。
- **合起来的判断**：f16 方向整体不成立；dx tok_embd 的 200 ms 不是数据量问题，所有配置层旋钮
  （split_k / tile / 缓存 / 对齐 / f16 B）已全部排除，要动只能改 shader work 分解或数据流 = 新立项。

## dx tok_embd 机制诊断 + 方案（2026-11-21 凌晨，详见 PROFILE §13 / PLAN-dx-tokembd.md）

- **推翻两个假设**：tile 数不是瓶颈（同流量 64→1024→2048 tiles = 1490/1412/1829 GFLOPS）；
  带宽也不是（最小流量口径仅 8.7 GB/s，峰值 57）。**唯一强相关的变量是每 workgroup 的 k 循环长度**：
  k=1024 → 2.83 TFLOP/s；k≥6144 → 1.4-1.9 TFLOP/s（5 个形状验证，与 m/n/tiles 无关）。
- **图内 1.65×**（不是 2.7×）：perf logger 的 per-node barrier 会把大节点放大 2.6×。
  用新加的 `GGML_VK_REPEAT_MM` 做 epoch 墙钟差分得到**真实图内成本 143 ms/dispatch**
  （+14 次 → +2.0 s；+42 次 → +11.5 s）。规划一律用 143，不要用 172/207。
- **收益天花板 3.8-4.8% 墙钟**（143×14 = 2.0 s/epoch，即使做到 fwd 方向的 2.83 TFLOP/s 也只省
  0.8-1.0 s）。本任务定位改为"1 小时低成本试探"，不是 2-4 天大改。
- **方案 A（首推）**：上游已编好 BM=128×BN=128 的 l 变体，但被
  `ggml-vulkan.cpp:4848` 的 `driver_id != eAmdProprietary` 挡掉。**task B 当年"s/m 两档无赢面、
  硬件边界"的结论是在 l 未注册的前提下得出的，对 l 不成立。** 加 `GGML_VK_ALLOW_L_TILE=1` 一行
  覆盖 + `GGML_VK_FORCE_MM_TILE=2` 即可测，判据 standalone ≤58 ms。
- 新增诊断工具/开关（全部默认关闭）：`tools/dx_diag.cpp`、`tools/dx_f16_bench.cpp`、
  `tools/binop_steady.cpp`、`tools/fuse_analyze.py`；`GGML_VK_REPEAT_MM`/`_N`、`GGML_VK_DEBUG_MM`
  的 buffer 属性打印。默认路径 5ep md5 仍 `3136a022…`。

## dx tok_embd 机制定案：tile 重读打满 DRAM 读带宽（2026-11-21，更正上一节；PROFILE §14）

- **上一节"s/k 长度相关、带宽已排除"是错的**：那个口径只算"最少必需流量"（A 一次+B 一次=0.76 GB），
  漏掉了 tiled GEMM 的 tile 重读。真实流量 = `A×(n/BN) + B×(m/BM)`，本机 m 变体 **BM=BN=64**
  （`m_mmq_wg_denoms={64,64}`，MMDBG 的 `pipe=..._aligned_1` 证实）。
- **硬证据**：三个 m/n/k/tile 数完全不同的形状，按重读算的有效带宽是
  **69.8 / 70.2 / 69.9 GB/s**（dx tok_embd k=248320 → 6.10 GB/87.4 ms；dx qkv k=6144 → 70.2；
  dx tok_embd n=64 → 69.9）。同一堵墙。唯一能到 2.83 TFLOP/s 的 fwd lm_head，B 只有 1 MB、
  驻留 cache，不走这道墙。
- **dx tok_embd 的具体账**：B（梯度 254 MB）被 16 个 m-tile 各重读一次 = 4.06 GB，A 被 4 个
  n-tile 各重读一次 = 2.03 GB，合计 6.10 GB vs 最少 0.76 GB（**8× 放大**）。
- **修法 = 把 tile 做大**。方案 A（恢复被 `ggml-vulkan.cpp:4848` 的 AMD 专有驱动门禁挡掉的
  BM=BN=128 l 变体，加 `GGML_VK_ALLOW_L_TILE=1` 一行覆盖）：流量 3.05 GB → 预测 ~44 ms（×2.0），
  墙钟 −4.5%。**task B 当年"s/m 两档无赢面 → 硬件边界"是在 l 未注册前提下的结论，对 l 不成立。**
- **外部建议（关 transfer queue 看是否 207→77）已实测否决**：本机 `uma=1`，
  `prefers_transfer_queue` 要求 `!uma`，运行期打印确认 `async_use_transfer_queue=0`，
  `submit_transfer_ctx()` 首行 return 根本不提交；强制打开 `GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1`
  后墙钟 19210 vs 19495 ms、加 14 次 dispatch 24320 vs 24259 ms，**无差异**（md5 全同）。
- **图内成本口径不稳定**：`REPEAT_MM` 差分在三个时段给 143 / 274 / 340 ms/dispatch，
  报数必须给区间。perf logger 会放大，勿用单点。

## dx tok_embd 方案 A 落地：128×128 tile，−9%（2026-11-21，详见 PROFILE §15）

- **改动**（3 处 + 选择器签名）：①`GGML_VK_ALLOW_L_TILE=1` 解除上游对 AMD 专有驱动 l 变体的禁用；
  ②新增 `GGML_VK_MM_LARGE_K=<min_k>`，k≥min_k 选最大已注册变体、**k<min_k 时把 l 从候选隐藏**；
  ③`finetune.cpp` 训练默认 `ALLOW_L_TILE=1` + `MM_LARGE_K=65536`（进程内 env，用户设置优先，
  `=0` 可退出）。`ggml_vk_pick_mm_tile_idx` 增加 k 参数（4 个调用点）。
- **关键坑**：只注册 l 会让默认 selector 给**所有** GEMM 选 l（连 k=1024 都变 `_aligned_2`，md5 会改）。
  必须按 k 门控并在小 k 时隐藏 l。全局强推 `FORCE_MM_TILE=2` 的 md5 变化不能归因于 dx 这一个节点。
- **效果**：单给 k=248320 的 14 个节点换 l；standalone 81.0→57.1 ms（1.42×，1.61→2.28 TFLOP/s，
  低于流量模型预测 ×2.0，因 16 workgroup 对 12 CU 偏少）；图内 5ep toy_5x 五对交错配对
  −4.2/−8.1/−9.0/−17.0/−13.8%，**中位 −9.0%，均值 −10.4%**；20ep 30→26.2 s。
- **数值逐位不变**：5ep `3136a022…`、5ep toy_5x `6aa20886…`、20ep `d16c3650…`，loss 五行全同。
  原因：tile 只改"哪些线程协作算同一输出"，每输出仍沿 k 升序累加到同一 f32 累加器（BK=32、split_k=1 不变）。
- **回归**：MUL_MAT 2426/2426、CONT 93/93、OUT_PROD 71/71、SSM_CONV/CROSS_ENTROPY/REPEAT_BACK/GDN
  grad 各 23115/23115。一次 23114 复跑 3 次全绿，判既有偶发。20ep 后事件日志无 41/1001。
- **今天累计**：113.4 s/5ep（原始 serialized 基线）→ ~81 s，**−28%**（async −20%、SSM w pass −2.2%、
  dx 大 K tile −9%）。备份 `recover/dx-l-tile/`。

## 后续两项（split_k 重测、BM/BN 扫描）：均为负结果，现状已是最优（2026-11-21，PROFILE §16）

- **split_k 在 l tile 下仍无收益**：standalone dx tok_embd split_k=1/2/4/8 = 40.3/48.1/50.3/58.2 ms；
  heuristic 与强制 1 交错比较 43.2 vs 41.4（中位），差异在噪声内。该形状已不是延迟受限，
  加 split_k 只添 reduce 开销。
- **BM/BN 扫描**（新开关 `GGML_VK_MM_L_BM` / `_BN`，默认关、只影响 k≥MM_LARGE_K）：
  | 形状 | workgroups | 流量 | 实测 | 相对 |
  |---|---|---|---|---|
  | **128×128（现状）** | 16 | 3.05 GB | 50.6 ms | 1.00× |
  | 128×64 | 32 | 4.07 GB | 67.6 ms | **1.34× 更慢** |
  | 256×128 | 8 | 2.03 GB | 52.6 ms | 1.04× 更慢 |
  → **128×64（用户点名要测的那档）确认更慢**，与流量模型一致；**256×128 说明 8 workgroup 已跌破
  occupancy 下限**。**16 workgroup / 3.05 GB 就是本机最优平衡点，现状即最优，不需要改。**
- **实现坑**：`warptile = [BLOCK_SIZE, BM, BN, BK, WM, WN, WMITER, TM, TN, TK, WARP]`，`wg_denoms`
  必须与 BM/BN 一致。**绝不能同时把 WN 改成 BN** —— 这样 BN=128 那档会从 49 ms 退化到 1652 ms（33×），
  因为 `WNITER` 被破坏。现在代码只允许 `BN <= 库存 WN(64)`。
- **口径更正**：dx standalone 绝对值在不同时段测到 40/45/50/57/81 ms（l tile）、72-91（m tile）。
  **机器漂移比原先记录的更大**，单点绝对值不可信；交错配对的 m vs l = **1.70×**（76.0→44.8），
  比 §15 的 1.42× 更接近流量模型预测 2.0×。墙钟五对配对的 −9% 仍是可推广结论；
  第六七对（机器更空闲）为 −23.8% / −21.9%，md5 全同。
- **测试套件既有偶发（非本轮引入）**：全量 grad 出现过 23112/23115，失败项全是
  `SUM(f32,[128,2,2,2],v=0)` / `SUM(f32,[5,7,11,13],v=0)`，**MAA=nan**。依据：①SUM 反传走 ADD1，
  不经过 matmul；②该次运行 `GGML_VK_ALLOW_L_TILE` 未设、l 变体未注册，配置与改前逐字段相同；
  ③`grad -o SUM`/`-o ADD1` 单独跑全绿（23115/23115），`test -o SUM` 10/10；④改动前也见过同类失败
  与一次瞬时 OOM。**疑似 gallocr 在内存紧张时复用未清零缓冲 → 待单独排查（未做）。**

## 分析：旧结论"只能减少节点数"已被证伪（2026-11-21，详见 ANALYSIS-new-directions.md）

- **今天的 −28% 没有一分来自减少节点数**：async 提交 −20%（调度）、SSM_CONV_BACK w pass −2.2%
  （访存重写，节点数不变）、dx tok_embd tile −9%（流量减半，节点数不变）。
  旧结论之所以成立，是因为旧账本来自 perf logger 的**首算**（含 pipeline 编译，膨胀 ~3×），
  把 140 µs/节点看成了 1.1 ms/节点。
- **当前真实结构**（c=256，busy 1299 ms/步）：GEMM 478 ms(37%) / GDN chunked 309(24%) /
  elementwise 259(20%) / CONT 165(13%) / CE 50(4%) / norm 24(2%) / optimizer 4。
  下界：流量 24.09 GiB@70GB/s=370 ms、算力 819 GFLOP@2.8TFLOP/s=292 ms → 理想 ~370-450 ms，
  **当前约 3× 差距，且分散在很多 30-60% 效率的算子里**。
- **新发现**：186 个 `MUL_MAT[8,256]` + 186 个 `OUT_PROD[8,256]`（f32，s tile）合计 **83.6 ms/步
  （6.4%）**，每个 215-237 µs；m=8 却用 32×32 tile、grid 只有 8 个 workgroup（12 CU），
  有效带宽 9 GB/s —— **纯 under-utilization**。这是"减少节点数"唯一还站着的地方，但价值在
  **尺寸失配**而不是 dispatch 次数。
- **缓存当前栈重测**：5ep toy_5x 交错，关 88.65 s / 开 85.41 s = **−3.7%**，md5 逐位一致。
  比 §9 的 −7.2% 小（dx 用 l tile 后受益方也变快）。**已量出、未启用，等用户点头。**
- **c=512 从未在当前栈（async+l tile+SSM 修复）下测过**；旧的 −6% 是 serialized 下 CPU 瓶颈时期
  的结论。1 小时可测，性价比最高的未验证项。
- 已死方向清单见文档 §4（融合 1.7% 天花板、fused GDN 算术天花板、f16 中间张量 0%、split_k、
  更大 tile、transfer queue、submit 粒度）。

## ①缓存启用 + ②c=512 重测（2026-11-21，详见 PROFILE §17）+ 方法论固化

- **①冻结转置缓存已设为训练默认**（仅 `n_ctx <= 256`，`GGML_CACHE_FROZEN_TRANSPOSES=0` 可退）。
  交错 A/B：on 72.11/71.02 s vs off 75.13/76.29 s = **快 5.8%**；5ep md5 `3136a022…`、
  20ep `d16c3650…` 逐位一致；套件全绿。`ggml.c` 里那段"7-18% WORSE"的旧注释已改写为
  **serialized 负收益 / async 正收益**两种口径并列，避免以后再被误读。
  守卫：c=512 不开缓存；但实测 c=512+缓存**不会 OOM**（守卫是保守而非硬约束）。
- **②c=512 在当前栈下仍然不更快**：无缓存时 c=256 240-252 tok/s vs c=512 253-255（持平）；
  有缓存时 c=256 **282** vs c=512 260-263（**慢 8%**）。**维持 `-c 256 -b 256 -ub 256`。**
  旧 "−6%" 是 serialized 时代的结论，现在退化为"不慢但也不快"。
- **方法论已固化**：新增 `MEASUREMENT-METHOD.md`（三条硬规则：①图内成本只用
  `GGML_VK_REPEAT_MM` 差分、禁用 perf logger 绝对值；②结论必须同时有决策证据
  （`GGML_VK_DEBUG_MM`）和环境证据（`MMX` buffer 属性 / 队列拓扑 / SCHED_TIMING）；
  ③流量模型必须在 ≥3 个无关形状上收敛才算数，并附本机 69.8-70.2 GB/s 的验证表）。
  工具：`tools/gpu_stat.sh`（测量前确认 GPU 空闲，应对并行占用）、
  `tools/ab_pair.sh`（交错 A/B + 瞬时 OOM 重试 + md5 + 配对差值）。
- **今日累计**：113.4 s → ~66-72 s（5ep toy_5x），**−36%~−42%**，全程 md5 逐位不变。

## 继续找杠杆：三个负结果 + OUT_PROD 定位 + 交接文档（2026-11-21，PROFILE §18）

- **当前账本**（缓存启用后）：busy 1090 ms/步，MUL_MAT **441 ms（40.5%）**、OUT_PROD 139（12.8%）、
  elementwise ~250（23%，在 42-55 GB/s）、CONT 只剩 30（缓存吃掉了权重转置）。
- **负结果①split_k 用在瘦 GEMM 上**：0.132 → 0.081 ms/op（1.63×），但只值 ~10 ms/步（0.9%），
  且破坏求和顺序 → md5 不再逐位。**不采纳。**
- **负结果②l tile 门限降到 k≥3584**：交错 A/B −3.5%/−0.3%（均值 −1.9%，第二对是噪声）；
  节点级 MUL_MAT −2.8% 但总 busy −0.3%。小 k 的 A/B 被 L2 吸收，重读本来就没打到 DRAM。
  md5 不变（说明 l tile 在 k=6144 也逐位等价）。**不采纳。**
- **OUT_PROD 定位**：139 ms 按 block4 准入切开 = **78.4 ms 走 block4**（GDN 状态矩阵，14-25 GB/s）
  + **60.9 ms 走通用路径**，其中 **36.8 ms 是同一个形状 (8,256)×186 节点**（0.7 GB/s，198 µs/op）。
  后者 dst 只有 2048 元素、grid 只有 8 个 workgroup（12 CU），`ne0=8<64` 进不了 block4。
  **这是"减少节点数"唯一还站得住的地方，但价值在尺寸失配而非 dispatch 次数**；三种可能做法
  已记入 §18.4，未实现。
- **elementwise 上限已钉住**：图内 ADD 55 GB/s = 读墙(70) 的 79%，剩余理论空间 ~50 ms（4.6%）。
  要再压需给所有 elementwise 加 grid-stride，改动面广、回归风险高，**当前不做**。
- **新增 `HANDOFF-real-model-run.md`**：给要做真实模型训练实验的同学——当前默认行为、退出开关、
  实测吞吐（908 ms/步、282 tok/s，比优化前 ~1.75×）、md5 数值闸门、c 的合法集、
  以及"任何并行占用 GPU 时墙钟不可信、只用 `tools/gpu_stat.sh` + `tools/ab_pair.sh`"的规则。

## 复核另一份报告（thin-gemm + c=512）：动作对、量级要修（2026-11-21，PROFILE §19）

- **c=512**：报告的 "epoch 墙钟 14 vs 14.5 s 持平" 口径错——**c 不同时每 epoch 的 token 数不同**
  （c=256: 14 item×256=3584；c=512: 6×512=3072）。换算 tok/s：c=256 **239-256**、c=512 **219**
  → **c=512 慢 8-14%**。动作（维持 c=256）正确，理由要改。
- **瘦 GEMM 探针**：定性结论（m=8 只 8 个 workgroup、欠占用；m=16/32 恢复）**成立且有用**。
  但绝对值被"一次一个 op"的测量方式放大：
  - 把 10 个 m=8 放进**同一 graph**，每个只要 **0.036 ms**（比 CPU 8 线程的 0.256 ms 快 7×），
    所以"GPU 比 CPU 慢 0.74×"只在孤立测量下成立，不能搬到训练语境；
  - **concat 真实收益 1.74×**（10 个分开 0.361 ms vs 一个 m=80 的 0.207 ms），不是 15×。
- **天花板重算**：图内 MUL_MAT(8,256)×186 = **31.6 ms/步**、OUT_PROD(8,256)×186 = **36.8 ms/步**
  （报告用的 83.6 ms 来自我早前的慢窗口 dump）。按 1.74× 折算可省 **~34 ms ≈ 2% 墙钟**，
  不是 5%。且 out_prod 是另一个算子，报告没测。
- **更关键的反证**：同一个 m=8 算子，图内 169.7 µs，而"10 个同 graph"里每个 36 µs
  ——训练图里这些节点的成本**主要是节点间的顺序/屏障，不是 kernel**。这既说明 concat 的方向没错，
  也说明**探针预测不了图内收益**，必须在训练图上做 A/B。
- **裁定**：graph 层 concat 降到"低-中"优先级（~2%）且要动 `llama-graph.cpp`（用户 LSA 在研文件、
  红线区），**不做**。工具 `tools/thin_gemm_probe.cpp` 保留（形状扫描 + 同 graph 多算子对照有用）。

## 剩余优化选项盘点（2026-11-21，详见 ANALYSIS-remaining-options.md）

当前 busy 1089.6 ms/步：GEMM 441(40.5%) / elementwise 249(22.8%) / OUT_PROD 139(12.8%) /
CE 40(3.7%) / REPEAT_BACK 31 / CONT 30 / norm 25 / SSM_CONV_BACK 19 / SOLVE_TRI 17 / optimizer 3。

- **可做（合计约 4-5% 墙钟，约 3 天）**：
  1. **OUT_PROD 寄存器分块**（block4→block8/16，或给 ne0<64 的瘦形状窄 tile）：
     139.3 ms 里 block4 那 78.4 ms 跑在 14-25 GB/s，受 load 指令吞吐限制（每输出重读 A/B）。
     预期 2-3%，1-2 天，风险低（加法式 + md5 门禁）。
  2. **sparse CE**：省 726 MB/步的 labels 流量 → 1-1.5%，半天，但 md5 会变（需容差基线）。
  3. **SSM_CONV_BACK x pass**（~17 ms，一个线程算 4 个相邻 o）：~0.7%，半天，风险低。
- **理论大但无已知手段**：GEMM 441 ms 若全到 2.83 TFLOP/s 可省 152 ms，但 split_k/所有 tile
  形状/更大 l 门限/f16 B/transposed-A 全部已证伪；唯一没试的是 `mul_mm.comp` 的 k 循环结构
  （BK 32→64、双缓冲），而那是**推理与训练共用的 GEMM shader**，不建议动。
- **唯一可能有两位数收益的未验证项**：`src/models/delta-net-base.cpp:61` 的
  `const int CS = kda ? 16 : 64;`（GDN chunk size）。GDN chunked 相关桶合计 ~400 ms(37%)；
  CS=64→128 会让节点数减半、矩阵变大，但 O(CS²) 的项计算量翻倍，**净收益方向不明确**，
  且改数值 + 训练/推理共用该文件。**要做也只先做离线探针，不动生产代码。**
- **建议**：先把真实 SFT 数据跑一次。今天三次"以为到顶"都是测量口径错了，真实数据分布若与
  toy 不同（序列更长/有效 token 不同），瓶颈会移动，届时重测比现在盲压 2% 更值。

## 2026-11-21 收尾：HARP 三链兼容性冒烟 + 本机定位定稿

- **HARP 真实数据三链在本机全部跑通**：①`gen_v8` 数据合成+A0-A7 审计 PASS（注意本地
  重生成 md5 `e97c98cc` ≠ 签发 `493ca5eb`，随机流差异；正式实验用 VPS 备份的数据）；
  ②pilot_v8 渲染文本（中文题面+CoT）经 llama-finetune LoRA r8/c256 训练 loss
  1.388→0.775 递降、无 NaN、适配器保存正常；③HF 侧 `t1_value`（门控+rollout 协议）
  与 `gen_eval` 评测链跑通（CPU，随机 LoRA 走通全路径）。
- **本机/分工定位（取代一切旧口径）**：
  - 本机 780M Vulkan = 训练冒烟、md5 闸门、内核/调度 bench、瘦 GEMM 验证、数据合成审计；
  - VPS 4090 = 正式科学训练与批量评测（HF o1_cot+FLA，8900 tok/s，本机 31×）；
  - HF o1_cot 在本机受共享显存限制（micro≥4 OOM）仍不可作训练路径。
- 新增工具：`tools/thin_gemm_probe`（瘦 GEMM under-utilization 探针，证实 m=8 簇
  GPU 不及 8 线程 CPU、m≥32 可 2×，天花板 ~5% 墙钟，需 graph 层 concat）；
  c=512 交错复测持平（关闭）。

## 真实 SFT 数据验证（2026-11-21，PROFILE §20）：c 关闭、吞吐更正、**发现 lr=1e-4 会发散**

数据：`harp-llm/out/pilot_v8/samples.jsonl` 的 train split（3501 条，578,068 token）。
落在 spike 目录的 `data_sft_v8.txt`（全量）/ `_sub`（1/8）/ `_tiny`（1/32）。

- **长度分布**：mean 165 / P50 179 / P90 211 / P99 **248** / max 268；>256 的仅 12 条（0.34%），
  >512 的 0 条。**c=256 足以整段训练这批数据 → c=512/768 的能力理由不成立，c 议题彻底关闭。**
- **吞吐**：真实数据 1150-1190 ms/item（toy 908，机器漂移 ±20%）——**步成本与数据无关**得到印证。
  ⚠️ **口径更正**：`common_opt_dataset_init` 的 stride = **n_ctx/2 = 128**，每步处理 256 token
  但只前进 128。所以处理 token ≈216/s、**新 token ≈108/s**；578k token 的语料 ≈ **1.5 h/epoch**，
  1M 新 token ≈ 2.6 h。`HANDOFF-real-model-run.md` 早前的 "282 tok/s / 1.0 h" 已更正。
- **⚠️ 发散发现（比性能重要）**：lr=1e-4 在真实数据上先降后崩——594 items/epoch 时从 1.46 升到
  11.63，最终停在 **12.42247 = ln(248320)**（logits 全均匀，softmax 饱和）；
  **lr=1e-5 稳定**（1.59→1.33 单调下降）。**与本轮 4 项优化无关**（均逐位等价、lr=1e-5 下正常；
  toy_5x 在 c=256 下早前也有同类现象）。**建议真实训练从 `-lr 0.00001` 起步。**

## 真实数据长跑稳定性（2026-11-21，PROFILE §20.5-20.7）：**发现系统性发散，先修正确性再谈性能**

- **LR 扫描（小样本 109 条，435 步）**：1e-4 在 ~100 步崩、1e-5 在 ~200-250 步崩、1e-6 稳定到 435 步。
- **全量语料 1 epoch**：lr=1e-5 在 ~250 步崩（1.487→0.859→3.36→7.88）；
  **lr=1e-6 也在 ~1100-1300 步崩**（1.487→1.200 谷底→2.62）。
- **规律：发散步数 × lr ≈ 1e-3，近似恒定** → 不是"LR 设大了"，而是**参数走出固定距离后必崩**。
  候选根因：①GDN/Hybrid 循环状态跨 batch 未复位（P6.4 开放问题）；②优化器状态累积/梯度尺度；
  ③模板化数据导致的病态损失面。
- **已排除**：本轮 4 项优化 + OUT_PROD f16（全关后 loss 轨迹**逐点相同**，1.590→1.328 / 0.765→6.096 /
  12.422）；坏样本（同一子集 epoch0 正常、epoch1 崩）；单纯 LR 过大（降 10× 只把发散推迟 5-10×）。
  顺带把"逐位等价"的证据从 toy 的 20 步扩展到真实数据的 **435 步**。
- **性能侧结论仍有效**：真实数据 1150-1190 ms/item，完整语料（5033 items）**~1.5 h/epoch**；
  但**在发散修好前长跑没有意义**——1.5 h 后拿到的是崩掉的适配器。
- 建议下一步优先做 P6.4 的 state-cache 对拍（半天、纯诊断），而不是继续压 2% 的算子。

## ⚠️ 夜间定位：训练"发散"是 **f16 饱和**，不是优化器/LR/我们的优化（2026-11-21，NIGHT-REPORT-1121-divergence.md）

- **现象**：真实 SFT 训练若干步后 loss 永久卡在 **12.42247 = ln(248320)**，acc=nan。
- **新探针** `GGML_OPT_PROBE_LOGITS=1`（`ggml-opt.cpp`，默认关，5ep md5 仍 `3136a022…`）读回 logits：
  - 发散前：`min=-15.9 max=18.6 nan=0`
  - 发散后：**`min=max=mean=-65504`，nan=0，行内 993276/993276 全相等**
- **判读**：`-65504` 是 **f16 的最小有限值**。logits 在 f16 路径上被钳到下界并全部相等 →
  softmax 均匀 → CE 恰好 = ln(V)。**不是数值爆炸，是输出表示被 f16 钳死。**
- **解释全部既有观测**：lr↑ 只是更快走到饱和距离（1e-4~100 步 / 1e-5~250 / 1e-6~1200；
  1e-7 跑 1450 步稳定）；wd/LR 衰减无效；AdamW 与 SGD 同样；LFM2 同样（它更快到 loss 0.005 再崩）；
  我们的 4 项优化全关后逐点相同。
- **修复方向**：①把训练图 logits/LoRA 输出路径强制 f32（治本，需逐节点定位 f16 环节，
  `llama-graph.cpp:2345` 已有 PREC_F32 但探针显示仍有 f16 介入）；②标签平滑或 logits clamp（治标）；
  ③暂时 `lr ≤ 1e-7`（稳定但几乎不学）。
- **附带**：CPU 后端训练 `-ngl 0` 直接段错误（rc=139），另案。

## f16 饱和的修复尝试：`GGML_VK_FORCE_F32_ACC`（2026-11-21 深夜，NIGHT-REPORT-1121 §12-16）

- **改动**：`ggml_vk_mul_mat_q_f16` 里新增 env `GGML_VK_FORCE_F32_ACC=1`，把累加精度强制成 F32
  （默认关；默认 5ep md5 仍 `3136a022…`）。验证：`pipe=` 从 `matmul_f16_f32_f16acc_aligned_1`
  变为 `matmul_f16_f32_aligned_1`。
- **效果（lr=1e-5，145 items/epoch）**：默认在 ~250 步崩到 12.422；开 F32_ACC 后 epoch1 稳在
  0.858、epoch2 到 0.718，**崩点推迟到 ~540 步**（这次是 logits 全 NaN，不再是 -65504）。
- **性能代价可忽略**（3 epoch：469 s → 446 s，噪声内）。
- **未根治**：只是把 f16 天花板换成 f32 —— logits 仍在无界增长（one-hot CE 的必然），
  500 步后 NaN。剩余候选：①某处仍以 f16 存储的激活（如 `llama-graph.cpp:3111` 的 attention
  `k` cast）；②LoRA delta / GDN 状态的 f16 路径；③需要标签平滑或 logit clamp 做外在约束。
- **当前可用的配方**：`GGML_VK_FORCE_F32_ACC=1` + `lr ≤ 1e-5` + 单次 ≤500 步
  （或每 500 步存适配器重开）。要长跑必须先解决无界增长。

## f16 饱和的修复尝试：`GGML_VK_FORCE_F32_ACC`（2026-11-21 深夜，NIGHT-REPORT-1121 §12-16）

- **改动**：`ggml_vk_mul_mat_q_f16` 新增 env `GGML_VK_FORCE_F32_ACC=1`，把累加精度强制成 F32
  （默认关；默认 5ep md5 仍 `3136a022…`）。验证：`pipe=` 从 `matmul_f16_f32_f16acc_aligned_1`
  变为 `matmul_f16_f32_aligned_1`。
- **效果（lr=1e-5，145 items/epoch）**：默认 ~250 步崩到 12.422；开 F32_ACC 后 epoch1 稳在 0.858、
  epoch2 到 0.718，**崩点推迟到 ~540 步**（这次是 logits 全 NaN，不再是 -65504）。
- **性能代价可忽略**（3 epoch：469 s → 446 s，噪声内）。
- **未根治**：只是把 f16 天花板换成 f32——logits 仍在无界增长（one-hot CE 的必然），500 步后 NaN。
  剩余候选：①仍以 f16 存储的激活（如 `llama-graph.cpp:3111` 的 attention `k` cast）；
  ②LoRA delta / GDN 状态的 f16 路径；③需要标签平滑或 logit clamp 做外在约束。
- **当前可用配方**：`GGML_VK_FORCE_F32_ACC=1` + `lr ≤ 1e-5` + 单次 ≤500 步（或每 500 步存适配器重开）。

## 收尾：clamp 受阻、CPU 段错误分诊、套件复验（2026-11-21，NIGHT-REPORT-1121 §17-19）

- **logit clamp 不可行（已撤销代码）**：`GGML_OP_CLAMP` 没有 backward（`ggml.c:8119` 直接 abort），
  TANH 也没有。SIGMOID 虽有反传但 `C·sigmoid(z/C)` 会把 logits 缩小 4×、等于改温度，不采用。
  留下的注释指向两条正路：①**标签平滑**（改 labels 值即可，kernel 不用动；半天，需解决
  "把 242 MB labels 一次性填成常数"）；②给 CLAMP 补反传（半天，新 op 双后端）。
- **CPU 训练段错误分诊**：`-ngl 0` 下 LFM2-230M **正常**（70 items、loss 0.794、acc 92.7%），
  Qwen3.5-0.8B **段错误**。⇒ 是 GDN/hybrid 特有，不是 CPU 训练普遍坏；也意味着对 Qwen 的
  数值对照暂时只能用 LFM2 替代。
- **复验**：默认 5ep md5 `3136a022…`；套件在默认与 `GGML_VK_FORCE_F32_ACC=1` 下均全绿
  （MUL_MAT 2426 / CONT 93 / OUT_PROD 71 / REPEAT_BACK grad 23115）。

## 标签平滑实测：未阻止发散（2026-11-21，NIGHT-REPORT-1121 §20-24）

- **实现**（kernel 侧，不动 labels）：两个 CE shader 把有效标签算成 `(1-eps)·onehot + eps/V`，
  eps 走 `p.param1`；host 读 `GGML_OPT_LABEL_SMOOTH`（默认 0）。eps=0 逐位退化为 one-hot
  （默认 5ep md5 仍 `3136a022…`；CE grad 套件 eps=0/0.1 都 23115/23115）。
- **结果**：eps=0.1、lr=1e-5 仍在 epoch2 崩到 12.42，终态与未平滑完全一致（logits 全 -65504）。
- **关键推论**：平滑把最优 logit gap 从 ∞ 限到 ~14.6，若发散由 CE 无界最优驱动就不该到 65504
  ⇒ **发散不是损失函数驱动的**，是某个与 CE 无关的放大器（候选：GDN/hybrid 循环状态在同一
  batch 内放大；LoRA 全层累积增益；某算子的 f16 路径）。
- **下一步必须是逐节点量程探针**（按名字读回指定节点、从 logits 往上游二分），而不是继续调 LR。
- 探针已知：`opt_ctx->outputs->src[1]` 为 nullptr（训练输出不是直接接在 lm_head mul_mat 上），
  所以上游定位不能靠这个字段，要走节点列表。
