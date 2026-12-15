# 夜间工作结果（2026-11-19 凌晨 → 早上）

## 一句话结论

训练主线（chunked 组合链）已把 **f16×f32 OUT_PROD 设为 llama-finetune 默认**：Qwen3.5-0.8B LoRA
从 **27 s/epoch 降到 4 s/epoch**，loss/适配器逐位不变（20 epoch 复跑 md5 相同）。fused GDN 反向的
Vulkan 4-kernel 也在本轮**用真实训练输入**验证并修掉了最后一个数值 bug（`dO[j]` 索引），e2e 与 CPU
回退对齐（0.11280 vs 0.11251）；但它仍比 CPU 单线程慢 4 倍（873 vs 215 ms/层），所以继续留在
`GGML_VK_GDN_BACK=1` 后面，等 lane 并行重写后再评估。

## 数值正确性（全部实测）

| 闸门 | 结果 |
|---|---|
| `test-backend-ops grad -o GATED_DELTA_NET -b CPU` | **23110/23110 通过** |
| `GGML_VK_GDN_BACK=1 test-backend-ops ... -b Vulkan0` | **0 FAIL，连续 3 次稳定** |
| 探针 FD 对比（S=16,Hq=1,Hv=2,T=8,B=1,K=2） | CPU 解析 vs FD ≤ **5.4e-4** |
| 探针 Vulkan vs CPU 解析 | ≤ **1e-6**（打印精度内逐位一致） |

夜里修掉的 5 个实质 bug（每一个都有可复现的失败签名）：

1. dS 种子里程碑覆盖（快照梯度被 q⊗dO 覆盖）→ dq 对、其余五个梯度全错
2. v_repeat>1 时 dq/dk 用 `=` 而非累加 → 多 v head 互相覆盖（Vulkan 改为 leader 归约）
3. alpha 对标量门控只写了 i=0（缺广播）→ states 全错
4. dscan 的未使用 v binding 被 SPIR-V 反射剔除 → descriptor 数断言
5. `ggml_vk_gdn_back_scan` 的 push constant 漏了 `sg1..sg3` 三个字段 → 后续字段整体错位

## 性能（真实单层形状 S_v=128, Hq=Hv=16, T=256, B=1, K=1）

| 实现 | states | scan+grads | 每层 |
|---|---|---|---|
| Vulkan 4-kernel（行并行） | 58.8 ms | 814.6 ms | **873 ms** |
| CPU 单线程参考 | 14.2 ms | 201.2 ms | **215 ms** |

根因：一行一个 invocation（local_size=1），内层 i 循环跨行 stride 访存 → cacheline 利用率 4/128。

## e2e（Qwen3.5-0.8B f16 LoRA r=8, c=256, toy_one, 2 epochs, 780M）

| 配置 | loss | 每 epoch |
|---|---|---|
| chunked 组合链（默认） | 0.16780 → 0.15659 | **27 s** |
| **chunked + f16 OUT_PROD（推荐）** | 0.16780 → 0.15659 | **4 s** |
| fused 前向 + fused 后向 CPU 回退（+f16 OUT_PROD） | 0.16672 → 0.11251 | **9-14 s** |
| fused 前向 + fused 后向 Vulkan（实验路径，修复后） | 0.16672 → **0.11280** | 38 s |

> ⚠️ 开放问题 1（仍在）：首个 loss 只差 0.06%（fused 0.16672 vs chunked 0.16780），但 1 步后 fused 0.1125
> vs chunked 0.1566——这是 **fused 前向 vs chunked 前向** 的差异（后向已对齐），疑似跨 batch/epoch 的
> state-cache 语义不同，需要单独对拍；fused 仍是 opt-in，不影响默认路径。
>
> ✅ 已解决（原开放问题 2）：训练图里 VK 后向与 CPU 不一致，根因是 `gdn_back_dscan.comp` 的 dS 种子
> 把 `dO[j]` 写成了 `dO[i]`（行索引写成列索引）。均匀输出梯度的 op 闸门/探针全部漏检；用
> `GGML_DUMP_GDN_DIR` dump 真实训练输入 + `tools/gdn_real_cmp` 重放定位。修复后 CPU/VK 六项梯度
> max|d| ≤ 4.8e-6，e2e loss 0.11280（CPU 回退 0.11251）。原"输出全零"是调试脚本读错图/时机的假象。
> 详细记录见 HANDOFF 的"已修"段。

## 系统层定位：27 s/step 花在哪（已查清）

给 `ggml_backend_sched_graph_compute_async` 加了 env 门控分段计时（`GGML_SCHED_TIMING=1`，保留为诊断）：

```
SCHED_TIMING nodes=12804 splits=368 plan=0.00 ms compute=27379.06 ms
  SCHED_SPLIT 352 backend=CPU     nodes=1  inputs=2 first=OUT_PROD time=73.96 ms
  SCHED_SPLIT 353 backend=Vulkan0 nodes=214 inputs=1 first=ADD     time=0.52 ms
  ...（共 184 个 CPU 单节点 OUT_PROD split，20-210 ms 每个）
```

**368 个 split 里 184 个是 CPU 上的单个 `OUT_PROD` 节点**（P6.2 的 f16×f32 类型门），
每个都要把梯度从 GPU 拉回 CPU → **强制全管道 drain** → ~18 s；Vulkan split 本身只有 0.1-10 ms。
这也解释了为什么删掉 8k 节点的 fused 路径没有提速——split 数由这些 CPU 节点决定。

打开已实现的 f16 OUT_PROD 变体后：`splits=2`、**27 s → 4 s（6.75×）**、loss 逐位相同。
> **更正（11-19 复测）**：早先记的 `GPU compute 315 ms` 是 `compute_splits` 的提交/录制时间，不是 GPU 执行。
> 当前默认一步：提交 540 ms（12 802 节点），之后 `SCHED_SYNC` 再等 **4.4 s** → 4 s/epoch 是 **GPU 真的在跑
> 12.8k 个 chunked 小节点**（~0.34 ms/节点、~0.2 TFLOP/s、约 5% 峰值）；f16 OUT_PROD 消掉的是 184 个
> CPU split 造成的管道 drain，不是 GPU 计算本身。

## 关键发现

- LoRA 默认 targets 覆盖 GDN 投影，所以 **GDN 反向确实在训练图里**（调度器 debug 可见 18×522M + 18×7M 节点在 Vulkan split）。
- 之前 perf logger 表里看不到这些节点，是因为 perf logger 在第三次 graph compute 前就断言退出（`GGML_ASSERT(ctx->compute_ctx.expired())`），表只覆盖了前向。这个断言是上游既有问题，与本次改动无关。
- 默认配置（chunked）没有回归：27 s/epoch 与之前一致。

## 更重要的结论：27 s/step 的主因不在 GDN 反向

| 路径 | 图节点量级 | 每 step | GDN 反向成本 |
|---|---|---|---|
| CPU（历史数据，LoRA c=256） | — | **5-7 s** | CPU 组合链 |
| Vulkan chunked（默认） | ~19k | **27 s** | 全部在 GPU，~2-5 s |
| Vulkan chunked + f16 OUT_PROD | ~19k | **4 s** | 全部在 GPU |
| Vulkan fused（后向 CPU 回退） | ~15k | 9-14 s | ~5-10 s CPU |

- 27 s 的 18 s 是 184 个 CPU `OUT_PROD` split 的 drain（见上节），剩下 ~9 s 是 GPU 工作 + 录制；
- 打开 f16 OUT_PROD 后 4 s，说明**节点数量不是瓶颈**（19k 节点照样 4 s），瓶颈是跨后端 split；
- 因此 **GDN 反向 kernel 的优化天花板很低**（它现在值 ~1-6 s/step，且被 CPU 回退掩盖）。

## 下一步

**A. 训练稳定性/正确性（优先）**
1. ~~让 `GGML_VK_OUT_PROD_F16` 成为训练默认~~ —— **已完成**（finetune 启动时进程内默认开启，`-ot` 时禁用，env 可覆盖）；
2. ~~查清 fused Vulkan GDN 反向在训练图里输出全零~~ —— **已完成**：实为 dscan 的 `dO[i]`/`dO[j]` 索引 bug，
   已修复并用真实训练输入 + 非均匀 grad 回归门验证；
3. 解释 fused vs chunked 的 loss 轨迹差异（首步差 0.06%、一步后分开）—— 现在可以确定是 **前向** 差异
   （后向已对齐），重点对拍跨 batch/epoch 的 state-cache 语义。

**B. Kernel 层**：`gdn_back_dscan.comp` / `gdn_back_states.comp` 按 `gated_delta_net.comp` 的
`LANES_PER_COLUMN=32` 模式重写（workgroup=(head,seq)，lane 持 i 维，ddelta 用 subgroup/shmem 归约，j 顺序循环），
预期 873 → ~50-100 ms/层。

**C. 训练默认配置的长跑复核（已完成）**：20 epoch ×2（适配器 md5 相同）、慢路径控制组 loss 序列逐位相同、
c=512 数据集足够时正常（toy_one 太短会触发 dataset 初始化断言——需 `tokens ≥ n_ctx+stride`）。
事件日志：3 天内的 LiveKernelEvent 141 均出现在重 GPU 负载下，但 20-epoch 复跑与 c=512 跑均为 0 次，
不能归因于 f16 变体；长跑后建议查一次 1001 事件。

验证命令：
```
tools/gdn_back_bench.exe vk 128 16 16 256 1 1      # 对比 873 ms/层
tools/gdn_back_bench.exe cpu 128 16 16 256 1 1     # 对比 215 ms/层
tools/gdn_sched_probe.exe 128 16 16 32 1 1         # sched 下 op 级正确性
```

## 复现命令

```
# 数值闸门
GGML_VK_GDN_BACK=1 build-vk/bin/test-backend-ops grad -o GATED_DELTA_NET -b Vulkan0
build-cpu/bin/test-backend-ops grad -o GATED_DELTA_NET -b CPU

# 探针（CPU vs Vulkan，含全 scratch dump）
tools/gdn_back_probe.exe cpu > probe_cpu.log
tools/gdn_back_probe.exe vk  > probe_vk.log
python tools/probe_cmp.py probe_cpu.log probe_vk.log

# 内核计时（真实形状）
tools/gdn_back_bench.exe vk  128 16 16 256 1 1
tools/gdn_back_bench.exe cpu 128 16 16 256 1 1

# e2e（推荐配置：chunked + f16 OUT_PROD，4 s/epoch）
GGML_VK_OUT_PROD_F16=1 GGML_VK_OUT_PROD_F16_MAX_K=0 build-vk/bin/llama-finetune.exe -m qwen35-08b-f16.gguf -f toy_one.txt \
  -c 256 -b 256 -ub 256 --epochs 2 --val-split 0 -lr 0.0001 -t 8 -ngl 99 --lora-r 8 -o out.gguf

# e2e（fused 前向 + CPU 后向）
LLAMA_TRAIN_FUSED_GDN=1 build-vk/bin/llama-finetune.exe ...（同上）

# split/录制计时诊断
GGML_SCHED_TIMING=1 build-vk/bin/llama-finetune.exe ...
```

## 早上更新（2026-11-19 10:35-11:00）：训练默认已切换 + 长跑复核

### 1. f16×f32 OUT_PROD 成为 llama-finetune 默认（代码已改，未提交）

`examples/training/finetune.cpp` 在 `llama_backend_init()` 之前做进程内设置（不碰系统/用户环境变量）：

- 默认 `GGML_VK_OUT_PROD_F16=1` + `GGML_VK_OUT_PROD_F16_MAX_K=0`；
- `GGML_VK_OUT_PROD_F16=0` 可显式退出；用户自己设置的 env 优先（不会被覆盖）；
- 检测到 `-ot/--override-tensor`（`params.tensor_buft_overrides` 有非空 pattern）时**不启用**并打 WRN，
  主动避开 0x119 的组合（f16 变体 + token_embd 上设备）。

实测（无 env 变量，直接跑）：

| 配置 | 结果 |
|---|---|
| 默认 2 epoch | 5 s + 4 s，loss 0.16780→0.15659，适配器 md5 与旧 fast/chunked 一致 `88982241…` |
| `-ot 'token_embd\.weight=Vulkan0'` 1 epoch | WRN 出现、慢路径 37 s、正常保存、无崩溃 |
| 默认 20 epoch | loss 0.16780→0.00796，exit 0，适配器与第二次 20-epoch 跑 **md5 相同** `c226bd88…` |
| `GGML_VK_OUT_PROD_F16=0` 5 epoch（控制组） | 每 epoch 30-36 s，loss 序列与 20-epoch 的前 5 个**完全相同** |
| 默认 r16 2 epoch | 4 s/epoch，loss 0.16780→0.15853（r16 是 harp 主线常用秩） |
| c=512, toy_one | **启动断言**：datasets 需要 `tokens ≥ n_ctx + stride`；用 5×toy（9500 B）后 6 batch/epoch、~9.7 s/batch、loss 0.334→0.296 正常 |

### 2. GPU 看门狗事件复核（重要，别误读）

事件日志（Application 1001 / LiveKernelEvent）3 天扫出：

- 11-18 21:05-21:14：LFM2 全参 Vulkan 训练期间，多次 P1=141/15f/a1000001（紧接 0x119 重启之后）；
- 11-19 00:34-00:35：两次 P1=141（夜间，fused/组合链实验期间）；
- 11-19 10:45:38 与 10:46:10：第一次 20-epoch 跑期间，两次 P1=141。

**两次 141 都发生在第一次 20-epoch 跑，但进程 exit 0、loss 连续**；随后：
- 控制组慢路径 5 epoch（~2.5 min 满载）**0 事件**；
- 第二次 20-epoch fast 跑（~1.6 min）**0 事件**，loss/适配器与第一次逐位相同。

⇒ 不能把 141 归因于 f16 变体（慢路径没有、复跑也没有）；更像是 780M 在显示+计算共享引擎上的偶发
TDR/看门狗，被邻近的桌面/驱动活动触发。它和 0x119（蓝屏 bugcheck）不是同一类：141 是内核看门狗恢复，
进程通常无感。后续长跑仍建议跑完查一次事件日志（命令见下）。

### 3. 训练图 VK 后向 bug 已定位并修复（本轮最重要的正确性发现）

上一版报告里的"BACK 输出全零"是调试脚本读错图/时机的假象；真实问题是 **fused Vulkan 后向在真实训练图上
数值不对**（2 epoch loss 0.15343 vs CPU 回退 0.11251，而单 op 闸门/探针全绿）。

- 诊断钩子：`GGML_DUMP_GDN_DIR=<dir>` 在 `ggml_opt.cpp` 里 dump 训练图第一个 BACK 节点的
  q/k/v/g/beta/state/grad 以及 BACK_STATES 的 scratch（547 MB）；新增 `tools/gdn_real_cmp.cpp` 用真实数据
  重放 BACK，CPU vs VK，并做 T=1/2/3/…/256 截断扫描。
- 复现签名：dq 逐位一致；dk/dv/dg/dbeta/dstate 大错；**T=1 时 dstate 对行 j 完全不变**（所有 j 相同）。
- 根因：**`gdn_back_dscan.comp` 的 dS 种子写成 `data_grad[dO_off + i]`，应为 `[dO_off + j]`**
  （dO 是行 j 的标量）。均匀输出梯度时 `dO[i]==dO[j]`，所以 `test-backend-ops grad`（标量 `sum_of_out`）
  与旧探针（grad=ones）全部漏检。
- 修复与验证：
  - 真实输入重放：六项梯度 CPU vs VK **max|d| ≤ 4.8e-6**（T=1…256 全部）；
  - `gdn_back_probe` 改为**非均匀 grad** 后：CPU 解析 vs FD ≤2.6e-4、VK vs CPU ≤1e-6（长期回归门）；
  - e2e fused+VK：0.16672 → **0.11280**（CPU 回退 0.11251），复跑适配器 md5 相同 `780185eb…`；
  - `test-backend-ops grad -o GATED_DELTA_NET`：CPU **23110/23110**、Vulkan（`GGML_VK_GDN_BACK=1`）**0 FAIL**。
- 诊断 env（默认关）：`GGML_VK_GDN_DEBUG=1`、`GGML_VK_GDN_BACK_STATES/SCAN=0|1`、`GGML_DUMP_GDN_DIR`。

### 4. "为什么慢"逐 kernel 归因（11-19 复测）

**fused 后向（873 ms/层）**：给 `ggml_vk_gdn_back_scan` 加 `GGML_VK_GDN_BACK_SKIP`（bit1 跳 dscan、bit2 跳
grads，仅用于计时），用 bench 相减：

| 部分 | Vulkan | CPU 单线程 | 占 VK 总时 |
|---|---|---|---|
| back_states | 62-64 ms | 16.9 ms | 7% |
| dscan（反向递推） | 83 ms | — | 9% |
| grads（六梯度组装） | **746 ms** | — | **85%** |
| 合计 | ~880 ms | 243 ms（dscan+grads 226.5） | 3.6× |

- 标度：scan+grads 随 T 线性（64/128/256 → 262/458/847 ms）、随 S²（S=64 → 212 ms，4.0×）；
  与 CPU 的差距稳定 ~4× ⇒ 每工作项 lane 效率问题，不是算法复杂度。
- 机制：三个 shader 都是 `local_size_x=1`，780M subgroup/warp=64 ⇒ **每条 wave64 只有 1 个活跃 lane，
  63/64 SIMD 空转**；全 GPU 只有 ~48 条 wave 并发（12 CU × 4 SIMD），有效并行度 ~48 个延迟受限标量线程。
  grads 还按列访问 S_v×S_v 状态矩阵（stride 512 B，32× cacheline 放大），每 (t,h) ~5·S_v² 标量 MAC（整层 ~336 M）。
- 修复方向：lane 并行重写（workgroup=(head,seq)，32 lane 持 i 维，subgroup 归约 j），预期 880 → ~30-80 ms/层。
- **fused 前向也不快**：同一 bench 的 `forward alone` = 14.4 ms/层（CPU 单线程 3.8 ms，3.8×）。前向 kernel
  已是 `LANES_PER_COLUMN=32`+subgroup 的成熟实现，说明瓶颈不止 lane 利用率：每层状态工作集
  S²·H·4B = 4 MB，进得了 CPU 的 16 MB L3，进不了 iGPU 的 ~2 MB L2，串行 T 递推每步回 DRAM →
  这类 recurrence 上 GPU 无优势；chunked（递推→chunk 级 matmul）才是当前默认且最快的原因。
- **与 CPU torch 基线对比**：默认 4 s/256 token ≈ 57 tok/s ≈ CPU torch 基线 53 tok/s；双方有效算力
  都约 0.25 TFLOP/s（780M f16 峰值的 ~3%）。这个规模训练是**小算子/访存受限**，iGPU 峰值算力用不上；
  再提速要靠更大有效 batch（显存受限）或更粗的算子/更少节点，而不是继续抠单个 kernel。

**默认 chunked 路径（4 s/epoch）**：提交 540 ms + GPU 执行 4.4 s（12 802 节点）。瓶颈是 GPU 上大量小节点的
执行效率（~0.2 TFLOP/s），不是调度/录制；要再降需要更粗的算子（fused 后向）或更少的节点。

### 5. 复跑命令（默认路径，不再需要 env）

```
build-vk/bin/llama-finetune.exe -m qwen35-08b-f16.gguf -f toy_one.txt \
  -c 256 -b 256 -ub 256 --epochs 20 --val-split 0 -lr 0.0001 -t 8 -ngl 99 --lora-r 8 -o out.gguf

# 查 TDR/看门狗（近 10 分钟）
powershell -NoProfile -Command 'Get-WinEvent -FilterHashtable @{LogName="Application"; Id=1001; StartTime=(Get-Date).AddMinutes(-10)} | Where-Object { $_.Message -match "LiveKernelEvent" }'

# fused 后向（修复后）e2e
LLAMA_TRAIN_FUSED_GDN=1 GGML_VK_GDN_BACK=1 build-vk/bin/llama-finetune.exe ...（同上，--epochs 2）

# 真实训练输入对拍（先 dump，再 CPU vs VK 重放）
LLAMA_TRAIN_FUSED_GDN=1 GGML_DUMP_GDN_DIR=$PWD/gdn_dump build-vk/bin/llama-finetune.exe ... --epochs 1
tools/gdn_real_cmp.exe gdn_dump 128 16 16 256 1 1

# 非均匀 dO 回归探针
tools/gdn_back_probe.exe cpu > probe_cpu.log
tools/gdn_back_probe.exe vk  > probe_vk.log
python tools/probe_cmp.py probe_cpu.log probe_vk.log
```

## 12:00 更新：GPU 训练为什么比 GPU 推理慢 9×——根因是 OUT_PROD 慢核（已修，3.2-4.3×）

起因：用户指出「推理时 GPU 比 CPU 快很多倍，训练没理由比 CPU 慢」。实测证明这个判断是对的。

### 1. 同机同模型推理基线（llama-bench，qwen35-08b-f16）

| 后端 | pp256 | tg |
|---|---|---|
| Vulkan (780M) | **1578 tok/s** | 38.2 tok/s |
| CPU (8 线程) | 316 tok/s | 17.4 tok/s |

GPU prefill 是 CPU 的 **5.0×**。而训练一步 256 token 当时要 4.4 s（≈58 tok/s 等价），
按 fwd+bwd ≈ 3× 前向 FLOP 算本应 ~0.49 s —— **9× 的效率差距**。

### 2. 逐节点 GPU 时间戳（GGML_VK_PERF_LOGGER=1，每个节点 timestamp）

- 训练图 12802 节点：**6.03 s**（logger 自带每节点 barrier；正常路径 4.4 s）；
- 其中前向子图 1441 节点仅 **31.4 ms** → 99.5% 在反向；
- **OUT_PROD 1613 × 2985 µs = 4.82 s（80%）**；第一次调用 2.53 s 是 pipeline 创建，稳态均值 ~1.4 ms；
- 同形状对比：`MUL_MAT f16 m=3584 n=256 k=1024` = **1.2 ms**，而 `OUT_PROD 3584×256` = **25–30 ms（~25×）**；
- `SSM_CONV_BACK` 18 × 10.76 ms：pipeline 以 workgroup `{1,1,1}` 创建 → **160 万个单线程 workgroup**。

根因：MUL_MAT 反传的 `dX = W·dY` 走 `ggml_out_prod(W, transpose(dY))`。out_prod 的 shader 是
标量逐元素 kernel（每线程对 K 循环、按列主序读 W），W 的收缩维（ne1）不连续 → 访存放大且无 tiling。

### 3. 修复

1. `ggml/src/ggml.c`（MUL_MAT backward 的 `src1_needs_grads` 分支）：当 src0 为 F16/F32/BF16、**连续**、
   ≥64K 元素、且 dY 列数 ≥8 时，改为 `ggml_mul_mat(cont(transpose(src0)), grad)` 并
   `ggml_prec_set_acc(..., GGML_PREC_F32)`；matvec（n=1）与非连续/padded view 仍走 out_prod。
2. `ggml/src/ggml-vulkan/ggml-vulkan.cpp` + 两个 shader：SSM_CONV_BACK workgroup `{1,1,1}` → `{256,1,1}`
   （dispatch 元素数不变，shader 用 gl_GlobalInvocationID + 边界 guard，数值等价）。

### 4. 实测（Qwen3.5-0.8B f16 LoRA r=8, c=256, toy_one, 780M）

| 指标 | 修复前 | 修复后 |
|---|---|---|
| 一步（SCHED_SYNC） | **4418 ms** | **1032 / 1400 ms** |
| perf 训练图总时 | 6.03 s | **1.56 s** |
| epoch0 loss | 0.16780 | **0.16780（一致）** |
| epoch1 loss | 0.15659（基准） | **0.15634（差 0.16%）** |
| 20 epoch loss 终值 | 0.00796 | 0.00815 |
| 20 epoch 墙钟 | ~1.6 min（4.8 s/ep） | **~34 s（~1.4 s/ep）** |

loss 轨迹逐 epoch 对齐（0.16780/0.15634/0.14893/0.13266/0.10898/0.08116/0.05958… vs
基准 0.16780/0.15659/0.14725/0.13236/0.10878/0.07995/0.06011…），差异来自归约顺序，不是发散。

### 5. 精度坑：Vulkan MUL_MAT 默认 f16 累加（重要）

- 后端 `ggml_vk_prec_allows_f16acc` 对 `GGML_PREC_UNDEFINED` 返回 true ⇒ 矩阵 GEMM 默认 **f16 累加**；
- `tools/outprod_mm_cmp` 实测：K=1024/3584 的长归约相对误差 **1–2%**（max|d| 0.4–2.4，量级 31–108），
  而 out_prod / n=1 matvec 是 ~1e-6；
- 因此新后向路径必须 `GGML_PREC_F32`：不设时 epoch1 loss 0.15862（偏 1.3%），设了 0.15634（偏 0.16%），
  且速度没有变慢（1032/1400 vs 1204/1479 ms）；
- **前向仍默认 f16 累加**（llama.cpp 既有行为，只在 logits/attention 等少数位置设 F32）。
  CPU-only 首 loss 0.16504 vs Vulkan 0.16780（1.7% 差异）就是这个固有精度差，不是本次改动引入的。

### 6. 修复后的热点（perf logger，含每节点 barrier；实际 e2e 更快）

| 项 | 时间 | 说明 |
|---|---|---|
| MUL_MAT | 575 ms | 含新 dX（f32 累加）与原有 GEMM |
| OUT_PROD | 282 ms | 剩余是 GDN chunked 小 GEMM（batch=16）+ LoRA dA/dB |
| CONT | 216 ms | 权重转置拷贝；最大单节点 lm_head `248320×1024` = **76 ms** |
| ADD/MUL/SCALE/UNARY/ACC | 243 ms | 元素级，12k 节点的小算子汤 |
| REPEAT_BACK | 68 ms | 其中 `1×1×1×16` 节点 54 × 990 µs |
| SSM_CONV_BACK | 48 ms | 修复前 194 ms |
| SOLVE_TRI/CONCAT/RMS_NORM/SILU_BACK | ~56 ms | |
| CROSS_ENTROPY(+back) | 38 ms | 每步一次 |

下一步候选（按性价比）：out_prod 4-wide 向量化（剩余 282 ms → ~100 ms）、
tiled transpose 优化（216 ms，主要是 lm_head 的 76 ms + 48×0.92 ms）、
GDN chunked 小 GEMM 改走 mul_mat（~200 ms，需小心）、更大 ubatch（c=512，摊销节点开销）。

### 7. 验证清单（本轮）

- `tools/outprod_mm_cmp.exe cpu|vk`：新路径 vs out_prod vs f64（f16/f32、padded view、batch、n=1、真实形状）；
- `tools/ssm_conv_back_cmp.exe cpu|vk`：n_s=1 真实形状与 f64 差 ≤2e-6；n_s>1 的 grad_c 偏差在 CPU 上同样存在（既有问题，模型只用 n_s=1）；
- `test-backend-ops grad -o GATED_DELTA_NET`：CPU **1/1**、Vulkan（`GGML_VK_GDN_BACK=1`）**2/2** 通过；
- 20 epoch ×2 复跑：适配器 md5 **完全相同**（`d0dc97429d6b1f796a3318c1a2bb76e9`），loss 终值均为 0.00815。

复现：

```
# 推理基线
build-vk/bin/llama-bench.exe -m qwen35-08b-f16.gguf -p 256 -n 64 -ngl 99 -r 3
build-cpu/bin/llama-bench.exe -m qwen35-08b-f16.gguf -p 256 -n 32 -ngl 0 -r 2 -t 8

# 逐节点 GPU 时间戳（+可选逐节点 dump）
GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=1 GGML_VK_PERF_NODES=perf_nodes.txt \
  build-vk/bin/llama-finetune.exe -m qwen35-08b-f16.gguf -f toy_one.txt -c 256 -b 256 -ub 256 \
  --epochs 1 --val-split 0 -lr 0.0001 -t 8 -ngl 99 --lora-r 8 -o perf.gguf

# 新路径对拍
tools/outprod_mm_cmp.exe cpu && tools/outprod_mm_cmp.exe vk
tools/ssm_conv_back_cmp.exe cpu && tools/ssm_conv_back_cmp.exe vk
```

## 20:30 更新：OUT_PROD 分块核试验（负结果）+ 一次误回滚的恢复

### 1. tiled OUT_PROD：正确但无收益，已放弃

针对剩余 282 ms 的 OUT_PROD（GDN 小 GEMM ~182 ms + LoRA 窄输出 ~93 ms），实现了 16×16 shared-memory
tile kernel（每 workgroup 只加载一次 K tile），保留标量核并用 `GGML_VK_OUT_PROD_SCALAR=1` 做同二进制 A/B。

- 正确性：全套 `OUT_PROD` **71/71** 通过，所有形状 checksum 与标量逐位一致。
  实现初期有个 dispatch bug：向 `ggml_vk_dispatch_pipeline` 传了 tile 数，又除以 16，只算 1/16 输出；
  改成传矩阵维度后修复。
- 性能（同 exe，50 iter，关闭 perf logger）：128×64×64×16 0.93→1.21 ms、64×128×64×16 0.35→0.31、
  128×128×128×16 0.77→0.87、256×256×256×8 1.94→1.99。**混合且多数持平/更慢。**
- 判断：瓶颈不是 A 的列主序全局读取，而是每线程只算 1 个输出、没有寄存器分块（每个 shared load 仅 2 FLOP）。
  真正的下一步需要 4×4/8×8 register blocking，收益不确定，暂缓。
- 代码已完全回退（shader 删除、pipeline/dispatch 撤销），未进入训练主线。

### 2. 误回滚事故（已完全恢复）

回退 tiled 时执行 `git checkout -- <三个文件>`，把文件里**历史未提交改动**一并清掉。已通过 ZCode 会话
工件里的完整 `beforeContent` 快照恢复（取 tiled 实验之前的版本，存于 `recover/*.pre`）。

恢复验证：
- diffstat 与事故前一致：`ggml-vulkan-types.h +7`、`ggml-vulkan.cpp +438`、`vulkan-shaders-gen.cpp +13`；
- `test-backend-ops test -o OUT_PROD -b Vulkan0` **71/71**；GDN grad CPU OK、Vulkan **23110/23110**；
- SSM_CONV_BACK 真实形状（4/259/6144/1）CPU/VK 均 ≤2e-6（n_s>1 的 grad_c 偏差在 CPU 上同样存在，既有问题）；
- 5 epoch LoRA 适配器 md5 **`bb7b357da6a01ae5b409fdda78f09834`**，与事故前 `opt4_scalar_5ep.gguf` 逐位相同；
  loss 0.16780/0.15634/0.14893/0.13266/0.10898 完全一致；墙钟 14.86 s vs 14.78 s。

**规则**：未提交工作区禁止 `git checkout --` / `git restore` / `git reset --hard`；撤销实验只能逆向 Edit，
改前先备份到 `recover/`。详见 HANDOFF 同名小节。


## 21:05 更新：4×4 寄存器分块 OUT_PROD 落地（上一负结果的直接后续）

- 新核 `out_prod_block4.comp`：每线程 4×4 输出、64×64 tile、k 循环 8 load/16 FMA，手工展开保证
  累加器在寄存器；任意 nb stride（含转置 b、padded view）。
- 选择条件：f32 且 ne0/ne1≥64、输出≥65536；`GGML_VK_OUT_PROD_BLOCK4=0` 回退 scalar。
- 正确性：bench f64 参考 err_rel ≤3.9e-6；OUT_PROD **71/71**；GDN grad Vulkan **23110/23110**；
  5 epoch md5 与标量 **逐位相同**，loss 轨迹一致。
- 性能：128×64×64×16 0.89→0.32 ms（2.8×）、128×128×128×16 0.88→0.28（3.2×）、
  256×256×256×8 2.77→0.66（4.2×）；perf 节点 OUT_PROD 322→178 ms，全图节点 1833→1583 ms。
- 5 epoch LoRA 墙钟 14.8 s → 12.5 s。剩余窄形状（ne=8，~87 ms）下一步做沿窄轴 4 分块。

## 21:40 更新：窄形状用 K 展开解决，narrow8 实验被否

- `out_prod_narrow8`（窄轴分块）：只有 n=3584 受益，且被 K 展开后的标量核反超（0.60 vs 0.68 ms），
  已完全移除。
- `out_prod.comp` K 循环 4× 展开（8 个独立 load，求和顺序不变）：窄形状与 f16 全部 ~2×，
  checksum 逐位不变。
- 最终逐节点：OUT_PROD 322→**130 ms（−60%）**；5 epoch 墙钟 14.8→**12.0 s**；
  loss/md5 与标量基线逐位相同；OUT_PROD 71/71、GDN grad 23110/23110。

## 23:10 更新：f16 权重转置核落地（CONT 79.7→46.8 ms/节点）

- 定位：`ggml.c:7269-7289` 的 `mul_mat(W^T, grad)` 路线每步物化权重转置（token_embd 78 ms + 18×qkv 2.4 ms）。
- 新 `copy_transpose_tiled.comp`：128×64 tile、16B 向量读写、shared uint 暂存、严格选择条件 + env 回退。
- 结果：token_embd **79.7→46.8 ms（23.5 GB/s）**、qkv **~2.3→~1.2 ms**、CONT 合计 −93 ms（该窗口）。
- 验证：CONT 93/93（含新增大形状/回退形状）、transpose_cmp 0 mismatch（2D/4D/奇数/f32）、
  5ep md5 与 loss 逐位不变、GDN grad 23110/23110。
- 极限观察：同尺寸连续拷贝 57 GB/s，转置 23.5 GB/s；64×64/64×128/128×64 三种 tile 上限一致，
  判断为 DRAM strided 极限。下一步若要再省 ~100 ms/epoch，需权重转置缓存或 transposed-A mul_mat。
