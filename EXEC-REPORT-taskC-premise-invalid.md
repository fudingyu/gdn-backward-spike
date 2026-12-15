# EXEC-REPORT：任务 C 前置核查 — c=512 放行前提已被推翻（2026-11-20）

执行者：执行 Agent（按 EXEC-MANUAL-next-optimizations.md §4 / §末"代码现实不符先停"条款）。
工作区：`C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp`（未提交，本任务 **未改任何生产代码**）。

## 0. 结论（重要）

**任务 C 的前提不成立，按手册红线停止，不强行实现 fused CE。**
手册 §4.1 写明"c=512 训练在 780M 反向图分配 OOM，直接原因之一是 one-hot labels 物化 1.5GB"，
fused CE 的全部动机就是消除这个 OOM。但**当前代码状态下 c=512 直接跑通，无任何 OOM**：

- 无 env：`run_c512_probe5x.log` / `run_c512_2ep.log` — 1ep 和 2ep 都完整跑完，适配器正常保存。
- 开缓存（默认预算已由任务 A 提到 1536，149/149 全量、1417 MB）：`run_c512_cache.log` — 同样跑通，loss 与无缓存逐位一致。
- 数据前提：手册要求的 `tokens ≥ n_ctx + n_ctx/2` 用 `toy_5x.txt`（9500 B，6 batch）满足；
  用 `toy_one.txt`（token 不足）会在 dataset 初始化触发 `ggml.c:1812` 张量维度断言——这是手册 §1.5 已知的数据量坑，与 CE/显存无关。

fused CE 要解决的"内存不够"已不存在，而新增 `GGML_OP_CROSS_ENTROPY_LOSS_SPARSE` 是
ggml.h/ggml.c/CPU ops/Vulkan shader+pipeline+meta/tests/finetune 至少 8 文件的双后端全栈改动，
且逐位对拍硬门禁（sparse 与 one-hot loss/dlogits 逐位一致）实现风险高。在收益前提消失的情况下
强行做，违反手册"遇到代码现实不符先停、加法式、不重构无关代码"的红线。

## 1. 实测证据

### 1.1 c=512 1ep（toy_5x.txt，数据前提满足）
```
$L -m qwen35-08b-f16.gguf -f toy_5x.txt -c 512 -b 512 -ub 512 \
  --epochs 1 --val-split 0 -lr 0.0001 -t 8 -ngl 99 --lora-r 8 -o out_c512_probe5x.gguf
EXIT=0
loss: 0.33426 → 0.32555 → 0.31322 → 0.31003 → 0.30218 → 0.29549（单调下降）
0.22.862 I main: saving the LoRA adapter to 'out_c512_probe5x.gguf'  (25,214,720 B)
```
无 assert / OOM / DEVICE_LOST。日志 `run_c512_probe5x.log`。

### 1.2 c=512 2ep（放行验收核心）
```
$L ... --epochs 2 ... -o out_c512_2ep.gguf
EXIT=0
epoch0: 0.33426 → 0.29549    epoch1: 0.24829 → 0.20396（单调下降）
~19-21 s/epoch（6 batch × 512 token ≈ 3072 token/epoch → ~150-160 tok/s）
0.42.014 I main: saving the LoRA adapter ...
```
日志 `run_c512_2ep.log`。**手册 §4.2 的 c=512 放行验收（不 OOM、正常保存、loss 下降、n_batch/n_ubatch=1）已全部自然满足。**

### 1.3 c=512 开缓存（任务 A 新默认 1536）
```
GGML_CACHE_FROZEN_TRANSPOSES=1 GGML_CACHE_FROZEN_TRANSPOSES_STATS=1 $L ... --epochs 1
EXIT=0
materialized=149 entries=149 bytes=1417.0 MB，稳态 149/149 hits
loss 轨迹与无缓存逐位一致（0.33426 → 0.29549）
```
日志 `run_c512_cache.log`。缓存 1417 MB + c=512 同时成立，无 OOM——彻底否定"one-hot 1.5GB 导致放不下"的判断。

### 1.4 数据前提不足时的行为（对照）
`toy_one.txt`（1900 B，~1.4k token）跑 c=512 → `ggml.c:1812 GGML_ASSERT(INT64_MAX / ne[i] > current_nelements) failed`，
发生在 dataset 初始化的张量维度计算（负数回绕），即手册 HANDOFF 提到的"c=512 需 tokens ≥ n_ctx + n_ctx/2"坑，
**不是训练/OOM bug**。日志 `run_c512_probe.log`。

## 2. 为什么前提会被推翻（分析）

1. **HANDOFF P6.1 的"c=512 OOM"是 2026-11-18 早期的判断**（当时还未做 OUT_PROD 修复、gallocr 生命周期复用、
   f16 OUT_PROD 默认开启、转置缓存等一整轮优化）。本轮任务 A/B 的代码状态已远好于彼时。
2. **one-hot labels 的实际驻留被高估**：`ggml_opt_labels` 是 `[vocab, n_ubatch]` f32（c=512 时 508 MB，非 3×1.5GB——
   3× 是含梯度/中间视图的重复计数，且 gallocr 按生命周期复用）。LoRA 冻结基座后这部分在 7.93 GiB 堆内可容纳。
3. **c=256 → c=512 的吞吐杠杆依然成立**（n 翻倍、tile 数翻倍），但**不需要 fused CE 来"放行"**——直接把 `-c/-b/-ub` 设为 512 即可。

## 3. 对后续决策的建议（供用户裁定）

- **任务 C 原目标"放行 c=512"已经达成**（无需代码改动）。若用户仍要 fused CE 的"省 508 MB 内存"本身
  （为更大 batch / 更大模型腾空间），需在汇报中重新定义目标与收益，再决定是否投入 1-2 天做双后端全栈改动。
- 若认可"前提已消失"，则任务 C 可关闭；下一个真正有收益的是任务 D（fused GDN lane 并行），
  但它有 state-cache 语义对拍（P6.4 开放问题）前置门槛，且需用户确认投入。
- 本任务**未改生产代码、无需备份**（recover 无新增目录）；只新增本报告。

## 4. 产出文件

`EXEC-REPORT-taskC-premise-invalid.md`、`run_c512_{probe,probe5x,cache,2ep}.log`、`run_c256_2ep.log`。
临时适配器 gguf 已清理。所有改动文件仍只有任务 A（ggml.c）与任务 B（ggml-vulkan.cpp），均未提交。
