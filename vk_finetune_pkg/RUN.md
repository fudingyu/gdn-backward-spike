# Qwen3.5-0.8B GDN 训练 — Vulkan 便携包（16 GB iGPU 机器）

## 这是什么
llama.cpp fork（含手写的 GDN 训练链 backward 规则：SIGMOID/CONCAT/PAD/DIAG/TRI/CUMSUM/
SOLVE_TRI/SSM_CONV_BACK + FLOOR/CEIL/ROUND/TRUNC + LoRA 训练 API），已通过 test-backend-ops
grad 有限差分对拍（CPU+Vulkan 双后端）。llama-finetune 已接线：训练图自动走 chunked 组合链
（fused GATED_DELTA_NET 无 backward，推理不受影响）。

## 包内容
- llama-finetune.exe      Vulkan 后端训练工具（含 --lora-r；ggml 静态链接）
- libgcc_s_seh-1.dll / libstdc++-6.dll   MinGW 运行时
- qwen35-08b-f16.gguf     基座 F16（1.41 GiB，LoRA 用）
- qwen35-08b-f32.gguf     基座 F32（2.81 GiB，全参用）
- toy_train.txt           烟测文本（多 shard）
- toy_one.txt             单 shard 文本（跨 epoch 看 loss 递降最直观）
- RUN.md                  本文件

## 目标机器要求
- Windows 10/11 + 该机器 iGPU 的官方驱动（自带 vulkan-1.dll，无需装 Vulkan SDK）
- 32 GB 内存（iGPU DeviceLocal 堆 ~16 GiB）

## 硬性参数规则（踩过坑）
`-c`、`-b`、`-ub` 必须**相等**且取 **256 的整数倍**（fork 按 256 取整 n_ctx；不等就会
`n_ubatch != n_ctx` → 训练模式关闭 → 断言崩溃）。

## 方案 A：全参 f32 AdamW（16 GiB 机器的主菜）
显存账：weights 2.8 + grads 2.8 + AdamW m/v 5.6 + CE 栈 ~1.5 + 计算 ~2 = **~14.7 GiB**。
```
llama-finetune.exe -m qwen35-08b-f32.gguf -f toy_one.txt -c 512 -b 512 -ub 512 --epochs 4 --val-split 0 -lr 1e-5 -t 16 -ngl 99 -o ft_out.gguf
```
- 预期：4 个 epoch 的 train loss 单调下降；产出 ft_out.gguf（2.81 GiB）
- 若 OOM：先 `-c 256 -b 256 -ub 256`，再 `-opt sgd`（省 5.6 GiB 动量）

## 方案 B：LoRA（省 4× 内存，本机 780M 都能跑）
冻结基座，只训 rank-r 适配器（rank 8 → 6.3M 参数 / 25 MB；a~U(-1/√k,1/√k)、b=0 起点即基座）。
```
llama-finetune.exe -m qwen35-08b-f16.gguf -f toy_one.txt -c 256 -b 256 -ub 256 --epochs 4 --val-split 0 -lr 1e-4 -t 16 -ngl 99 --lora-r 8 -o lora_out.gguf
```
- 预期：loss 逐 epoch 下降（本机 780M 2026-11-18 旧构建实测 0.1678→0.1566→0.1473→0.1324，
  32 s/epoch；**2026-11-21 新默认栈 ~0.9 s/epoch**，md5 闸门 toy_one 5ep `3136a022…`）
- **lr 用 1e-4**；1e-3 会发散（实测 0.49→0.61→12.4），1e-5 太慢
- 产物是适配器 GGUF（25 MB），推理时 `--lora lora_out.gguf` 挂到同一个基座上
- `--lora-alpha` 默认 2r；`--lora-targets` 可限定层（`*` 连 lm_head 一起，248k 词表会多花 ~1 GiB）

## 方案 C：CPU 对照（同机跑，判断 iGPU 值不值）
```
llama-finetune.exe -m qwen35-08b-f32.gguf -f toy_one.txt -c 256 -b 256 -ub 256 --epochs 4 --val-split 0 -lr 1e-4 -t 16 -ngl 0 --lora-r 8 -o lora_cpu.gguf
```
本机（8845HS，780M）2026-11-18 旧口径：CPU LoRA 6-7 s/256token 曾比当时 780M 的 32 s 快。
**2026-11-21 已翻转**：优化后（async 提交 + f16 OUT_PROD + block4/K 展开 + SSM w pass +
128×128 大 K tile + 转置缓存）**780M Vulkan LoRA ~0.9 s/256token（282 tok/s），反超 CPU 5×+**。
本包的 llama-finetune.exe 是 11-19 版本；要用新栈请换 build-vk 最新构建（11-20 19:13 后）。
16 GB 机器上方案 A（全参 f32 AdamW，~14 GiB）仍是主菜——本机 7.93 GiB 堆放不下。

## 吞吐怎么算
epoch 行里的 `t=` 是整段数据的时间；tok/s = 256 ×（batch 数）/ 秒。把方案 A/B/C 的三个数记下来
就能回答"这台机器的 iGPU 值不值"。

## 若显存 OOM（failed to allocate / ErrorOutOfDeviceMemory）
1. `-c 256 -b 256 -ub 256`（logits/CE 栈减半）
2. `-opt sgd`（无动量，省 2×weights）
3. 方案 B 的 `--lora-r 4`、`--lora-targets ffn`（只训 FFN）

## 疑难
- 找不到 vulkan-1.dll：装 AMD/Intel 官方驱动，或装 Vulkan Runtime（vulkan.lunarg.com）
- `GGML_ASSERT(cgraph->n_nodes < cgraph->size)`：`-c/-b/-ub` 没按 256 整数倍对齐
- llama 库的 INFO 日志（"created a training LoRA adapter"）默认被示例的 WARN 级过滤，看不到是正常的
- loss 不降：LoRA 试 lr 1e-4；全参 AdamW 1e-5 起步，SGD 1e-4
