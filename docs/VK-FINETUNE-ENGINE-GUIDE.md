# Local Vulkan LoRA Fine-Tuning Engine Guide (AMD 780M / GDN + Transformer)

本指南总结本机 AMD Radeon 780M (Vulkan) 上 `llama-finetune` LoRA 微调引擎的稳定版本、样本边界模式、生产开关、一键启动脚本与自动化回归测试。

## 1. 引擎现状与核心修复

源码仓库：`C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp`

- **当前生产分支与版本**：`vk-finetune-v2.0-b13559`（tag `vk-finetune-v2.0.2-b13559` @ `61e36699`，基于上游 `b13559` / `6a72ead8`，保留旧版 tag `vk-finetune-v1.0-samples`、`vk-finetune-v2.0-b13559`、`vk-finetune-v2.0.1-b13559` 不动）。
  - `3d75e902`：移植全部 Vulkan 训练优化与独立样本边界模式至 `b13559`，并将连续 BF16 反向路径路由至 `MUL_MAT`。
  - `bd7359c8`：修复 `GGML_VK_SERIALIZE_SUBMISSIONS=0` 在上游语义下被误判为 `true` 导致的强制串行提交与 `#34011` graph replay 被静默禁用的问题。
  - `03bba641`：将 `GGML_OP_COUNT_EQUAL` 的清零由 `ggml_vk_buffer_memset_async`（在 AMD 780M UMA 下走 host 侧 `deferred_memset`，抢跑在途 GPU submit 且阻塞 `#34011` graph replay）改为受 `ggml_vk_sync_buffers` 保护的 GPU `fillBuffer`，彻底消除 `acc` 脏值/`nan%` 与 BF16 Ep1 轨迹漂移。
  - `1ccd327d`：在 `tests/test-backend-ops` 中注册 `SSM_CONV_BACK`、`GATED_DELTA_NET_BACK_STATES`、`GATED_DELTA_NET_BACK`（`GGML_OP_COUNT == 104`）。
  - `5ebe1fa7`（`v2.0.1-b13559`）：在 `src/models/delta-net-base.cpp` 中恢复训练期 chunked GDN（消除 `GATED_DELTA_NET_BACK` 落回 CPU 造成的 4.3× 退化），并在 `ggml_cpy(new_state, ssm_states_all)` 前显式 `ggml_build_forward_expand(gf, output)`，根治 chunked 模式下初始 state 被提前原地覆写的竞态。
  - `8afc3549` / `031427e9` / `61e36699`（`v2.0.2-b13559`）：合入上游 `a2f6dc2c`（异步 copy 补齐 `ggml_vk_sync_buffers`）、`d6b5810c`（非 `coopmat2` 设备 BF16/F16/F32 matmul `stride_batch` 对齐检查）、以及 `cbe12fce` 的非 block4 F32 `OUT_PROD` codegen epilogue 融合（保留本地 4× 展开、`out_prod_f16` 与 `out_prod_block4_f32`；6/6 自动化回归全过，总耗时 `83.0s`）。
- **反向算子与数值基础（v1.0 继承）**
  - `RMS_NORM_BACK` Vulkan shader 修复、`REPEAT_BACK` 实现与验证、`ggml/src/ggml.c` 反向梯度缩放默认 `1.0f`（全 24 层 F16 CPU vs Vulkan 梯度余弦 `>= 0.999985`；BF16 Gate 2 全 204 个 `lora_b` 张量 `TOTAL cos=0.999946`，最差 `0.999624`）。
- **优化器与稳定性能力**
  - 图内全局 L2 梯度范数裁剪（`GGML_OPT_GRAD_CLIP_NORM`）、可配置 AdamW `beta2`（`GGML_OPT_ADAMW_BETA2`）、`--lora-targets` 子串靶点过滤、梯度清洗与硬限幅、可选 B/A/DW 封顶与回滚守卫。
- **独立样本边界模式**（`GGML_FT_SAMPLE_MODE`）
  - 每条训练样本独立 tokenize、独立右填充（padding 位置 `labels = -1`，不计入 loss 和梯度），且 `llama_context::opt_epoch_iter` 在每个样本开始前调用 `memory->clear(true)`，彻底消除跨样本 GDN 状态串扰。

### Stage 4 端到端三方对比与精度选型（`prog1000_sl_al.txt`，`r38` 预设，10 epochs，AMD 780M）

统一配置：`--preset r38 --mode stream --ctx 192 --ctx-pad 64 --epochs 10 --lr 2e-5 --lr-min 2e-6 --decay-epochs 2`（全量 1000 条样本，严格单卡串行）：

| 指标 | `v1.0 F16` (Round 38 基线) | `v2.0.1-b13559 F16` | `v2.0.1-b13559 BF16` |
|---|---|---|---|
| **训练总耗时 (10 ep)** | `2h 37m 42s` (`9,462 s`) | **`2h 20m 35s`** (`8,435 s`) | `3h 27m 05s` (`12,425 s`) |
| **单 Epoch 均耗时 / 速度** | `15.8 min` (`1.00×`) | **`14.1 min` (`1.12×`)** | `20.7 min` (`0.76×`) |
| **终点 Loss (ep9) / NaN** | `0.00328` / `0` | `0.00476` / `0` | **`0.00248`** / `0` |
| **`unseen_sl` 全量 Exact** | `81 / 100` (`81.0%`) | `78 / 100` (`78.0%`) | **`85 / 100` (`85.0%`)** |
| **`unseen_sl` 真计算 (54 题)** | `36 / 54` (`66.7%`) | `34 / 54` (`63.0%`) | **`39 / 54` (`72.2%`)** |
| **`unseen_sl` Answer NLL** | `1.473` (真算 `2.483`) | `1.396` (真算 `2.466`) | **`0.917`** (真算 **`1.679`**) |
| **`train100` 全量 Exact** | **`95 / 100`** (`95.0%`) | `93 / 100` (`93.0%`) | `94 / 100` (`94.0%`) |
| **`train100` Answer NLL** | `0.459` (真算 `0.569`) | `0.439` (真算 `0.887`) | **`0.173`** (真算 **`0.362`**) |

> 选型策略：
> - **日常快速迭代**：默认使用 **F16 (`qwen35-08b-f16.gguf` + `GGML_VK_FORCE_F32_ACC=1`)**，较 `v1.0` 提速 **1.12×**（省 17 分钟），Answer NLL 略优于 `v1.0`。
> - **正式冲分 / 数值敏感任务**：传入 `--dtype bf16` 切换原生 **BF16 (`qwen35-08b-bf16.gguf`)**，耗时增加 `1.31×`（vs `v1.0`）换取 **`unseen_sl` +4 题（`85/100`，真计算 `72.2%`）** 与 **NLL 下降 37.7%**。

## 2. 两条推荐配方

在 Qwen3.5-0.8B-F16（132 靶点，`attn_qkv,attn_gate,attn_q,attn_k,attn_v,attn_output,ffn_`，排除 36 个门控投影）上：

| 配方 | `--preset` | 核心配置 | Round 35a/38 实测（未见 100 题） | 适用场景 |
|---|---|---|---|---|
| **无守卫 + 全局裁剪** | `r38`（默认） | `GGML_OPT_GRAD_CLIP_NORM=1.0`, `beta2=0.95`, 无 B/A/DW 守卫 | 81/100（训练 95/100，单调收敛） | 通用新任务首跑、与 PyTorch 配方对齐 |
| **守卫版** | `r35a` | `B_MAX=0.014`, `A_MAX=0.05`, `DW_MAX=1.6`, `RTOL=0.10`, `beta2=0.95` | 87/100（真算 41/54） | 追求本地极限精度或大 LR / 长程稳定性 |

## 3. 样本边界模式（`GGML_FT_SAMPLE_MODE`）

未设置 `GGML_FT_SAMPLE_MODE`（且未设置 `GGML_FT_SAMPLE_DELIM`）时，保持原有连续 token 流滑窗行为（100% 向后兼容）。

| 模式 | 环境变量 | 切分规则 | Prompt Mask 规则 |
|---|---|---|---|
| **ChatML 独立样本** | `GGML_FT_SAMPLE_MODE=chat` | 按 `<\|im_start\|>user\n` 切分（保留前缀） | 配合 `GGML_OPT_MASK_PROMPT=1` 自动屏蔽非 assistant 段 |
| **JSONL 独立样本** | `GGML_FT_SAMPLE_MODE=jsonl` | 每行一条 JSON：`{"prompt":"...","completion":"..."}` 或 `{"text":"..."}` | `prompt`/`completion` 格式自动屏蔽 `prompt` 段，仅监督 `completion` |
| **按行独立样本** | `GGML_FT_SAMPLE_MODE=line` | 每个非空行作为一条样本 | 全序列监督（除非设置 `GGML_OPT_MASK_PROMPT=1`） |
| **自定义分隔符** | `GGML_FT_SAMPLE_MODE=delim` + `GGML_FT_SAMPLE_DELIM=...` | 按自定义分隔符切分（保留分隔符前缀） | 可选 `GGML_OPT_MASK_PROMPT=1` |

> 注意：`ctx`（`-c` / `-b` / `-ub`）应略大于单条样本的最大 token 长度；超出 `ctx` 的样本会被截断并在启动日志 `[common_opt_dataset_init_samples]` 中汇报 `truncated` 计数。

## 4. 一键启动与自动化回归

### 一键启动（PowerShell / CMD / Git Bash 通用）

```powershell
# 预览实际命令与环境变量（不执行，默认 F16 底座 + FORCE_F32_ACC=1）
python tools\vk_finetune.py -f night1210\prog1000_sl_al.txt -o out_demo.gguf --mode chat --preset r38 --dry-run

# 使用独立样本模式跑 ChatML 语料（默认 F16 + r38 配方）
python tools\vk_finetune.py -f my_chat.txt -o out_chat.gguf --mode chat --ctx 96 --epochs 10 --lr 2e-5

# 切换原生 BF16 底座（自动指向 qwen35-08b-bf16.gguf，FORCE_F32_ACC=0）
python tools\vk_finetune.py -f my_chat.txt -o out_bf16.gguf --dtype bf16 --mode chat --ctx 96 --epochs 10 --lr 2e-5

# 使用 JSONL (prompt/completion) 语料 + 守卫配方 r35a
python tools\vk_finetune.py -f my_data.jsonl -o out_jsonl.gguf --mode jsonl --preset r35a --ctx 128 --epochs 8
```

### 自动化回归测试（改引擎后必跑，约 4 分钟）

```powershell
python -u tools\regression_vk_engine.py
```

回归套件自动检查 6 项：
1. `test-backend-ops -b Vulkan0`：`RMS_NORM_BACK` 与 `REPEAT_BACK` 全通过；
2. 传统连续流模式向后兼容；
3. `GGML_FT_SAMPLE_MODE=chat` 样本数精确匹配、prompt/padding mask 生效、loss 下降；
4. `build-cpu` vs `build-vk` 确定性 1-epoch loss 对账（`diff < 1e-3`）；
5. `GGML_FT_SAMPLE_MODE=jsonl`（`prompt`/`completion`）自动 mask 与 loss 下降；
6. 原生 BF16 LoRA 冒烟测试（`qwen35-08b-bf16.gguf`，3 步训练零 NaN + 保存 LoRA 回载验证）。

## 5. 常用生产环境变量速查

- `GGML_VK_FORCE_F32_ACC=1`、`GGML_VK_OUT_PROD_F16=0`：Vulkan F32 累加保护（必须开启）。
- `LLAMA_CTX_PAD=32`（或 `64`）：控制 ctx 对齐粒度，避免默认 256 对齐放大显存与计算。
- `GGML_OPT_GRAD_CLIP_NORM=1.0`：图内全局 L2 梯度范数裁剪阈值（默认关闭）。
- `GGML_OPT_ADAMW_BETA2=0.95`：AdamW 二阶矩衰减率（默认 0.999）。
- `GGML_OPT_SANITIZE_GRAD=1`、`GGML_OPT_GRAD_ABS_LIMIT=100`：NaN/Inf 清洗与单元素限幅。
- `GGML_OPT_SHUFFLE=1`：每个 epoch 打乱样本顺序。
- `GGML_BWD_GRAD_SCALE=1.0`：反向梯度缩放（引擎默认已为 `1.0`）。

## 6. 重编译与运行注意事项

- **严禁双进程并发占用 780M iGPU**：`vk_finetune.py` 与 `regression_vk_engine.py` 均内置 `llama-*` 进程检查。
- 重编译命令（在 `llama.cpp` 根目录，`vk-finetune-v2.0-b13559` 分支，需 WinLibs GCC 16.2 + Vulkan SDK 在 `PATH` 中）：
  ```powershell
  cmake --build build-vk --target llama-finetune test-backend-ops -j 8
  ```
- `llama.cpp` 仓库的 `origin` 指向官方上游 `ggml-org/llama.cpp`，**切勿直接 `git push origin`**；如需备份到个人 GitHub，请先新建 fork 后添加单独 remote 推送。
