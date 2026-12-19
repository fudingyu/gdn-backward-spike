# 归因收口：本地 780M Vulkan 训不动 prog1000 的完整链条（2026-12-19）

> 数据：同一批 `prog1000_sl`（1000 道纯直线程序题）× 10 ep，未见集 `prog100_unseen_sl`（100 道同分布、互斥）。
> 4090D 对照 = PyTorch + Qwen3.5-0.8B（`night1210/pfft/out/`），1660 Ti 小模型 = `out1660/`。

## 1. 归因链（未见题 exact，真算题=54 道必须真算的题）

| 轮 | 改动 | 未见 | 真算 | 判定 |
|---|---|---:|---:|---|
| 30a | 原始（204 靶点 + 守卫） | 29 | 6 | 基线 |
| 31a | 仅 RTOL 0.5 | 21 | 2 | 回滚排除 |
| 31b | + A/DW 封顶×4 | 17 | 4 | A/DW 排除 |
| 33a | 仅 decay-epochs 2→10 | 29 | 3 | lr 调度排除 |
| 34a | 仅 132 靶点（去 36 门控） | 36 | 9 | 门控拖累（小头） |
| 34b | 34a+GUARDS=0 | 0 | 0 | 旧引擎无守卫必炸 |
| **35a** | **RMS_NORM_BACK 修复 + beta2 0.95** | **87** | **41** | **根因修复见效** |
| 35b | +wd 0.01 | 21 | 3 | wd 有害（负） |
| 36 | 35a+GUARDS=0 | 6 | 2 | 修复后无守卫仍漂 |
| 37 | 36+图内 clip 1.0 | 0 | 0 | 裁剪不能替代守卫 |

4090D：P-LORA-ans 97（真算 51）、P-FFT-ans 97（51）、P-FFT-trace 99（54/54，full_trace 99）、A2（本地 30a 孪生）93（47）。

## 2. 根因

**Vulkan `RMS_NORM_BACK` 忽略 `src[1]` 的非连续步长与偏移**：18 层 GDN 的 q_conv/k_conv 是非连续 view，
反向读坏 x → `inversesqrt` 异常放大（单节点 17,356×）沿 18 层指数累积（修复前总梯度 629.7×、cos 0.0056；
修复后 1.084×、cos 0.4213）。6 层 Attention 的 `Qcur_full` 交错视图同病。修复 = shader 按 nb 步长+offset 读写
（`rms_norm_back.comp`），`supports_op` 加行连续校验（`ggml-vulkan.cpp:16664-16671`）。

## 3. 本地最优配方（已定案）

`132 靶点（attn_qkv,attn_gate,attn_q/k/v/output,ffn_）+ GGML_OPT_ADAMW_BETA2=0.95 + 无 wd + 守卫开（GUARDS=1）`
⇒ 未见 87/100、真算 41/54、NLL 0.609。守卫（B/A/DW 封顶 + REVERT）是本地引擎的必要稳定器，不可退役：
36（无守卫）6/100、37（图内 clip 1.0）0/100——深层 GDN 跨 18 层累积的精度漂移（对账残留 blk.0 cos 0.548）
在 1 万步下拖偏训练，clip 只限步长不修方向。87 vs 93 的残余差距主嫌疑 = 该漂移（Vulkan 特有，CPU 对账同现但 CPU 未跑全量）。

## 4. 跨机器结论

- **泛化墙不是 0.8B 特有**：1660 Ti 11M 从零训 GDN 训练 100/100、未见 14-15/100；trace（中间状态）不救泛化（未见 final 全 ~20）。
- **冻结基座不是瓶颈**：0.8B 全参 = LoRA（97 vs 97）。
- **GDN 比纯注意力易学**（训练 100 vs 26）但泛化一样差；beta∈(0,2) 不变泛化、只提升 trace 拟合（76/87 vs 43/63）。

## 5. 引擎改动清单（保留）

`rms_norm_back.comp`（步长修复）、`ggml-vulkan.cpp` supports_op 校验、`repeat_back.comp` offset 补漏、
`ggml-opt.cpp` `GGML_OPT_GRAD_CLIP_NORM`（默认 0）。1-ep 回归新锚点 = **1.42034**（重跑逐位一致；
旧 1.86282 因 RMS_NORM_BACK 修复改变 GDN 反向而预期内变化）。negative: wd=0.01 在本地 bs1 无全局裁剪下有害。

## 6. 未竟项

- 87 vs 93 残差（真算 41/54 vs 47/54）：主嫌疑深层漂移，未消除。可选项：CPU 全量对照（判定漂移是否 Vulkan 特有，慢）。
- `ggml-opt.cpp` 仍有 `GRAD_RAW`/`GRAD_ELEMS`/probe 等诊断补丁；实验结束后按 `recover/` 原计划还原（保留本清单所列 4 项）。
- 历史结论（prog100 96ep 98/100 等）未用新引擎重测；除非进论文否则不做。
