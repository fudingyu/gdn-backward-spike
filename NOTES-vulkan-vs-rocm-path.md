# 路径澄清：HF-on-ROCm vs llama.cpp-on-Vulkan（2026-11-21）

## 两条路径

| | A：HF transformers + ROCm torch | B：llama.cpp fork + ggml Vulkan |
|---|---|---|
| 依赖 | TheRock torch 2.9.1+rocm wheel（640MB，v4 时期装过，venv 已删） | vulkan-1.dll（系统自带）+ build-vk 二进制（已在） |
| 训练 HARP | o1_cot HF 栈（科学配方本尊） | llama-finetune 纯文本流（配方不等价，仅验证用） |
| 本机状态 | v4 时训练 bs8 OOM(248k logits 3.4GB)+长程 120 步崩溃 → 封存 | 282 tok/s，md5 闸门过，HARP 32 行冒烟过；**1748 行×2ep 正在跑（另一进程）** |
| 推理/隐状态 | t1_value/gen_eval 直接用（CPU 已验证跑通） | llama-embedding.exe 可出隐状态，但与 HF last_hidden_state 的数值空间需对拍 |

## "HF OOM" 的准确含义（纠偏）

OOM 出处 = v4 ROCm **训练** bs8（全位 logits 3.4GB + grads/optimizer）。
**推理**（no_grad，权重 1.6GiB + 瞬时激活 ~1GiB ≈ 2.5-3GiB）从未在 780M 上实测，
理论上装得下。所以：
- "本机 780M 跑不了 HF" 仅对**训练**成立（且是 ROCm 路径的经验，Vulkan 路径无此问题）；
- HF **推理/评测**在本机是"未验证但大概率可行"（需重装 ROCm wheel）；
- 本机 CPU 推理是"已验证可行但慢"（今天冒烟通过）。

## 任务①（ranker 特征提取）的路线排序

1. **VPS 4090**（HF 栈，~30-60min）——首选，ckpt 也在那边备份里；
2. **本机 CPU 挂机**（6-18h，过夜）——确定可行；
3. **本机 Vulkan + llama-embedding**——潜在快路，但需先做 HF↔llama.cpp 隐状态对拍
   （池化/层选择/数值空间），且有前置：等当前 1748 行训练 job 释放 GPU 堆。
   （刚才探针 OOM 是因为堆被该 job 占用，不是栈问题。）
