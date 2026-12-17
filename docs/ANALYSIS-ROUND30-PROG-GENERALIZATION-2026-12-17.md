# 分析报告：Round 21–29 根因重构、文献对照与 Round 30 改进路线（2026-12-17）

> 面向：`gdn-backward-spike`（Qwen3.5-0.8B 混合 GDN + LoRA，780M iGPU Vulkan 训练栈）。
> 数据基线：Round 28（`prog100` 98/100 训练 vs 23/100 未见）、Round 29（`grid100` 2/100，新版 token-level `eval_sng`）、`harp-llm` 跨项目对照（EXP7 / E18 / E19 / E21）。

---

## 1. 核心诊断：两堵不同的墙 + 一个刚发现的测试集错位

### 1.1 重大发现：`prog100_unseen.txt` 存在分布错位
核对 `night1210/prog100_al.txt` 与 `night1210/prog100_unseen.txt` 的语句分布：

| 语句类型 | `prog100_al.txt`（训练集，100 题） | `prog100_unseen.txt`（原未见集，100 题） |
|---|---:|---:|
| `重复k次(...)` 循环 | **0 条** | **48 条** |
| `若x...则(...)否则(...)` 分支 | **0 条** | **26 条** |

`make_prog_unseen.py` 复用 `gen_ood.py` 的 `gen_prog(rng, ood=False)`，引入了训练集从未出现过的循环和条件分支。因此 Round 28 在 `prog100_unseen.txt` 上的 `23/100` 混入了过半控制流 OOD，**不是纯净的同分布未见泛化基线**。
⇒ **第一步必须先用纯直线同分布测试集 `prog100_unseen_sl.txt` 重评 Round 28 已有适配器（~3 分钟，零训练）。**

### 1.2 墙 A（`prog`）：Qwen3.5 GDN 的静默状态追踪上限
- **文献依据**：
  - *Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues*（Grazzi, Siems et al., ICLR 2025, arXiv:2411.12537）：线性 RNN（含 DeltaNet / Gated DeltaNet）的状态转移矩阵特征值限制在 $[0, 1]$（即写入门 $\beta \in (0, 1)$）时，单次前向无法泛化完成奇偶校验、置换与模计数等状态追踪。
  - 2026-10 针对 Qwen3.5 的直接实测（`hidden-reasoning` / `beta-gate-qwen35`）：Qwen3.5 将 GDN 写入门 $\beta = \sigma(b)$ 封顶在 1；在 **answer-only 微调**下，Qwen3.5 只拟合训练分布内的样本/长度、无法静默泛化，而**开启显式 CoT/trace 后即可解出**。
- **对应本项目**：`prog` 本质是多变量寄存器置换 + 局部加减。在 100 题 + answer-only 下，模型优先背题面指纹（98/100）；而此前 Round 5/14 已证明单步算术（`arith16` 100/100）和复制（`copy100` 98/100）对 rank-8 LoRA 近乎免费。因此把 2–4 步状态外化成紧凑快照，可直接绕开 GDN 静默状态追踪墙。

### 1.3 墙 B（`grid100`）：Next-Token Prediction 的 Clever Hans 陷阱
- **Round 29 读数定位**：`MASK=1` 让 `grid100` 从 Round 28 的 0/100 单句塌缩变成 60 种合法格式输出（2/100 exact），但 loss 在 ep10 即锁死在 `0.0595–0.0621`（折算监督占比 27.0% 为 `~0.23 nats/监督 token`，远未达到 `prog100` 98/100 时的 `0.021 nats/监督 token`）。
- **逐位 NLL 暴露因果倒置**：新版 `eval_sng` 显示前 5–6 个路径方向 token 的 NLL 为 **`1.00 / 1.27 / 1.87 / 1.62`**（处于无序相 $> \ln 2$），而后面 40+ 个坐标展开 token 只有 `0.02–0.5`。
- **文献依据**：*The Pitfalls of Next-Token Prediction*（Bachmann & Nagarajan, ICML 2024, arXiv:2403.06963）指出，在最短路任务上用 teacher forcing 训练 NTP 会陷入 Clever Hans 捷径（后缀易猜、前缀全局规划位无前瞻监督）；*Searchformer*（Lehnert et al., ICML 2024）表明需显式搜索轨迹才能学出可泛化规划。

---

## 2. 跨项目对照（`harp-llm` 教训，直接避坑）

核查 `C:\MyData\Development\ZCode\harp-llm\docs\` 后，四条候选路线的裁决如下：

| 候选路线 | `harp-llm` 已有证据 | 本项目裁决 |
|---|---|---|
| **A. 数据扩容 + 短 Trace 监督** | 数据扩容有效（v5 463→2502 OOD 12.5%→47.2%）；但 **grid 40+ 步自回归距离锚点（E21）崩塌**（带内 34→3，暴露偏差致自由运行 exact 暴跌 11×）。**`prog` 2–4 步短 trace 未试过** | **最高优先在 `prog` 上执行（Round 30a/30b）**；`grid` 慎做长程步进 trace |
| **B. 决策位高倍 Token 加权（`wt_flat=4~8`）** | **EXP7-WDET（`w=5`）直接判负且全面退化**：中带 0.44→0.10、深带 0.08→0.00、脱轨提前 13 步。真正有正信号的是 **E18-ce-margin（CE + 成对 margin）** | **直接砍掉高倍加权方案**；若后续改损失函数，借鉴 CE+margin 而非拉高权重 |
| **C. LoRA+ 非对称学习率（$\eta_B \gg \eta_A$）** | 未试过（Hayou et al., ICML 2024） | **保留为低成本备选**（本仓库已有 B-lr 基础设施），用于后续打破平台 |
| **D. GDN $\beta \in (0,2)$ / 架构改造** | **E19 对照**：纯全注意力 Qwen3-0.6B（23/21/14）与混合 GDN Qwen3.5-0.8B（28/22/14）在 grid 上持平 ⇒ **grid 瓶颈不在 GDN 架构** | **不为 `grid` 改架构**；仅在未来专门攻 `prog` answer-only 静默状态追踪时再评估 |

---

## 3. 已排除/暂缓项（本轮不动）

- **单跑 `prog100` 验 `GGML_OPT_REVERT_ABS_TOL`**：`prog100` 已 98/100，单独花 2.5h 信息增益低；直接把 `ABS_TOL` 带入 Round 30a（`0.002`）与 Round 30b（`0.005`）同步观测即可。
- **`sample-aligned mini-batch` 重结构改造**：等 Round 30 确认泛化信号后再决定是否投入。
- **`ssm_conv1d` 死 LoRA 清理**：去掉 36 个死张量会改变 LoRA 初始化 RNG 序列，破坏逐位可比性，后续加开关处理，不在 Round 30 中混入。
