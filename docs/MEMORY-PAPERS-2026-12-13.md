# SFT 质量线：问题清单与对症论文（2026-12-13）

> 对象：`sess_51b9a5c7-df21-4dc9-9090-7864ad692bf2` 的 SFT 质量线。
> 事实来源：`docs/SFT-ROUND-RESULTS-2026-12-13.md`、`docs/TASK-LEDGER.md`、`HANDOFF-SFT-ROUND4-2026-12-12.md`。
> 为什么换文献：MATH-ROUTE-DEEPBAND 的透镜假设「可计算的势存在，只是被读出排序埋掉」。
> 本项目的硬任务是「题号 → 任意三位数」，**势不存在、无法压缩**，属于纯参数键值记忆。
> 因此对症文献是 2024–2026 的 LoRA 记忆容量 / grokking 一支，而不是 PDE / OT / 谱方法。

---

## 0. 一句话

**0.8B + rank-8 LoRA 的任意键值记忆容量被秩结构性卡死；可计算任务（arith 100/100、copy 98/100）走的是另一条低秩通路，不构成反例。**
这不是调参问题，文献给出可拟合的幂律容量定律和一个 `p>0.5` 的逐 token 相变阈值；本项目 §6.4 的 0.95 nats/位（p≈0.39）恰好落在阈值以下。

---

## 1. 问题清单（只列有读数支撑的）

| # | 问题 | 关键读数 | 出处 |
|---|---|---|---|
| P1 | **任意查表学不会** | digit16 题号→任意三位数 **1/100**（=常数基线）；同格式同长度的 arith16 **100/100**、copy100 **98/100** | 结果表 §2 结论1、§8 |
| P2 | **条数稳、身份不稳** | rank8 四种排布 6/6/6/5；n=20/30/40/50/100 → 6/6/4/9/1，**不随 n 增长**；四次 n=20 并集 11 条、四次都对仅 item 0 | §2 结论3、8；§5、§6.3 |
| P3 | **loss 与 exact 脱节 / argmax 不敢下注** | 训练 loss 1.863→最低 0.161→末 0.211，但 exact 停在 6/20；逐记录答案 CE 中位 **2.84 nats/3位≈0.95/位**，<2.0 仅 43/151；剂量实验 CE 跌破 ln10 后输出塌成单一序列 | §2 结论4；§6.4；结果表 dose20 行 |
| P4 | **秩不是杠杆** | 同 n=20 同配方 rank 8/16/32 → **6/2/7**，无单调趋势；训练确定性（`0x9E3779B9` xorshift + mt19937 5489），无抽样噪声可解释 | §2 结论7；§6.2 |
| P5 | **小 n 学成退化串** | n=5 exact 1/5=基线，另 4 条输出 `assistantuser\n题02` 类重复结构——学到的是「流的下一条记录」 | §2 结论9 |
| P6 | **上下文捷径** | n=2 干净开头第 3 位 1.33（错），位置 3–15 降到 0.035——学到「照抄/交替上一条」而非「看题号作答」；16-token 对齐后口径已修 | HANDOFF §2.4、§2.5 |
| P7 | **曝光不足混淆 n=100** | 干净开头曝光比 n20:n50:n100 ≈ 1:0.66:0.46，远缓于 exact 的 1:0.6:0.03 ⇒ 不能单独归因「100 不可学」 | §2 结论3 |
| P8 | **工具链未结案** | 新配方（对齐+长尾）从未在 CPU 重测；`grad_audit` 元素 599 dump g=2.12 vs FD 0.157 且随 δ 不稳；5 处补丁还原链断（备份可逐字节盖回） | §2 结论6；§3；§6.5 |
| P9 | **原始目标其实已交付** | 手写反向算子让训练跑上 780M iGPU，同二进制 arith16 100/100 | §4 |

### 已排除（不要重复走）

格式 / 答案长度 / 记录数 / 优化器 / 旧配方后端（P1 的结构对照已排除）；调度步长（Round 7 平台关闭）；答案掩码（有害）；大批量 c=256（带离部署条件）；提高 rank（P4）；softmax 温度（argmax 对温度不变）。

---

## 2. 问题 → 论文映射（先看这张表）

| 问题 | 最对症论文 | 该论文给出了什么 |
|---|---|---|
| P1、P3 | **Xu et al. 2026, Parametric Memory Law + MemFT**, arXiv:2605.30260 | 容量幂律 + `p>0.5` 逐 token 相变 + 阈值门控训练 |
| P1、P4 | **MoRA**, arXiv:2405.12130 | 格式学习低秩、键值记忆高秩的直接实验证据；同参数量方阵提有效秩 |
| P4 | **Biderman et al. 2024**, arXiv:2405.09673 | 全参 ΔW 有效秩比 LoRA 高 10–100 倍的谱证据 |
| P2、P8 | **Grokking Is Conditional and Fragile**, arXiv:2607.5104 | 单 seed 叙事不可信；数值环境翻转结论；任务分解把稀疏任务变密集可覆盖 |
| P2、P5 | **Back et al. 2026, Understanding LoRA as Knowledge Memory**, arXiv:2603.01097 | PhoneBook 容量饱和曲线、低秩效率峰、QA 格式 >> 原文 |
| P1 | **Statistical mechanics of episodic memory**, arXiv:2611.36995 | 无先验 LoRA 容量 α≈0.8，预训练放大 4–6 倍——解释为何基座先验决定能否绑定 |
| P4 | **How Much Can a LoRA Adapter Memorize?**, arXiv:2607.21351 | 2–3.4 bits/参数；MLP 层适配器 > attention 层；SFT 比 GRPO 多存约 3× |
| P3 | **Task-Aware Calibration**, arXiv:2605.10202 | 把三位答案视为「整数」潜在结构，先校准再 MBR 解码是贝叶斯最优 |
| P2 | **PI-LLM / proactive interference**, ICML 2025 / COLM 2026 | 同键重复绑定导致旧值干扰新值，错误率随干扰对数线性下降 |
| P7 | **Why Do You Grok?**, arXiv:2407.12332 | kernel→rich regime 相变需要「常数比例」数据覆盖，不是单调加样本 |

---

## 3. 逐篇精读（按值得读的优先级）

### 3.1 Parametric Memory Law + MemFT —— 最对症，建议先读

- **论文**：*How LoRA Remembers? A Parametric Memory Law for LLM Finetuning*，Ziwen Xu, Haiwen Hong, Linsong Yu 等（浙大 + 阿里），arXiv:2605.30260（2026-05-28）。代码：`github.com/zjunlp/ParametricMemoryLaw`
- **任务定义与项目几乎逐字相同**：`D={(qᵢ,aᵢ)}`，q 唯一，冻结基座只训 Δθ，要求逐字复现 aᵢ；**不能检索、不能靠上下文理解**。PhoneBook 基准 = 姓名→电话的短键值对。
- **容量定律**：`ΔL(r,ℓ) = C·r^α·ℓ^(−β) + b`，α=容量指数、β=长度惩罚指数；四种设置 R²>0.98。含义：小秩天花板**可预测**，不是玄学。
- **`p>0.5` 相变（最关键）**：greedy 解码下目标 token 概率过半是逐字回忆的充分条件，临界 loss `L_crit = −log0.5 = ln2 ≈ 0.693`。低于阈值即「无序相」——正确 token 不占优势，易被抢走；论文明确剔除 `L_final≤0.69` 的饱和样本拟合。
  - **对接本项目**：§6.4 的 0.95 nats/位 ⇒ p≈0.387 < 0.5，**正好在无序相**。这不是「差不多」，是差一个明确阈值。三位联合实测 6/20 高于 0.387³≈0.058，说明槽位条目三位同时过阈（非独立），与 P2 一致。
- **Loss-Accuracy Misalignment**：平均 CE 接近 0 而 token 准确率可接近 0；易 token 的高置信掩盖难 token 的灾难性错误；存在加秩也不改善的 **stubborn positions**，最早顽固位与首次解码失败位 Spearman ρ=0.908。这是 P3 与 P2「身份固定」的机制解释。
- **解法 MemFT**：把梯度预算集中到 sub-threshold token。
  - `MemFT-OT`：硬掩码 `w_t = 1[L_t > ln2]`，只训练未过相的 token。
  - `MemFT-SW`：从首次错误位起指数衰减 `φ_t = exp(−max(t−a_i,0)/τ)`，配 batch 间课程 `[0.2,0.4,0.6,0.8,1.0]`。
  - 效果：Llama3.1-8B 长文本 r=16 从 94.7%→**100%**；PhoneBook(Llama) r=64 从 59.3%→**100%**；Qwen3-8B 长文本 r=256 47.7%→100%（r=64 + MemFT-OT 即 91.1%）。
- **限定**：定律在 8B 级模型验证，描述「训练集精确记忆容量」，不代表泛化/推理；本项目 0.8B，指数 α、β 需自己拟合。

### 3.2 MoRA —— 解释「为什么 arith 会而 digit 不会」

- **论文**：*MoRA: High-Rank Updating for Parameter-Efficient Fine-Tuning*，Jiang et al. 2024，arXiv:2405.12130。
- **UUID 记忆探针**（10,000 组随机键值对，无语义、无先验、无法压缩，正是 digit16 的理想版）：
  - 全量微调 500 步 **100%**；LoRA r=8 **仅 10%**；LoRA r=256 **70.6%**；
  - MoRA r=256 **100%**（同参数量、方阵实现满秩更新）；MoRA r=8 15.7%。
- **对照说明任务决定秩约束是否可见**：MMLU 指令微调 LoRA r=8 **50.2** vs 全参 **50.6**（差 0.4）；GSM8K 上 LoRA/MoRA r=256 均 67.9（全参 66.6）；生物医学持续预训练 LoRA r=256 54.1 / MoRA 55.4 / 全参 56.4。
- **对接本项目**：arith16 100/100 与 copy100 98/100 是「格式/规则学习」=低秩任务；digit16 1/100 是「键值记忆」=高秩任务。P4「rank 8/16/32 → 6/2/7 无趋势」不反驳这点——8→32 仍全在低秩区，MoRA 的收益要到 r=256 量级才显现。
- **工程含义**：`rank` 不是速度旋钮，而是知识密集型任务的质量天花板旋钮。诊断方法：先跑一次全参微调，对 ΔW 做 SVD 看有效秩。

### 3.3 Grokking Is Conditional and Fragile —— 方法论警告 + 任务分解

- **论文**：arXiv:2607.5104，≈11,856 参数 Llama 式 transformer（Glimmer-1-Base）上的完全可枚举 grokking 研究。
- **与 P8 直接相关**：grokking 处于「数值刀锋」——CPU 线程数（纯改变浮点归约顺序）翻转 49/300 个 seed，CPU vs GPU 翻转 19/100，而聚合率无显著变化（McNemar p≥0.39）。
- **与 P4 直接相关**：多 seed 控制推翻了作者自己数据中的三个单 run 叙事（「硬任务墙」「线程数翻转 grokking」「GPU 抑制 grokking」）——全是 seed 混淆。**本项目训练完全确定性、只有单 seed，所以「6/2/7」和「身份随配方变」不能当误差棒，也不能当普适结论。**
- **与 P1 相关的解法**：任务分解不是让不可能的计算变可能，而是把「覆盖不足的稀疏任务」转成「密集可覆盖的子任务」；同数据预算下两专家 pipeline **10/10 grok**，单体 **0/10**，带相同分解监督的 scratchpad 单体也 **0/10**。这解释了为什么 arith（可分解）能学会而 digit（不可分解）不能。
- weight decay 呈倒 U：grok 率 20%→90%→0%。覆盖阈值跟踪输出基数而非组合结构。

### 3.4 Understanding LoRA as Knowledge Memory —— 容量墙与数据密度

- **论文**：arXiv:2603.01097（ICML 2026），openreview.net/pdf/706b5a40d9b34d5b3a091e0782dc4bc276363de4。
- PhoneBook + CounterFact：容量随 rank 单调增但**有饱和点**，低秩更早饱和；效率（每参数存储量）在 **r≈4/8 达峰后下降**，最高秩不是最高效的——与 P4 的观察方向一致。
- **数据格式**：QA > 摘要 > 改写 > 原文；r=8 时 PhoneBook QA **92%** vs 原文 **17%**；混合多种合成格式有互补增益。对接 P5/P6——当前 16-token 对话模板可能不是信息密度最高的写法。
- 多 LoRA 分区：oracle 路由下表现优异，现实受路由错误与合并干扰主导 ⇒ 直接对应 P2 的「槽位被谁占用」。

### 3.5 其余支撑文献

| 论文 | 关键数字 | 对本项目的作用 |
|---|---|---|
| *LoRA Learns Less and Forgets Less*，Biderman et al. 2024，arXiv:2405.09673 | 全参 ΔW 有效秩比 LoRA 高 10–100×；r=256 指令微调接近全参，但知识注入全秩都不如全参 | P4 的谱证据；区分「格式」与「知识」两种 regime |
| *Statistical mechanics of episodic memory in LLMs*，arXiv:2611.36995 | M/P≈200 时无先验 LoRA-only 容量 α≈0.8、效率约上界一半；预训练把容量放大 4–6× | P1：0.8B 基座的先验强度决定能否绑定任意键 |
| *How Much Can a LoRA Adapter Memorize?*，arXiv:2607.21351 | LoRA 2–3.4 bits/可训练参数（全参约 3.6）；**MLP 层适配器 > attention 层**；SFT 存的信息约 GRPO 的 3× | P4：适配器注入位置可能是未被测试的杠杆 |
| *Why Do You Grok?*，arXiv:2407.12332 | kernel→rich regime 相变；需看到常数比例数据才能泛化 | P7：单纯加 n 不解决覆盖问题 |
| *Task-Aware Calibration*，arXiv:2605.10202 | 潜在空间校准 + MBR 解码 = 贝叶斯最优；TCE 度量 | P3：三位答案可视为整数潜在变量，退出纯 argmax |
| *PI-LLM*（ICML 2025 / COLM 2026） | 同键重复绑定，错误率随干扰对数线性下降至 0；CoT 与提示工程无效 | P2：槽位被后续条目抢占的机制类比 |
| *How much do language models memorize?*，arXiv:2505.24832 | 3.6 bits/参数；容量填满触发 grokking | 背景理论，解释「记忆→泛化」切换 |
| Alex Wang, *You could have invented transformers from memory*（arXiv 2505.19488 相关） | 线性 store 容量≈d_k；whitened≈2d_k；squared-ReLU MLP≈2d_k²/3；softmax attention≈e^(2√d_k) | P2：理论上注意力容量极大，但 LoRA 限制的更新把有效容量压回低秩区 |

---

## 4. 建议的下一步（按代价排序）

### 零 GPU（先做诊断，不动现有适配器）
1. **按 MemFT 的 `L_crit=ln2` 重读现有 dump**：`night1210/item_ce.py` 已有逐记录三位 CE；统计每一位 p<0.5 的顽固位比例，检查是否「加秩不改善」（对照 P4 的 6/2/7）。若 n=20 的 0.95 nats/位确实多数 <0.5，则 P3 由「不敢下注」升级为「未过相」，结论要改。
2. **拟合本项目自己的参数记忆定律**：用现有 rank 8/16/32 与 n=20/30/40/50/100 的读数，拟合 `ΔL = C·r^α·ℓ^(−β)+b`。现有 8 个 run 已够三个点，但 rank 只有 8/16/32 且都在低秩区，α 可能不可辨——如实写「不可辨」而不要硬拟合。
3. **补 P8 两项**：CPU 上重跑一次对齐+长尾配方（把「后端未重测」结案）；按 §6.5 用备份盖回验证还原链。

### 低代价（单次训练，改目标不改架构）
4. **MemFT-OT 是最该试的一条**：在 `run_aligned.sh` 的答案 token 上加 `1[L_t>ln2]` 掩码，n=20 同配方对照。判据是逐位 p 是否越过 0.5，而不是平均 loss。这直接复用现有 token dump 通道。
5. **数据格式对照（§3.4）**：把 digit16 的 16-token 对话模板换成 QA 式高密度监督，同样 n=20/rank8。文献上报 92% vs 17% 的差距，即使量级不同也值得测。
6. **适配器注入位置（§3.5）**：当前 LoRA 目标模块若是默认配置，试一次只投 MLP 层。零架构改动。

### 需训练 / 需改架构（前面都无效再上）
7. **MoRA 方阵更新**或高秩 r=256：先对全参 ΔW 做 SVD 确认任务秩需求，再决定是否值得改 llama-adapter.cpp。
8. **多专家分区 + 路由**：对应 P2 槽位现象；但文献警告路由误差会吃掉收益，只在 oracle 条件下才好看。
9. **任务分解**：digit16 若无法分解，这条路不通；只对可分解的下游任务（规则/计算）使用。

### 不该再试
温度缩放、单纯加 n、单纯加 rank（8→32 区间）、答案掩码、c=256 大批量、换调度继续拉长尾（Round 7 已平台）。

---

## 5. 引用清单

1. Xu, Hong, Yu et al. *How LoRA Remembers? A Parametric Memory Law for LLM Finetuning*. arXiv:2605.30260. https://arxiv.org/abs/2605.30260
2. Jiang et al. *MoRA: High-Rank Updating for Parameter-Efficient Fine-Tuning*. arXiv:2405.12130.
3. Biderman et al. *LoRA Learns Less and Forgets Less*. TMLR 2024. arXiv:2405.09673.
4. *Grokking Is Conditional and Fragile: A Fully-Tractable, Multi-Seed Study at 12K Parameters*. arXiv:2607.5104. https://arxiv.org/html/2607.5104
5. Back et al. *Understanding LoRA as Knowledge Memory: An Empirical Analysis*. ICML 2026. arXiv:2603.01097. https://openreview.net/pdf/706b5a40d9b34d5b3a091e0782dc4bc276363de4.pdf
6. *Statistical mechanics of episodic memory in LLMs*. arXiv:2611.36995. https://arxiv.org/html/2611.36995
7. Tan, Du, Feng. *How Much Can a LoRA Adapter Memorize? Measuring Adapter Capacity in Bits*. arXiv:2607.21351.
8. *Why Do You Grok? A Theoretical Analysis of Grokking Modular Addition*. arXiv:2407.12332.
9. *Task-Aware Calibration: Provably Optimal Decoding in LLMs*. arXiv:2605.10202.
10. *Unable to Forget: Proactive Interference Reveals Working Memory Limits in LLMs Beyond Context Length*. ICML 2025 / COLM 2026.
11. Morris et al. *How much do language models memorize?* arXiv:2505.24832.
12. *Born a Transformer – Always a Transformer? On the Effect of Pretraining on Architectural Abilities*. NeurIPS 2025.
13. Power, Burda, Edwards et al. *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*. arXiv:2201.02177.

> 注：arXiv 编号中 26xx 为 2026 年投稿；引用前请在 arXiv 核对最终版本与作者列表。部分中文二手解读（alphaxiv、机器之心等）仅作导读，数字以原文为准。

---

## 6. 复核注记（12-13，主 Agent）

- **0.95 nats/位 是"训练全程平均"，不是收敛态**。同一份 dump 重算：全部 160 个 dump 的每记录三位 CE 之和中位 2.829（÷3≈0.94，即文中数字）；但**最后 20 个 dump** 的每 token 中位 **0.071**、仅 **17%** 仍 > ln2（干净开头）。n=100 收敛态中位 **1.97**、**67%** > ln2；arith 为 0.000。
  ⇒ 对 n=20，"p<0.5 的无序相"只覆盖少数顽固位，不是整体；exact=6/20 的解释是"每条要求三位全过阈，约 17–27% 的位不过"。MemFT-OT 的适用性仍在（它正是打这批位），但收益上限是"修好少数位"，不是"跨全局相变"。
- **"6/20"有种子散布**：新增 `LLAMA_TRAIN_LORA_SEED` 后，同配方四个初始化给出 6 / 7 / 9 / 3 条（均值 6.3）。所以文中"三个单 run 叙事不可信"的警告同样适用于本项目此前所有单次数字；rank 8/16/32 的 6/2/7 全部落在散布内，8–32 区间无可见秩效应。
- **§4 建议的顺序据此调整**：r≈256 / MoRA 方阵（文中第 7 条）应排在 MemFT-OT 之前——因为 8–32 之外的秩区间从未测过，而 MoRA 的 UUID 数字（r=8 10% / r=256 70.6% / 全参 100%）与本项目 n=20 的 30%（r=8）量级一致。

