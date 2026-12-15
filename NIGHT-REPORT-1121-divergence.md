# 夜间测试报告：LoRA 训练发散的特性刻画（2026-11-21 凌晨）

> 背景：真实 SFT 语料训练在若干步后 loss 跳到 **12.42247 = ln(248320)**（logits 全等 = softmax 均匀）
> 并永久卡死。本报告用一整夜的对照实验把它逼到"只剩两个可能"。
>
> 环境：build-vk 当前默认栈（async + l-tile + 缓存 + SSM 新核），GPU 空闲时逐项运行，
> 每项之间用 `tools/gpu_stat.sh` 确认无其它进程。所有用例都记了日志（`run_q_*.log` / `run_*.log`）。

---

## 1. 一张表看完所有结论

| # | 变量 | 设置 | 结果 |
|---|---|---|---|
| 1 | **学习率** | Qwen, adamw, lr=1e-4 | 发散（~100 步，epoch0 内到 6.44）|
| 2 | | lr=1e-5 | 发散（~250 步）|
| 3 | | lr=1e-6 | 发散（~1200 步）|
| 4 | | lr=1e-7 | 435 步稳定（但几乎不学：1.590→1.567）|
| 5 | **权重衰减** | lr=1e-5, wd=0.1 | 仍发散（稍晚一点，epoch1 到 4.25）|
| 6 | **LR 衰减** | lr=1e-5 → 1e-7 over 3 ep | **仍发散**（epoch5 已 12.42）|
| 7 | **优化器** | SGD lr=1e-3 | 发散（epoch0 内 1.590→12.420）|
| 8 | | SGD lr=1e-2 | 发散（epoch0 内 12.366）|
| 9 | **模型族** | LFM2-230M（无 GDN）, adamw lr=1e-4 | **也发散**（先到 loss 0.005，epoch3 起爆到 1.6-6.7 震荡）|
| 10 | | LFM2-230M, lr=1e-5 | **稳定 10 epoch，收敛到 0.018** |
| 11 | **本轮 4 项优化 + OUT_PROD f16** | 全部关掉 | loss 轨迹**逐点相同**（1.590→1.328 / 0.765→6.096 / 12.422）|
| 12 | **CPU 后端** | `-ngl 0` | **段错误（rc=139）**，在 epoch 0 第一项就崩 |

## 2. 结论

### 2.1 已排除的

- **不是我们今天的性能优化**（#11）：全关后轨迹逐点一致。这同时把"逐位等价"的证据从 toy 的 20 步
  扩到真实数据的 435 步。
- **不是 GDN/混合架构特有**（#9）：LFM2-230M（8 shortconv + 6 attention）同样会崩。
- **不是 AdamW 特有**（#7/#8）：SGD 也崩。
- **不是学习率"设大了"这么简单**（#1-4）：lr 降到 1e-7 只是把发散推后；发散步数 × lr ≈ 1e-3
  近似恒定 → **参数走出近似固定的距离后必崩**。
- **不是正则化不足**（#5/#6）：weight decay 与 LR 衰减都不能阻止。
- **不是跨 batch 的循环状态累积**：用 lr=1e-9（等效冻结）跑 4 个 epoch，**同一 item 的 loss
  跨 epoch 几乎完全一致**（max 差 0.00227，均值 0.00052）→ 前向不依赖上一 batch 的残留状态，
  HANDOFF 里 P6.4 的 state-cache 嫌疑基本排除。
- **不是 f16 溢出**：LoRA a/b 是 F32（`llama-adapter.cpp:675-676`）；AdamW 的 m/v 也是 F32，
  且 Vulkan shader 公式与 CPU 参考逐项一致、未被本地修改。

### 2.2 关键线索：loss 恰好 = ln(V)

发散后的 loss 是 **12.42247 / 12.4225**，与 ln(248320)=12.42247 六位小数吻合，且 `acc=nan`。
这不是"数值爆炸"的典型形态（爆到 NaN 时 CE 应打印 nan，而不是一个精确常数）。它更像：

- **logits 全为同一个有限值**（全等 → softmax 均匀 → loss 恰为 ln V）；或
- **logits 缓冲区被清零**（`ggml_set_zero(labels)` 每步都会写 242 MB，若与 outputs 缓冲区
  发生别名/复用，就会读到全零）。

两者都指向 **缓冲区生命周期/别名**，而不是算术溢出。

### 2.3 剩余两个候选

1. **前向图的输出被清零或从未写入**（缓冲区别名/复用，最可能是 labels 与 logits 共用拍子，
   或 gallocr 在某次重分配后把 logits 的拍子复用掉）。
2. **模型权重被优化器写坏**（LoRA 张量本身 or 某个被误标为 param 的基座张量）。

## 3. 下一步（按能区分上面两个候选的顺序）

1. **重载已发散适配器**（几秒）：把 `out_q_sgd3.gguf` / `out_q_lfm4.gguf` 用 `--lora` 加载后
   以 lr=1e-9 跑 1 个 epoch。
   - 初始 loss 正常（~1.2-1.5）→ **权重是好的，问题在进程内的图/缓冲区**（候选 1）；
   - 初始 loss 就是 12.42 → 权重被写坏（候选 2）。
2. 若指向候选 1：在发散发生时打印 `opt_ctx->outputs`（logits）与 `labels` 的 device 指针 + 前 16 个
   数值，确认是否别名/全零。这一步需要一次 env 门控的临时探针（加法式，默认关闭）。
3. 若指向候选 2：检查 `GGML_TENSOR_FLAG_PARAM` 的集合在 LoRA 模式下的实际内容，以及
   `ggml_opt` 的 `grad_m/grad_v` 与 param 张量是否共用拍子。

## 4. 对"真实训练要多久"的影响

- 吞吐侧已确定：**0.9-1.2 s/步**，578k token 的语料 **~1.5 h/epoch**（stride=128）。
- 但**在发散修好前，长跑没有意义**——1.5 h 后得到的是一个卡在 ln(V) 的适配器。
- 目前唯一"能跑完且 loss 单调下降"的组合是 **LFM2-230M + lr=1e-5 + 600 步以内**；
  Qwen3.5-0.8B 在 1e-7 下 435 步稳定但几乎不学。

## 5. 附带发现

- **CPU 后端训练直接段错误**（`-ngl 0`，rc=139，epoch0 首项）。独立问题，但意味着
  "用 CPU 做数值对照"这条路暂时不可用，遇到时需要先修。
- 队列脚本 `tools/queue_divergence.sh` 可复现本报告 #1-10；`tools/run_lr7_long.sh` 是 lr=1e-7 长跑。

---

# 更新（凌晨）：找到根因 —— **f16 饱和**

## 6. 决定性证据

在 `ggml-opt.cpp` 的 fit 循环里加了一个 **env 门控探针** `GGML_OPT_PROBE_LOGITS=1`（默认关闭，
默认路径 5ep md5 仍 `3136a022…`），每步读回 logits 的 4 行（≈1M 个值）并打印 min/max/mean/nan/行内相等数。

**发散前（iter=2）**：
```
OPT_PROBE iter=2 loss=1.589511 logits[min=-15.9453 max=18.5781 mean=-1.44809 nan=0 row_eq=16/993276]
```

**发散后（iter≥286，lr=1e-4，永久保持）**：
```
OPT_PROBE iter=286 loss=12.422473 logits[min=-65504 max=-65504 mean=-65504 nan=0 row_eq=993276/993276]
```

## 7. 判读

**`-65504` 正是 f16 能表示的最负有限值**（`-(2-2^-10)·2^15 = -65504`）。
而且 **nan=0**、**所有值彼此完全相等**。

⇒ 这不是"算炸了"，而是 **logits 在 f16 路径上被钳到 f16 下界，整张表变成同一个常数**。
所有 logits 相等 ⇒ softmax 均匀 ⇒ CE 恰好 = ln(n_vocab) = **12.42247**（与观测六位吻合），
而且此后梯度对称、模型永远出不来——与"卡死在 12.422 forever"完全一致。

## 8. 这个解释同时符合此前所有观测

| 观测 | f16 饱和如何解释 |
|---|---|
| lr 越大崩得越早（1e-4 ~100 步 / 1e-5 ~250 / 1e-6 ~1200）| 到 f16 上限所需的"参数移动距离"固定，lr 只是改变到达速度 |
| lr=1e-7 跑 1450 步稳定 | 1450×1e-7 = 1.45e-4，还没走到饱和距离 |
| weight decay 0.1 只是稍晚 | wd 只缩小权重，不阻止 logits 增长 |
| LR 衰减也没救 | 衰减前已经走完了大部分距离 |
| AdamW 和 SGD 都崩 | 与优化器无关，是输出表示的动态范围问题 |
| LFM2 也崩（先到 loss 0.005）| 同样是 f16 输出路径；它学得更快所以更早触顶 |
| 我们的 4 项优化全关后逐点相同 | 与 kernel/调度无关 |

## 9. 机制（为什么 logits 会一直涨）

交叉熵配 one-hot 标签时，最优解要求正确类的 logit 相对其它类趋于 +∞；没有标签平滑/权重衰减
约束输出尺度，**训练会持续把 logits 往上推**。f32 下要涨到 3e38 才会溢出，而 f16 只要 ±65504。
所以这是"f16 输出表示 + 无界 logits"的必然结果，只是步数问题。

## 10. 修复方向（按代价排序）

1. **把训练图的 logits/LoRA 输出路径强制 f32**（治本）。已知 `llama-graph.cpp:2345` 有
   `ggml_prec_set_acc(logits, GGML_PREC_F32)`，但探针显示仍有 f16 环节介入（值被钳到 f16 下界），
   说明某处（很可能是 LoRA delta 或某次 cast）仍走 f16。下一步用同样的探针逐节点定位。
2. **给 logits 加界**（治标、便宜）：标签平滑，或对 logits 做 clamp（例如 ±60），
   让 CE 不会无限推高。
3. **限制训练步数/LR**：`lr ≤ 1e-7` 实测 1450 步稳定（但几乎不学：1.583→1.465）。

## 11. 结论

- **真实训练在修好 f16 输出路径前不能长跑**，不是性能问题而是数值表示问题。
- 吞吐侧结论不变：0.9-1.2 s/步、578k token 语料 ~1.5 h/epoch。
- 新工具：`GGML_OPT_PROBE_LOGITS=1`（默认关闭，零行为变化）可直接观察 logits 动态范围，
  以后任何"loss 卡在 ln(V)"的现象都能用它一眼定性。

---

# 更新 2（深夜）：修复尝试 `GGML_VK_FORCE_F32_ACC`

## 12. 改动

`ggml-vulkan.cpp` 的 `ggml_vk_mul_mat_q_f16`：新增 env 门控 `GGML_VK_FORCE_F32_ACC=1`，
把 `ggml_prec_get_acc(dst)` 强制成 `GGML_PREC_F32`（默认关闭，**默认 5ep md5 仍 `3136a022…`**）。

验证开关确实生效（`MMDBG` 的 `pipe=`）：
- 默认：`matmul_f16_f32_f16acc_aligned_1`（f16 累加）
- 打开：`matmul_f16_f32_aligned_1`（f32 累加）

## 13. 效果（小样本 145 items/epoch，lr=1e-5）

| | 默认 | FORCE_F32_ACC=1 |
|---|---|---|
| epoch0 | 1.590 → 1.328 | 1.587 → **1.325** |
| epoch1 | 0.765 → **6.096（崩）** | 0.777 → **0.858（稳）** |
| epoch2 | **12.422（死）** | 0.592 → 0.718 |
| 崩溃点 | ~250 步 | **~540 步**（iter=540 时 logits 全 NaN） |

**结论：f32 累加消除了 f16 饱和（那个 ln(V) 平台），把稳定区间从 ~250 步推到 ~540 步，
但没有消除"logits 无界增长"这个根**——越过 ~500 步后 logits 变成 NaN。

**性能代价：可忽略。** 同一实验 3 epoch：默认 469 s，F32_ACC 446 s（噪声内，甚至更快）。

## 14. 剩余问题

f32 累加只抬高了天花板。NaN 来源尚未定位，候选：
1. 某个仍以 **f16 存储**的激活（例如 `llama-graph.cpp:3111` 对 attention 的 `k` 有
   `ggml_cast(..., GGML_TYPE_F16)`）在大值时饱和后污染下游；
2. LoRA delta 或 GDN 状态在某些路径上仍走 f16；
3. one-hot CE 的最优解要求 logit→+∞，需要**标签平滑 / logit clamp** 这类外在约束。

## 15. 明早可直接用的两个选择

- **要跑真训练**：加 `GGML_VK_FORCE_F32_ACC=1`（零性能代价、零默认行为变化），配 `lr ≤ 1e-5`、
  单次 ≤500 步（或每 500 步存一次适配器重开）。
- **要根治**：做 logits/激活的**逐节点量程探针**（把 `GGML_OPT_PROBE_LOGITS` 的思路扩到指定
  tensor）定位 NaN 首现节点；或在 CE 前加 logit clamp（如 ±60），这是最便宜的止血方案。

## 16. 默认行为未变

未设 `GGML_VK_FORCE_F32_ACC` 时：5ep toy_one md5 = `3136a02269be43e62d2a5b6fd49aeec6` ✓；
此前所有性能结论（async、l-tile、缓存、SSM、OUT_PROD）不受影响。

---

# 更新 3：logit clamp 受阻、CPU 段错误分诊

## 17. logit clamp 走不通（已撤销，不留半成品）

尝试在 `ggml-opt.cpp` 的 CE 构造前插 `ggml_clamp(logits, ±60)`，env 门控。实测直接中止：

```
ggml.c:8119: ggml_compute_backward: unsupported ggml op for backward pass: CLAMP
```

- `GGML_OP_CLAMP` **没有反传实现**；`GGML_UNARY_OP_TANH` 也没有（unary 反传只支持
  ABS/SGN/NEG/STEP/RELU/SILU/EXP/SOFTPLUS/SIGMOID/FLOOR/CEIL/ROUND/TRUNC）。
- `SIGMOID` 有反传且天然有界，但 `C·sigmoid(z/C)` 在 |z|≪C 时等于把 logits 缩小 4×，
  等于改训练温度，语义变了，不采用。
- 该段代码**已撤销**（只留一条说明注释），默认路径 md5 复验 `3136a022…`。

**可行的两条路（明天做）**：

| 方案 | 做法 | 成本 | 性质 |
|---|---|---|---|
| **标签平滑**（推荐） | CE 的标签值改成 `eps/V + (1-eps)·onehot`。前向 loss 已按 `Σ(z_i-max-logsum)·label_i` 实现，**labels 一变，前反向自动正确**，kernel 不用改 | 半天（要能把 labels 一次性填成常数，目前是 `set_zero` + 逐 token 写 1.0）| 数学正确、有界最优解 |
| 给 CLAMP 补反传 | 在 `ggml.c` 的 backward switch 加 `GGML_OP_CLAMP`（`step(x-min)·step(max-x)·dy`）| 半天（新 op + CPU/Vulkan + 套件）| 更通用，但要动全项目共用的 op 表 |

## 18. CPU 训练段错误：不是普遍问题，是 Qwen3.5/GDN 特有

| 模型 | `-ngl 0`（CPU 后端）训练 |
|---|---|
| Qwen3.5-0.8B | **段错误（rc=139）**，epoch0 首项 |
| **LFM2.5-230M** | **正常**：70 items、loss 0.794、acc 92.7%、rc=0 |

⇒ CPU 训练路径本身可用，崩溃只发生在 Qwen3.5（GDN + hybrid memory）。这也意味着
**"用 CPU 做数值对照"对 Qwen 暂时不可用**，要对照只能用 LFM2 或等修。

## 19. 本轮验证结论

- 默认路径（不加任何 env）：5ep toy_one md5 = `3136a02269be43e62d2a5b6fd49aeec6` ✓
- 套件：MUL_MAT 2426、CONT 93、OUT_PROD 71、REPEAT_BACK grad 23115 —— **默认与
  `GGML_VK_FORCE_F32_ACC=1` 两种设置下都全绿**
- 新开关全部默认关闭、零行为变化：`GGML_OPT_PROBE_LOGITS`、`GGML_VK_FORCE_F32_ACC`

---

# 更新 4：标签平滑实测（未阻止发散）—— 重要负结果

## 20. 实现

kernel 侧实现，**不改 labels**（避免每步 242 MB 上传）：两个 CE shader 里把有效标签算成
`(1-eps)·onehot + eps/V`，eps 通过已有的 `p.param1` push constant 传入（host 读
`GGML_OPT_LABEL_SMOOTH`，默认 0）。eps=0 时表达式逐位退化为 one-hot，因此：
- 默认 5ep md5 仍 **`3136a022…`** ✓
- CE grad 套件在 eps=0 与 eps=0.1 下都 23115/23115 ✓

## 21. 结果：**仍然发散**

eps=0.1、lr=1e-5、小样本 8 epoch（1160 步）：

```
epoch0: 3.806 → 3.422      (loss 基线抬高，符合平滑预期)
epoch1: 2.941 → 2.895      (在学)
epoch2: 2.716 → 7.147 → 11.076   ← 又开始冲高
epoch3: 12.422 (全平)      logits[min=max=-65504]  ← 与未平滑时完全相同的终态
```

## 22. 这个负结果的推论（很重要）

标签平滑把 CE 的最优 logit gap 从 **∞ 限到约 14.6**（`log((1-eps)(V-1)/eps)`）。
如果发散是"CE 无界最优"驱动的，平滑后 logits 根本不该超过 ~15，更不该到 65504。

**所以：发散不是损失函数驱动的。** 某个与 CE 无关的东西在把激活推到 ±∞。候选：
1. **GDN / hybrid 的循环状态**在长序列/multi-step 下发散（虽然 lr=1e-9 的冻结测试排除了
   "跨 batch 残留"，但**同一 batch 内**的递推仍可能是放大器）；
2. LoRA 在 **所有** linear 层上的累积增益（alpha/r = 2）让残差流缓慢增长；
3. 某个算子的数值缺陷（例如 attention 的 f16 cast、或 softmax 的极端值）。

## 23. 下一步（需要逐节点量程探针）

现在缺的是"**哪个节点最先越界**"。计划：
1. 在 `ggml-opt` 的训练图 dump 节点列表（或复用 `GGML_VK_PERF_NODES`）；
2. 加一个 env 门控，在**指定名字**的节点上读回前 N 个元素并打印 min/max；
3. 从 logits 往上游二分：final norm → 最后一层 → …，找到量级首次爆炸的层/算子。

这比继续盲调 LR 有价值得多：一旦定位到算子，修复就是局部的。

## 24. 当前建议不变

- **能跑**：`GGML_VK_FORCE_F32_ACC=1` + `lr ≤ 1e-5` + 单次 ≤500 步。
- **不要指望**调 lr / wd / 衰减 / 标签平滑能根治 —— 全部实测无效。

---

# 更新 5（11-21 下午）：逐节点探针落地 → 毒化点精确定位 → 守卫修复

## 25. 探针实现：三次迭代才拿到可信数据

目标：在**不扰动训练轨迹**的前提下，读出每一步的激活/梯度量程。前两版都读到了"假数据"，这里把坑记下来：

| 版本 | 做法 | 结果 |
|---|---|---|
| v1 | 训练图算完后，把匹配节点标成 OUTPUT 再重算前向 | **读到的全是别名缓冲区**：`a_softplus-0` 读出来是它的下游 MUL（值域负） |
| v2 | 前向重放前把匹配张量指向私有 buffer | 部分张量仍读到旧计划地址（`a_softplus` 全 0） |
| v3 | **只信持久缓冲**：参数梯度/AdamW m/v（`buf_static`）+ LoRA 权重（adapter buffer） | 完全可信；激活值重放仍受视图别名限制 |

根因（两个，叠加）：
1. `ggml_gallocr_is_allocated()` 把**已有 `data` 指针**的张量当作"外部已分配"，既不重新分配也不复用保护；而前向重放用的张量与训练图是同一批 tensor struct，指针全是训练图留下的。
2. `ggml_backend_sched_alloc_graph()` 在节点数/尺寸不变时**直接复用缓存的分配计划**（`ggml_gallocr_needs_realloc()` 只看 count/size，不看指针和 flags）。所以 OUTPUT 标记、临时关掉 in-place 都**不生效**——计划是训练图（甚至更早的 reserve）算好的。
   - 实测证据：`ALLOC_TRACE` 三次分配全是 `needs_realloc=0`；`gate-0` 与 `a_softplus-0` 计划地址相同（in-place）。

**最终可用的数据源**（不依赖图分配）：
- `OPT_GRAD`：按 gf 节点索引读 `opt_ctx->grad_accs[i]` / `grad_m[i]` / `grad_v[i]`，这些在 `buf_static`（持久 buffer），值永远可信；
- `OPT_NODE` + LoRA 权重：`ggml.0.*.lora_a/b` 是 leaf、adapter buffer，同样可信。

开关（全部默认关闭）：`GGML_OPT_PROBE_NODES`（逗号分隔子串）、`_EVERY`、`_ELEM`、
`GGML_OPT_PROBE_LOGITS`（原有）、`GGML_OPT_PROBE_PTR`、`GGML_OPT_PROBE_DUMP_GRAPH`。
分析脚本：`tools/grad_probe_analyze.py`、`tools/node_probe_analyze2.py`。

## 26. 定位结果：第 0 层 GDN 的 alpha/beta 路径，单 head 溢出

**可复现性**：lr=1e-5、tiny 数据，三次独立运行（默认栈 / 全节点探针 / 只探梯度）都在 **iter 226**
毒化，分毫不差。

毒化前的状态（iter 225）：
```
loss ≈ 0.54–0.68, logits max ≈ 20          ← 前向完全健康
OPT_GRAD blk.0.ssm_alpha.weight.lora_b|v max=6.8e4   ← AdamW 二阶矩已在 f16 上限附近
```

毒化步（iter 226）：
```
acc  blk.0.ssm_alpha.weight.lora_b   nan=8/128, 其余 max 1482
acc  blk.0.ssm_beta.weight.lora_b    nan=8/128, 其余 max 2.1e4
acc  blk.0.attn_qkv.weight.lora_a    全 NaN（8192/8192）
```
- `ssm_alpha` / `ssm_beta` 的输出维度是 `num_v_heads=16`、rank=8 → **8 个 NaN = 某一个 head 的一整行**；
- A 矩阵梯度是全 NaN（`B^T·dy` 混合所有 head，一个 head 的 inf 就污染全部）。

⇒ **不是"整体梯度爆炸"，而是 GDN 反向里某个 head 的 dy 出现 inf/NaN**，再沿反传链污染整个第 0 层。
下一步（iter 227）所有权重参数变 NaN；再下一步 logits 全 −65504 → loss=ln(V)。

**量级背景**（同一运行的 v = AdamW 二阶矩，g_rms≈sqrt(v)）：
| iter | 10 | 30 | 70 | 150 | 225 |
|---|---|---|---|---|---|
| `blk.0.attn_qkv.lora_b` v(max) | 2.5e4 | 1.4e6 | 7.0e6 | 2.2e7 | 4.9e7 |

`g_rms` 从 ~160 涨到 ~7000。f16 上限 65504 只相当于 g≈256，因此**反向中任何 f16 累加/转换都处在
溢出边缘**；某个 head 的局部值一旦超过 65504 就变成 inf。

## 27. 修复：AdamW 非有限梯度守卫（`GGML_OPT_SANITIZE_GRAD=1`）

实现：
- `opt_step_adamw.comp` 加 `#ifdef SANITIZE_GRAD`：`gi` 为 NaN/±inf 时按 0 处理；
- 独立 pipeline `opt_step_adamw_safe_f32`（**默认 shader 源码不变**，因此默认 md5 不受影响）；
- CPU 后端同一环境变量下做同样处理；
- 默认 5ep toy_one md5 = `3136a022…` ✓（守卫是 opt-in）。

实测（默认栈 + 守卫，lr=1e-5，4 epoch = 580 步）：
- **无一次 ln(V) 崩溃**（默认栈在 227 步就死）；
- iter 410 起观察到 `blk.0.ssm_alpha.lora_b|acc` **全 NaN（128/128）**，而 `m/v` 与权重保持有限，
  训练继续 → **守卫生效**，inf 不再污染权重；
- 但这是止血不是根治：进入高激活 regime 后该参数每步都拿到 NaN 梯度、被永久冻结（只受 wd），
  epoch 3 的 loss 从 0.60 回升到 1.37。

## 28. 结论与建议

1. **根因**：GDN（Gated Delta Net）反向在第 0 层产生单 head 的 inf/NaN；f16 累加/转换显著加速到达，
   但不是唯一来源（`OUT_PROD_F16=0` 把梯度尾部降 ~50×，单独仍会在 80 步（lr=1e-4）毒化）。
2. **立即能用的护栏**：`GGML_OPT_SANITIZE_GRAD=1`（默认路径逐位不变）。它把"227 步必死"变成
   "580 步跑完、偶发冻结"，适合作为长跑的保险，但不保证收敛质量。
3. **性能侧不变**：守卫只多一个分支/pipeline，训练速度在噪声内。
4. **下一步（根治）**：
   - 找 GDN 反向里 alpha/beta 路径的 `1/gamma`、`dS·S` 类运算，用 f32 且对极端 decay 做下限；
   - 或对该路径做**全局/逐元素梯度裁剪**（当前只有"跳过非有限值"，没有幅度上限）；
   - 在完成前，真实 SFT 长跑建议：`GGML_OPT_SANITIZE_GRAD=1` + 每 N 步保存适配器 + 监控
     `OPT_PROBE` 的 logits max（>60000 即接近饱和）。

## 29. 组合修复实测（fixD）—— 推荐配置

fixC 的守卫单独使用会"续命但退化"（epoch 3 loss 0.62→1.44）。再叠加去掉 f16 梯度路径：

| 配置（lr=1e-5，4 epoch，epoch 末 loss） | ep0 | ep1 | ep2 | ep3 | 崩溃 |
|---|---|---|---|---|---|
| 默认栈 | 1.33 | — | — | — | iter 227 |
| `SANITIZE_GRAD=1` | 1.33 | 0.84 | 0.62 | **1.44 ↑** | 无 |
| **`SANITIZE_GRAD=1 + FORCE_F32_ACC=1 + OUT_PROD_F16=0`** | 1.33 | 0.86 | 0.68 | **0.78 ✓** | 无 |

结论：**GDN 反向的 inf 源头确实在 f16 梯度路径上**（f32 累加 + 去掉 f16 外积后不再进入"每步 inf"
的 regime），守卫作为最后保险。速度代价约 +30%（tiny 数据 1.05→1.37 s/step）。

**当前推荐的真实训练配置**
```bash
GGML_OPT_SANITIZE_GRAD=1 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
llama-finetune ... --epochs N --val-split 0 -lr 1e-5 ...
```
并在后台跑，每 30-60 分钟检查 loss 是否单调（守卫触发时 loss 会有小台阶）。

## 30. 真实语料全 epoch 验证：守卫防住 NaN 但防不住"逐层冻结雪崩"（2026-11-21）

### 30.1 运行结果（run_real_fixD.log，5033 ubatch，~90 min，rc=0）

推荐稳定性栈（`SANITIZE_GRAD=1 + FORCE_F32_ACC=1 + OUT_PROD_F16=0`），lr=1e-5，1 epoch 真实 SFT 语料
（机器人最短路径任务，重复模板，~1.29M token → 5033 个 256-token 窗口）：

| 阶段 | loss |
|---|---|
| iter 1 | 1.483 |
| iter 151 | 1.044 |
| iter 301 | 0.725 |
| **iter 451-601（最小点）** | **0.635-0.669** |
| iter 901 | 1.281 |
| iter 1501 | 2.448 |
| iter 2251 | 3.360 |
| iter 3001 | 4.075 |
| iter 5033（结束） | **4.509 ± 0.025，仍在缓慢单调爬升** |

无 `loss=12.422`、无全参数 NaN（守卫防住了灾难性毒化），但 loss 从 0.63 单调爬到 4.51 ——
**模型被渐进性破坏**。语料是同模板重复项（位置 0-5000 平均长度 60.9→80.2 字符，仅 +30%），
难度基本平稳，7 倍 loss 上升不可能是数据原因。

### 30.2 关键证据：78/186 个 lora_b 张量冻结，冻结时间呈雪崩级联

探针只监控了 `blk.0.ssm_alpha.weight.lora_b`（acc：iter 20 absmax 33 → iter 220 absmax 175 →
iter 280 起全 NaN 直到结束；m 衰减到精确 0（~1000 步下溢），v 从 ~3e4 衰减到 251）。
但结束后对 `out_real_fixD.gguf` 逐张量 rms 分析揭示了全貌：

冻结张量的 rms ≈ α × 冻结前步数（AdamW 每步漂移 ≈ α·m/√v ≈ 1e-5×0.94，与 toy 一致），
由此可从 rms 反推每个张量的冻结时刻：

| 冻结事件 | 估计时刻 | 范围 |
|---|---|---|
| **blk.0 全层** | **iter ~212-259** | ssm_alpha 212 → ssm_beta 228 → attn_qkv 246 → 其余 ~255 |
| **blk.5.ssm_alpha** | **iter ~331** | 雪崩起点 |
| **blk.1-6 全部参数 + blk.6/7 部分** | **iter ~378-462** | 级联：backward 流向低层，d(x) 变 inf → 下游每层所有参数梯度全 inf |
| **blk.8/9** | **iter ~520-660** | 第二波独立爆炸 |

最终 **78/186 lora_b 冻结（≈ layer 0-9 全灭）**，存活 108 个（layer 6/10-21），
存活张量 rms 全部均匀 ~0.0355-0.0496（= α×~5000 步，正常 AdamW 漂移）。

### 30.3 机制结论（修正 §26 的单点认知）

1. **毒化不是一次性事件，而是逐层推进的雪崩**：GDN backward 的 inf 源在每一层都存在；
   某层 GDN 反向爆 inf → 该层参数梯度 inf（守卫冻结）→ d(x) 沿 backward 方向变 inf
   → **更低层所有参数梯度全部 inf → 全部冻结**。
2. **守卫的副作用是把爆炸变成了永久冻结**：冻结的层停在冻结时刻的状态（数值健康但不再学习），
   存活层继续训练却救不回来 —— loss 单调爬升。
3. **存活层仍在接收"巨大但有限"的错误梯度**（假说）：存活 ssm 参数以正常速度漂移但 loss 上升，
   说明其梯度方向系统性错误（GDN 反向数学本身在大 lora 系数下产生错误方向），
   而非仅仅 f16 溢出。f32acc+no-f16-outprod 只是把 inf 阈值推后了 ~100-150 步。
4. toy 语料 4 epoch 只训 580 步，雪崩只推进到 blk.0+部分（fixD epoch loss 0.78 "健康"），
   **掩盖了同样的问题** —— 长训必现。

### 30.4 下一步

- [x] 全 lora_b 梯度探针 1000 步短跑（`run_probe_allb.sh` → run_probe_allb.log）：
      确认存活层 ssm 参数梯度是否持续异常巨大（vs attn/ffn 正常量级）+ 爆炸层顺序。
- [ ] 根修方向（§28 已列）在真实语料上验证：GDN backward 内部数值（1/gamma 项、极端 decay 下限、
      alpha/beta 路径梯度裁剪）—— 守卫只是把死亡改成冻结，不能根治。
- [ ] 评估"分层 lr"或"ssm lora 冻结 + 只训 attn/ffn lora"的规避方案（若 ssm 反向无法快速修好）。

### 30.5 全 lora_b 梯度探针实测（run_probe_allb.log，1110 步，确定性复现）

推荐栈 + `PROBE_NODES="lora_b"` 每 5 步读全部 186 个 lora_b 的 acc（梯度累加器，持久 buffer 可靠）。
loss 曲线与正式跑逐点吻合（@562=0.661 vs @601=0.669）→ 数据顺序确定性，可直接对齐。

**inf 波的直接观测（首次全 NaN 的 iter）**：

| 层 | 全参数 acc 变 NaN 的 iter |
|---|---|
| blk.0 | **270**（全部 7 个参数同时） |
| blk.1 | 430-445 |
| blk.2 | 445-450 |
| blk.3 | 450 |
| blk.4 | 450-460 |
| blk.5 | 460-490 |
| blk.6 | 490- |
| blk.7 | ~560-635 |
| blk.8 | 635-670 |
| blk.9 | 670-725 |
| **blk.10-21** | **1110 步内从未 NaN（正式跑 5033 步也未冻结）** |

**新事实（修正 §30.2 的"雪崩"解释）**：

1. **爆炸由数据窗口触发，而非梯度级联**：blk.1-6 在窗口 430-490（同一数据区域）接连爆 inf，
   blk.8/9 在 635-670；爆炸时刻各层的 lora 漂移量完全相同（rms≈0.004=α×400），
   而 layer 10-21 漂移到 0.047（12 倍）仍未爆 → 触发条件 = **语料内容 × 各层自身 GDN decay 画像**，
   低层画像更极端。backward 级联只是"同层内"传播（GDN inf → 同层 attn/ffn 梯度 inf）。
2. **波停在 9/10 层**：深层 GDN 的 decay 画像在本语料所有 5033 个窗口上都不触发极端条件。
3. **爆炸可提前 ~200 步预警**：blk.2.ssm_beta 的 acc absmax 在健康期就 ×28/190步 增长
   （195→5490），爆前 200 步已达同层邻居的 50-100 倍。ssm_alpha/beta 路径梯度从一开始就是
   同层 attn/ffn 的 20-50 倍（blk.2: ssm_beta 2610 vs attn_qkv 35 @iter≤190）。
4. **可行缓解（根修前的工程护栏）**：按参数梯度 absmax 相对同层中位数超阈值（如 ×50）时
   冻结该参数/降 lr —— 等价于把守卫从"非有限"扩展到"异常巨大"，可保住参数在爆前的健康值，
   避免被垃圾方向驱动。候选实现点：`ggml_opt_eval` 的 OPT_STEP 前（CPU 侧检查 acc readback
   代价高；可在 Vulkan AdamW shader 内做 per-element/partial 检查，或先做 CPU 原型验证收益）。

**产物**：`out_real_fixD.gguf` md5 `1ce33cbac71f18a980ee47a7cba51d8a`（不可用于推理：layer 0-9 适配器冻结在半途状态）；
`run_probe_allb.log`（123876 条梯度记录）+ `tools/grad_allb_analyze.py`（复现分析）。

### 30.6 重建后的探针行为澄清（无回归）

重建（含 `op == GGML_OP_NONE` 槽位过滤）后烟测确认：

- `OPT_GRAD`（梯度/动量，可靠）工作正常；训练数值与重建前一致（tiny 首 4 iter loss 1.587/1.620/…）。
- 旧 v2 探针（nodeprobe3/4 时代，keep=1"标记+读真实 buffer"）已被 v3 重放设计替代；v3 重放对
  **被融合 GDN 核吞掉的内部节点**（a_softplus/beta/state_predelta 等）读零——融合核不写这些
  中间节点，属已知限制而非回归；对融合段之外的普通激活节点重放仍有效。
- 参数张量（op=NONE）不再进入重放槽位（本次修复）→ 不再打印误导性零行。
- 结论：观察 GDN 内部激活只能靠 OPT_GRAD + 权重 dump；若未来需要 a_softplus 等内部值，
  需给融合核加 debug 输出或在融合开关关闭模式下重放。

## 31. 梯度幅值守卫（GGML_OPT_GRAD_ABS_LIMIT）实现与真实语料验证（2026-11-21 傍晚，用户外出窗口）

### 31.1 动机与设计

§30.5 的结论：守卫把"非有限"拦截扩展到"异常巨大"是根修前的最佳工程护栏——爆炸参数在到达 inf
之前 ~200 步就有 50-100× 同层邻居的梯度（错误的驱动方向），拦截它们可保住参数健康值。

**实现**（全部 opt-in，默认路径不动）：

- `opt_step_adamw.comp`：新增 `#if defined(GRAD_ABS_LIMIT)` 分支——`|g| > LIMIT` 的元素梯度按 0
  处理（单次比较同时捕获 NaN/inf；注意本机 glslc 拒绝标量 `fabs`，用 `abs`）。
- 3 个编译期变体管线 `opt_step_adamw_safe_g{100,1000,10000}_f32`（vulkan-shaders-gen 注册、
  types.h 字段、ggml-vulkan.cpp 创建）；getter 按 `GGML_OPT_GRAD_ABS_LIMIT` 分桶选择
  （≤100→g100，≤1000→g1000，>1000→g10000）。
- CPU `ops.cpp` 同逻辑（`std::fabs`，需 `GGML_OPT_SANITIZE_GRAD=1` 同时设置才启用）。
- 备份：`recover/guard/`（5 个文件改前快照）。

**位级闸门**：重建后默认路径 toy_one 5ep md5 = `3136a02269be43e62d2a5b6fd49aeec6` ✓，
loss 0.16780/0.15815/0.14929/0.13196/0.10950 全等 ✓。守卫变体烟测（toy，梯度全 <1000 不触发）
md5=`a60c0b61…` 与 plain-sanitize 特征一致 ✓。

### 31.2 验证跑（真实语料全 epoch，lr=1e-5，推荐栈 + GRAD_ABS_LIMIT）

| 跑 | 配置 | 状态 |
|---|---|---|
| G-1000 | limit=1000，probe lora_b every=50 | 运行中（out_real_g1000.gguf） |
| G-100 | limit=100 | 排队（串行） |

**判据**：未守卫跑在 iter 451-601 达最小 0.63 后单调爬升到 4.51；守卫跑若在 iter 700-2000
继续下降或维持 ≤0.9，即证明"巨大但有限"的错误梯度是劣化主因，护栏方案成立。
对照锚点（未守卫）：151→1.044，301→0.725，451→0.635，601→0.669，901→1.281，1501→2.448，
2251→3.360，3001→4.075，5033→4.509。

### 31.3 结果

**G-1000 已完成（rc=0，86 min，md5 `1d66c99f…`，终值 loss=4.566）——守卫未能阻止劣化，且略有害**。

| iter | 未守卫 | G-1000（limit=1000） |
|---|---|---|
| 101 | ~1.1 | 1.227 |
| 201 | ~0.9 | 0.893 |
| 301 | 0.725 | 0.726 |
| 401 | ~0.66 | 0.661（最小点） |
| 501 | ~0.68 | 0.702 |
| 601 | 0.669 | 1.102 |
| 701 | ~1.05 | **1.516（更早更高）** |
| 1001 | 1.7 | 2.261 |
| 1501 | 2.448 | 3.104 |
| 2001 | ~3.0 | 3.452 |
| 3001 | 4.075 | 4.292 |
| 4001 | ~4.4 | 4.616（开始饱和） |
| 5033 | 4.509（仍在爬） | **4.566（饱和平台）** |

- 前 ~400 步与未守卫逐点一致（梯度 <1000 不触发），~400 后轨迹分叉。
- 探针 acc（AdamW 读取前的原始梯度）无 inf、且大梯度移到更深层（blk.10-18 出现
  2-6e3）——幅值守卫打破了"增长到 inf"的回路，但 loss 照样爬升。
- **机制修正**：巨大梯度是症状不是病因。GDN/ssm 路径在 lr=1e-5 下的 loss 地形本身陡峭
  （§30.5 已知 lr=1e-6 不发散），幅值拦截救不了方向性错误。决定性实验改为
  **GGML_OPT_FREEZE_PATTERNS=ssm 冻结实验**（只训 attn/ffn lora）：若 loss 健康下降则
  确认 ssm 路径为唯一毒源，同时给出可用的训练配方。

**G-100 已被替换**（原脚本存为 `run_real_g100.sh.keep`）：G-1000 已证明幅值守卫无效，
队列位置改为"重建 + freeze-ssm 决定性实验"。G-1000 附加发现：爬升在 ~4000 步饱和于 ~4.57
（所有爆炸参数冻结后，存活参数达到一个坏的平衡点），而非未守卫的单调爬到 4.51+。

**freeze-ssm（GGML_OPT_FREEZE_PATTERNS=ssm，只训 attn/ffn lora）运行中**（17:34 起，ETA ~19:00）：
- 冻结生效指纹已验证：iter 100 时 ssm_alpha/ssm_beta 的 |m|=0（AdamW 从不触碰），attn/ffn |m| 正常。
- 早期轨迹：1→1.483，51→1.456，101→1.250，151→1.070（正常下降，略慢于全参跑的 1.044）。
- 判据：iter 400-1000 窗口（此前所有 lr=1e-5 跑在此爬升）是否继续下降/走平。
- **结果：rc=0，87 min，md5 `4314e57d…`，终值 loss=3.986**（未守卫 4.509 / G-1000 4.566）。
  冻结 ssm 只带来 ~0.5 改善，主体爬升（0.68→3.99）照样发生 → **爬升不由 ssm lora 训练驱动**。
  适配器位级验证：fz 跑的 ssm lora_b 全部精确 0、ssm lora_a = init 值 ✓（冻结实现正确）。

### 31.4 新证据：语料难度梯度（可能解释大部分"发散"）

语料结构分析（`data_sft_v8.txt`，1833 个 user 提示）：

| 提示区间 | 平均网格面积 |
|---|---|
| 0-350 | 44.9 |
| 350-700 | **33.8（最简单）** |
| 700-1050 | 78.1 |
| 1050-1400 | **86.6（最难）** |
| 1400-1750 | 82.9 |
| 1750-2100 | 56.0 |

- 所有 lr=1e-5 跑的 loss 最小点（iter 400-451 ≈ 窗口 250-500）**恰好对应最简单题区间**；
  爬升起点与大网格题（11×10 等）到达时间吻合。
- 语料按难度排序且单 pass 不重复 → 在线学习只面对"不断上移的难度前沿"，loss 自然跟踪难度。
  toy 语料（重复 4 epoch）有重访学习，所以跨 epoch 下降。
- **决定性测量结果（lr=1e-9 纯评估扫，权重漂移 ~5e-7 可忽略；lr=0 被 `GGML_ASSERT(alpha>0)` 拒绝）**：

| 区段 | base loss（lr=1e-9 扫） | 训练跑同区段 loss |
|---|---|---|
| head20 = 窗口 1-1008 | **平坦 1.60→1.71** | 降至 0.66-1.05（学习有效） |
| tail20 = 窗口 ~4025-5033 | **平坦 1.65→1.74** | **3.99-4.57（损伤）** |

  **base 模型全语料轮廓基本平坦（~1.7），"难度梯度"假说被否定**：网格变大对 base 的 loss 影响
  温和（1.60→1.74）。训练适配器让模型在语料后段比 base 差 **2.3-2.9 nat** —— 爬升是真实损伤，
  且损伤随训练步数累积。
- 排除清单（至今）：数据难度 ✗、f16 梯度溢出 ✗（fixD 栈已消）、非有限梯度 ✗（守卫）、
  ssm lora 训练 ✗（freeze-ssm 仍爬）、幅值驱动 ✗（G-1000 仍爬且略差）。
- 剩余主假设：**GDN backward 产生的 d(x) 数学性错误** —— 它污染所有下游层的 attn/ffn 梯度
  （freeze-ssm 下 ssm lora 不更新但 GDN backward 照跑，损伤仍在 ✓ 与观测一致；toy 第 4 epoch
  的 0.68→0.78 小幅回升也是同一污染的小尺度表现）。
- **外科手术验证 #1（ffn21-only，tail20 测定）**：只训 blk.21 的 ffn lora
  （`FREEZE_PATTERNS=blk.0.…blk.20.,ssm,attn`，其梯度路径完全不经过任何 GDN backward）：
  **1.743 → 0.791 @iter 983，全程单调下降，零爬升**（983/1041 步时被我误杀，结论已足够；
  干净梯度训练不仅无害还高效学习）。
  → 干净梯度训练是安全的；**污染源锁定：经过 GDN backward 的梯度携带毒物**。
  （与 freeze-ssm 组合推断：损伤不与可训参数量成比例——参数减到 2/3 爬升率几乎不变
  → 不是"漂移总量"效应，是通道性污染。）
- **外科手术验证 #2（ffn-all，tail20）**：只训全部 ffn lora（`FREEZE_PATTERNS=ssm,attn`）：
  **1.743 → 0.668 @1041 全程单调下降，零爬升** —— ffn 梯度虽穿过更高层的 GDN backward，
  完全干净。
- **外科手术验证 #3（attn-only，tail20）**：只训全部 attn lora（`FREEZE_PATTERNS=ssm,ffn`）：
  1.743 → 0.863@612 → **1.534@1041（后半段爬升）** —— **attn lora 训练有毒**，起始点 ~600 步。

### 31.5 判决：毒物通道 = attn 梯度路径（GDN backward 的邻居）

| 训练子集 | 数据 | 结果 | 判定 |
|---|---|---|---|
| ffn21-only | tail20 | 单调降 → 0.79@983 | 无毒 |
| ffn-all | tail20 | 单调降 → 0.67@1041 | 无毒 |
| **attn-only** | tail20 | **0.86@612 → 1.53@1041 爬升** | **有毒** |
| attn+ffn（freeze-ssm） | 全语料 | 0.68 → 3.99 爬升 | 有毒（一致） |
| attn+ffn+ssm（全参） | 全语料 | 0.68 → 4.51-4.57 爬升 | 有毒 + ssm inf 爆炸 |

关键推理链：
1. ffn 梯度在 backward 顺序中先于本层 GDN backward 完成，且不经过任何 GDN backward 的
   写路径 → 干净。
2. attn 梯度 = attn_backward(d(gdn_in))，其中 d(gdn_in) 由本层 GDN backward 产出 → 有毒。
3. ffn-all 干净说明 GDN backward **传递下去的 d(x) 数值是正确的**（否则更低层的 ffn 也会被污染
   ——它会经 d(x_{k+1}) 传导）。
4. ∴ 毒不在"传下去的 d(x) 数值"，而在 **attn 梯度的落盘过程**：最可能是 GDN backward 以
   别名/原地写（in-place reuse）覆盖了 attn 路径的梯度 buffer（解析值正确、存储被污染），
   或 attn backward 消费的 d(gdn_in) 视图被 GDN backward 的后续写覆盖（顺序 bug）。
5. 与既有观测全部吻合：每层 attn 参数与 ssm 参数**同一 iter 同时冻结**（同一污染源同一时刻）；
   toy 4-epoch 的 epoch3→4 回升（0.68→0.78）是小尺度同现象；base 轮廓平坦排除数据难度；
   freeze-ssm 参数减到 2/3 爬升率几乎不变排除"漂移总量"效应。

**验证 #4（已完成）**：attn+ffn 在 tail20（与单家族测定同数据）：
0.672@601（最小）→ 0.720@721 → **0.764@1041（爬升 +0.09 后趋平）**，起点 ~620 步与
attn-only（~600）一致 —— 交互/阈值假说被否定，毒物载体是 attn 梯度路径本身。
（注意幅度差异：attn-only 爬 +0.67 未饱和，attn+ffn 爬 +0.09 即趋平 —— 说明梯度污染的
表现形态受组合影响，机制细节待梯度 dump 确认，但"含 attn 即爬升、纯 ffn 永不爬升"在
4 个配置上完全一致。）

**根修目标修正**：不只是 §28 的"GDN backward 内部数值"（1/gamma 等）——那解释 ssm inf 爆炸；
现在还要查 **GDN backward 与 attn 梯度路径之间的 buffer 别名/写顺序**。下一步实验：
attnall + OPT_GRAD 探针（EVERY=20）在爬升窗口（~600 步）dump attn 梯度 acc，看是否出现
异常值/符号翻转；以及用 gdn_real_cmp 工具对同一 batch 做 CPU vs Vulkan 的 attn 梯度对拍。

## 32. 1122 追查：真凶定位（推翻 §31.5，完整判决链）

### 32.1 探针全量数据（attnall + OPT_GRAD，tail20 1041 步）

- 前向激活全程稳定健康（attn-0..23 absmax ~0.7 恒定，replay 探针 320 步零 NaN）→
  **不稳定纯在 backward 侧**。
- lora_b 梯度死亡波（首次 nan）：blk.0@240 → blk.1@360 → blk.2@460 → **blk.3（全注意力块）@660**
  → 停在 blk.4。**blk.3 的梯度链完全不经过任何 GDN backward → §31.5 "GDN backward 污染 attn"
  被推翻**。loss 爬升起点(~680) = 波扫完 blk.0-3 的时刻。
- >100 absmax 的 ramp 波按块序单调上移（blk.0 最先），全注意力块只在 loss 爬升后才开始 ramp。

### 32.2 路径修正：训练不走手写融合 GDN backward

`llama-context.cpp:4092`：无 LLAMA_TRAIN_FUSED_GDN 时禁用融合路径（"GATED_DELTA_NET_BACK has
no GPU kernel yet"）。训练图 = **chunked delta-net**（cumsum/solve_tri/tri/标准 op 组合，
CS=64，4 chunk）。之前怀疑的手写融合 backward 不在训练路径上。
（LLM 图反向段命名：q_in/k_in/v_in/g_in/b_in、k_cumdecay、g_cs、g_last_exp_t、decay_mask、
dnet_add_ch_lhs 等，LST 输出形状 [64,64,4,16]。）

### 32.3 E1：G-100 改善但不阻止 inf

GRAD_ABS_LIMIT=100：终点 1.534→0.962、min 0.849→0.794，但 21 个参数的 acc 照样 NaN
（blk.0 与无守卫完全同时@240）→ **inf 形成与权重更新无关**。

### 32.4 E2-E4：事件精确化（新工具 grad-chain dump + keep-alive）

新增工具（ggml-opt.cpp，本会话实现，全部 env 门控、默认惰性）：
- `GGML_DUMP_GRAD_PATTERNS`（含 LIST/ALL/`#lo-hi` 节点区间）+ EVERY/MIN/MAX：
  在训练图计算后 dump "grad for ..." 张量统计 + 首个非有限元素 + ctx + src0/src1 名字
  与坏张量 src 头部采样。
- `GGML_KEEP_GRAD_PATTERNS`：把匹配的梯度张量标为图输出（allocator 保活）→ dump 读数精确。

方法论教训：**事后 dump 的瞬态张量读数不可靠**（图池内存已被后续节点复用——E2 的
"attn_gated-23 NaN"是伪影：其消费者 4840 读到的输入算出的输出干净且小 8 个数量级）。
可靠来源只有两类：persistent grad_accs（OPT_GRAD）与 keep-alive 标记的张量。

精确判决链（keep-alive #10400-12600，1411 张量全保活）：
- iter 232/233 唯一垃圾源 = **node_11950：MUL_MAT（blk.0 ffn_down 的转置权重 dx 路径，
  即 mm_via_transposed_weight 优化路径）**——输出 NaN（232）/1e38 级稀疏值（233），
  234 自恢复。
- 其全部输入干净且被保活证实：d(y)（blk.1 整段 10400-11950 全 clean）、lora_a 参数有限、
  W_down 冻结。**干净输入 → 垃圾输出 = 读前写竞争（race）特征，不是数值爆炸**。
- NaN 灌入 blk.0 lora accs（慢性 14 张量，234+ 持续）→ 与 OPT_GRAD 探针 blk.0@240 吻合。

### 32.5 主嫌疑：冻结转置缓存的跨 submission 同步缺口

`ggml_frozen_transpose_cache_after_compute`（ggml.c:7354）：CONT 核把转置直接写进
cache buffer（1536MB 常驻），**CPU 侧立即标记 valid=true，无任何同步**。
llama-finetune 默认启用缓存（c≤256）+ async submissions。下一次迭代新图以 leaf 复用
cache buffer——若跨 submission 对外部 buffer 的依赖缺少同步，mul_mat 读到 fill 完成
前的陈旧内容 → **瞬态垃圾读**（cache 本身最终会被写对 → 234 恢复 ✓）。
事件量级依赖（ramp 推高队列压力/时序）→ 为什么在 ~232 而非更早。

**E6（进行中）**：GGML_CACHE_FROZEN_TRANSPOSES=0 重跑同配置。若 NaN 事件消失 → 坐实。
修复方向：after_compute 标 valid 前 `ggml_backend_synchronize(cache.backend)`
（或 fill 后首迭代强制 re-arm CONT）。

### 32.6 E6/E7：缓存与提交模式均洗清 → 事件是确定性的

- E6（GGML_CACHE_FROZEN_TRANSPOSES=0）：NaN 时序与基线完全一致（blk.0@240）→ 转置缓存洗清。
- E7（GGML_VK_SERIALIZE_SUBMISSIONS=1）：同样 blk.0@240 → async submission 洗清。
- **事件在所有配置下精确复现于同一迭代 = 确定性、数据/权重态依赖，不是时序 race。**

### 32.7 E4 精读：零输出 + 垃圾输出的真结构

keep-alive 精确读法（#10400-12600 全保活）在 iter 232 显示：
- 多个 OUT_PROD（lora 路径，src1 = 转置视图）输出**精确全零** —— 原因合法：ffn lora_b 在
  freeze 下从未更新（LoRA B 初始为 0，adapter 验证 rms=0）→ B·d = 0 ✓ 不是 bug。
- **真正的垃圾源 = 基础权重路径的 MUL_MAT（转置权重 dx：mul_mat(cont(transpose(W_f16)), d_y)
  + GGML_PREC_F32）**：其输出（ADD 的 src1）在 232 首 8 元素 NaN、233 含 ~3.4e38 级值（ADD
  溢出成 inf），而其全部输入经 keep-alive 证实有限（d(y)=1.36e5 无 inf、W 冻结、f32 全程）。
- 污染随后灌入 blk.0 lora accs（慢性 NaN）→ 与 OPT_GRAD blk.0@240 吻合；234 自恢复。

⇒ 结论收窄为：**该 mul_mat 管线在特定迭代产出垃圾（输入有限、确定性、数据量级依赖）**。
E8（进行中）：把该 MUL_MAT 输出张量（名字 node_11950）keep-alive 后精确读回——若仍垃圾
则核内 bug 实锤；若干净则 keep 改变了别名行为 → 定位到 buffer 重叠。

### 32.8 根因实锤（独立探针复现）+ 修复

**独立探针（tools/mm_b16_probe.cpp）在训练图外复现腐蚀**：
mul_mat(A f16 [1024,3584], B f32 [1024,256]) + GGML_PREC_F32，B~1e2 干净、**B~6e4 已
nan=196k/inf=184k**、B~1.4e5 nan=741k。{F32,F32} f32acc 管线同样腐蚀；dispatch 日志
（GGML_VK_LOG_MM=1）显示管线 = matmul_f16_f32_aligned_1，acc_prec=10（F32）。

**机制**：设备 = AMD 私有驱动 + KHR_coopmat（coopmat1）→ cm1 分支注册的 coopmat<f16>
shader 在服役。KHR_coopmat 要求 A/B/C 同类型，glslc 对 ACC_TYPE=float 的混合声明在此
驱动上退化为**全程 f16（含累加器）**——GGML_PREC_F32 被 cm1 shader 无视。任何乘积/部分和
超过 f16 范围 → inf → NaN。**scalar 分支在本驱动上不可用**（GGML_VK_DISABLE_COOPMAT=1 时
进程静默退出 rc=127）；fp32 编译 blob（LOAD_VEC=4）与 fp16 tile 配置不兼容（数值错误）。

**修复（graph 级幂次缩放，数学精确）**：ggml_compute_backward 中把梯度操作数预除 2^12、
结果乘回 2^12（浮点幂次缩放无舍入误差），覆盖：
- MUL_MAT backward 三分支（out_prod dW / 转置权重 dx / out_prod fallback）；
- SOLVE_TRI backward（out_prod(grad,a_inv) 与 G_A 的 mul_mat）——后者解释了修复 v1 后
  残留的 blk.0@340 NaN。
探针验证：B~1.4e5 预缩放后 nan=0/inf=0，相对误差 1.5e-5（f16 级）。
2^-12 覆盖 |grad| ≤ 2.7e8（实测最大 3.7e7，7 倍余量）。

注：修复改变了 f16 舍入路径 → 训练轨迹与历史跑不再逐位可比（md5 门失效，属预期）；
前向路径未动，CPU 后端数学精确不受影响。

### 32.9 夜间假设检验（1122 凌晨，全参 5033 窗，全部零 NaN）
| run | 配方 | 最小 | 爬升起点 | 判决 |
|---|---|---|---|---|
| v2 | fix+G-100 | 0.723@500-600 | ~950 | 基准 |
| v4 | +freeze-ssm | 0.730@600 | ~650 | ssm 漂移非元凶 |
| v5 | +lr 3e-6 | 0.891@900 | ~1050 | 漂移幅度非元凶（lr×1/3.3 仅推迟 ~100 步） |
| v8 | +β2 0.95 | 0.722@600 | ~1000 | AdamW v-lag 非元凶 |
| v7 | +freeze attn_qkv,gate | 0.741@473 | ~900 | GDN-attn 漂移非元凶 |
| v9 | +freeze "ssm,attn_qkv,gate"（仅 ffn+FA） | 0.738@520 | ~1000 | 统一漂移理论死亡 |
| v11 | +状态重置每 400 批（新 GGML_FT_STATE_RESET_WINDOWS） | 0.723@500 | ~1000 | **轨迹与 v2 逐值一致** → 状态链理论死亡 |

**结论**：
1. coopmat1 f16 修复完全成立（全程零 NaN，旧跑 240 步即死）。
2. 预修复的"干净"基线是假象——sanitize 把 GDN 块以下的梯度流切断（事实上冻结下栈），
   ffnall 1.74→0.668 是残废网络的缓慢拟合。
3. 修复后的真实训练动力学在 ~600-1100 迭代失稳（0.72→2.2+ 单调爬升），与训练子集、lr、
   β2、recurrent 状态全部无关。剩余嫌疑 = f16 精度梯度与 ramp 的相互作用 / 优化器机制 /
   真失稳——后续课题。
4. 实用交付：**out_real_head700.gguf**（700 窗单遍适配器，loss 0.787@710 接近最小值；
   原文件名 out_real_full_v2.gguf 已更名）。全跑最小值稳定在 500-600 迭代
   （loss ~0.72-0.74 vs 基线 1.74）。**不要使用任何 1400+ 迭代的适配器（loss 2.2+）。**
5. 新增基础设施：GGML_FT_STATE_RESET_WINDOWS（finetune.cpp，epoch 回调包装 + 周期性
   llama_memory_clear）；GGML_OPT_ADAMW_BETA2（ggml-opt.cpp）；GGML_DUMP_GRAD_*/KEEP_*
   诊断族；MM_DISPATCH 日志（GGML_VK_LOG_MM）。

### 32.10 追加（v8-v12 + 数据段检验 + clamp 模式）
- v8（β2=0.95，新 GGML_OPT_ADAMW_BETA2）：爬升依旧 → v-lag 非元凶。
- v9（freeze "ssm,attn_qkv,attn_gate"，仅训 ffn+FA-attn）：爬升依旧 → 统一漂移理论死亡。
- v11（GGML_FT_STATE_RESET_WINDOWS=400，每 400 批清空 recurrent memory）：轨迹与 v2 逐值
  一致 → 状态链理论死亡（finetune.cpp 新增 epoch 回调包装）。
- 数据段检验：base 模型在语料窗口 800-1547 的 loss 平坦（1.79-1.89），训练 loss 穿越 base
  （~1300 处 1.94 > 1.79）→ 语料难度非爬升原因，真实退化确认。
- v12（GGML_OPT_GRAD_ABS_CLAMP=1，clamp-to-bound 代替清零，tail20）：min 0.989/final 1.788
  —— clamp 比 zero 差（保留错误方向的大梯度）；zero 模式（E1）最优。
- **爬升定性**：与训练子集/lr/β2/状态/数据全部无关，为修复后真实训练动力学的固有失稳。
  实用解 = 最小值处停止（500-600 迭代，loss ~0.72-0.74；head700 适配器已交付）。
  后续课题：失稳机制、早停/best-checkpoint 功能、方向性梯度守卫的再设计。
