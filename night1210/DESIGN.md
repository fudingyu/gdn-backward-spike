# NIGHT 1210 — 实验设计 v2（已被当晚实测数据改写）

## 0. 当晚（18:00-19:00）实测推翻的三个前提

### 0.1 "held-out 泛化" 从未存在

`data_sft_w800_1600.txt` 是 `data_sft_v8.txt` 的**字节子串**：

```
v[226419:452838] == w   -> True（逐字节）
所有训练 run 的 -f 都是 data_sft_v8.txt
```

所以 0.765 / 0.573 / 0.50650 全是**训练集内 loss**。历史上不存在任何泛化测量。

### 0.2 训练 loss 是格式指标，不是能力指标

同一 120 条记录、同一 prompt、同一答案格式，只把答案内容在同族内轮换：

| adapter | 真答案 loss | 打乱答案 loss | 差 |
|---|---|---|---|
| e5best | 0.51221 | 0.51354 | **0.26%** |
| base | 1.57483 | （见 S1） | — |

**e5best 的 loss 无法区分答案对错。** 生成侧完全吻合：grid 输出 `DDDDDRRRRRR...` 重复串，
cont 输出恒定 `{"ops": [[0, 1, 1, 1, 1]], "min_steps": 1}`，prog 输出恒定 `{"value": 1}`。
格式对、内容恒定 —— 它学到的是答案的边缘分布 + 格式，不是 prompt→answer 映射。

### 0.3 原因可以量化：答案空间的边际主导 + 答案串复用

| 族 | train 内不同答案数 | holdout 答案在 train 中逐字出现过 |
|---|---|---|
| grid | 714 | **66.5%** |
| cont | 382 | 53.9% |
| prog | **37** | **99.4%** |

答案 token 只占流的 ~20%（prompt 是模板化中文，占 80%）。在这个组合下，
"预测答案的边际分布" 就是 loss 最小解：它能压掉 80% 的 prompt token，
而答案部分只要学到 37-714 个高频串的分布即可 —— 不需要读题。

### 0.4 但 adapter 确实降低了答案 NLL（弱信号，非零）

teacher-forced 答案 NLL（GBNF 强制金标，logprob 即 log P(gold_t|·)），6/族：

| | grid | cont | prog | ALL |
|---|---|---|---|---|
| base | 2.163 | 1.804 | 4.618 | 2.177 |
| e5best | 0.732 | 0.939 | 4.880 | **1.111** |

adapter 把 grid/cont 的答案 NLL 砍了一半。但**判别力**没有改善：

| | top1（K=4，chance 0.25） | gold-vs-wrong gap |
|---|---|---|
| base | 0.417 | +0.062 |
| e5best | — | **+0.014** |

换 prompt（同答案、不同题）的代价只有 **0.06 nats/token** —— 模型基本不读题。

## 1. 因此今晚的核心问题改写为

> ~~训练能不能无限稳定地降 loss~~（已解决，且该指标已证伪）
> **在这条 pipeline 上，模型能不能学会"读题→答对"？瓶颈是容量、数据、还是目标函数？**

## 2. 判据（预注册）

| 实验 | 判据 | 若成立说明 |
|---|---|---|
| S1 格式/内容对照（4 adapter） | 打乱答案 loss 与真答案差 <2% | loss 是格式指标（预期全中） |
| S2 判别力矩阵（4 adapter） | top1 > chance + 0.15 才算"学到映射" | 当前预期全部接近 chance |
| S3 记忆上限（50 条 × 30 epoch） | 训练后在这 50 条上生成 exact-match | **能背下来 → 瓶颈是数据量/泛化；背不下来 → 瓶颈是容量或优化** |
| S3b 打乱答案训练（train80, 1 epoch） | 最终 bar loss 与真答案 1 epoch 相差 <2% | **目标函数在原理上无法区分对错**（比 S1 更硬：是训练侧证据） |
| S4 诚实重训（train80, 3 epoch） | 判别力 top1 是否超过 base | 交付物是否成立 |
| S5 新 adapter 全指标 | — | — |

## 3. 夜间链（23:00 启动，严格串行，WINPID 协议）

| 步 | 内容 | 预算 |
|---|---|---|
| S1 | 格式/内容对照：4 adapter × {真答案, 打乱答案} NLL（120 条） | 20 min |
| S1b | 流 PPL 矩阵：base/dbest/d7best/e5best × holdout20（+base/e5best × indist/ood） | 25 min |
| S2 | 判别力矩阵：4 adapter × holdout20，36 条/个，K=4 | 55 min |
| S2b | answer-NLL 基线：base + e5best，paired gold-vs-wrong | 35 min |
| S3 | 记忆上限：100 条 × 40 epoch + 生成 exact-match | 50 min |
| S4 | 诚实重训：train80 3 epoch（最终配方） | 4.0 h |
| S5 | 新 adapter 全指标：PPL + NLL + 判别力 + 生成 | 40 min |
| S6 | 在位 adapter 生成准确率（base/e5best × holdout/ood） | 45 min |
| S3b | 打乱答案训练 1 epoch（训练侧内容盲性证据） | 80 min |

合计 ≈ 8.5 h（23:00 → 07:30）。S1→S2b 是最重要的 2 小时：即使 S4 崩了，
"loss 是否只是格式"与"谁在读题"这两个问题也已经答完。

## 4. 若 S3 显示"背不下来"

则瓶颈在容量/优化，下一步是 rank 8→32 + `--lora-targets` 全量 + lr 曲线，
而不是加数据。若 S3 显示"背得下来"，瓶颈是数据量与答案边际，
下一步是**用已验证的生成器造 5-10 万条**（`night1210/gen_ood.py --set indist --n 20000`）
并考虑答案去重/加权，而不是继续调优化器。

## 5. 语料生成器（本轮新资产）

`night1210/corpus_model.py`：三族精确解析器 + 格式化器 + 求解器，
在全部 3501 条语料上**逐字节往返一致**（grid BFS 次序 UDLR，1833/1833 全对）。
因此 `gen_ood.py` 生成的题面与语料同分布、答案由构造保证正确，
可用于：真 held-out 生成、OOD 探针、以及（若 S3 判定为数据瓶颈）大规模扩充训练集。

## 6. 产物

- `night1210/{train80,holdout20,indist,ood}.txt`（记录级切分，prompt 重叠 0）
- `night1210/{nll_*,nllp_*,disc_*,gen_*,score_*,ppl_*}` 全部原始数据 + 汇总
- `out_n1210_train80.gguf(.best)` + `.meta`
- `NIGHT-REPORT-1210.md`
