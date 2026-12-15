# 交接：SFT 质量线（Qwen3.5-0.8B LoRA on Vulkan / 780M）

> 写于 2026-12-11 23:0x。给接手的 Agent：这份文档**自足**，读完即可复现、验证、继续。
> 项目根：`C:\MyData\Development\ZCode\gdn-backward-spike`
> 训练栈 fork：`C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp`（build-vk = Vulkan，build-cpu = CPU）
> 配套文档：`NIGHT-REPORT-1210.md`（全部数据，脚本生成）、`docs/SFT-ROUND-RESULTS-2026-12-11.md`（定案）、
> `docs/TASK-LEDGER.md`（总账）、`docs/ARTIFACT-MANAGEMENT.md`（产物归属与 md5）、
> `HANDOFF-real-model-run.md`（性能/验证方法，含"Vulkan 早期慢 17–35%"整节）

---

## 0. 一页速览

**原始目标**：手写 ggml 反向算子，让 Qwen3.5-0.8B 的 SFT 训练跑在 AMD 780M 核显（Vulkan）上。

**已封账（可交付）**
1. 融合 GDN 反向 `GATED_DELTA_NET_BACK` + `SSM_CONV_BACK`：梯度闸门 23110/23110、23080/23080，直接探针 ~1e-5。
2. "Vulkan 算子算错导致学不进去"——**逻辑上已关闭**，三条独立证据（§2）。
3. 整图 CPU↔VK 梯度对照（项目首次）：前向 0.007% 一致；反向逐层放大到 99.99%，但这是求和顺序/舍入被 SSM 递推放大（×1.39/层），**不是算子写错**；CPU 全 f32 同样学不会（0.394、1/36）⇒ 偏差不是能力天花板。Vulkan 早期比 CPU 慢 17–35% 的解释见 §2.3。

**未封账（这次交接的核心）**
4. 训练 loss 与评测口径不可比：**训练侧 CE 与 teacher-forced NLL 差约 2×**（7.0 vs 13.8 nats/条），**未对平**。在它之前，任何"绝对 NLL"结论都不可信。
5. 训练/评测 **token 流不一致**（已定位、已量化、已试修）：`finetune.cpp` 的 `common_tokenize(..., true)` 第 4 参 `parse_special` 默认 **false**，语料里的 `<|im_start|>/<|im_end|>` 在训练里是 6 个字面碎片，在服务里是 1 个控制 token。修正后重训同配方：**仍然 0/30 记忆**，答案 NLL 3.44（base 6.61）。
6. 能力天花板的最新口径：**条件路由（输入→答案的寻址）学不会**。不是算子、不是后端精度、不是秩、不是答案长度、不是数据量/epoch、不是题面稀释。**但"路由"这个词是推断**，直接观测到的只有"生成塌成常数 + 答案 NLL 只降不到一半"。

---

## 1. 30 秒上手自检（不改任何东西）

```bash
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"

# 1) 报告是否可再生成（所有数字来自结果文件，不是手抄）
python -I night1210/make_report.py            # 写 NIGHT-REPORT-1210.md

# 2) 源码是否干净（两处临时补丁都应已还原）
cmp -s /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/common/common.cpp \
       recover/common.cpp.before-datasetdbg && echo "common.cpp clean"
cmp -s /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/examples/training/finetune.cpp \
       recover/finetune.cpp.before-parse-special && echo "finetune.cpp clean"

# 3) GPU 是否空闲（同一 iGPU 跑两个 llama 进程会双双冻结）
ps -W 2>/dev/null | grep -E "llama-(finetune|server|perplexity)" || echo idle
```

---

## 2. 已封账的证据链（不要重跑）

### 2.1 融合反向算子
- `GATED_DELTA_NET_BACK` 打包六梯度 `[dq|dk|dv|dg|dbeta|dstate]`；Vulkan 拆两 op（BACK_STATES scratch + BACK）。
- 梯度闸门：23110/23110（30 个 per-input 掩码，grad_eps 1e-3、5 点、MAA 5e-2）；`SSM_CONV_BACK` 23080/23080。
- 直接探针 `tools/gdn_back_probe.cpp` ~1e-5；Vulkan 侧 FD ≤ 1.4e-4 且与 CPU 解析逐位同。
- e2e：`LLAMA_TRAIN_FUSED_GDN=1` 的 loss 与 chunked **逐位相同**。

### 2.2 "不是 Vulkan 算子"的三条证据
1. **CPU 不碰这些算子，也一样失败**：CPU 全 f32、同配方 → loss 0.394 平台、记忆 **1/36**（VK 是 0/36）。
2. **同一套 Vulkan 算子能学会地板任务**：索引 prompt + 恒定答案 "OK" → **0.039**、训练 acc 98.8%（全程 Vulkan）。
3. **偏差是数值差不是逻辑错**：整图 372 个 LoRA 梯度 dump，前向 0.007%；反向 blk.23 **0.04%** → blk.0 **99.99%**，每层约 **×1.39**，集中在 `attn_qkv / ssm_beta / ssm_alpha`；63 步轨迹分叉 0.02% → **14.9%** 且饱和（每 4 步 87×→2.65×→1.07×）。
   显式嫌疑已排除：关 coopmat 1.5%、关幂次缩放 1.8%、换 f32 权重 0%。

### 2.3 为什么 VK 早期慢 17–35%
四角对照（step 63）：CPU-f32 **1.1971** < CPU-f16 1.3072 < VK-f16 1.5351 = VK-f32 1.5351。
VK 对权重存储精度**完全免疫**（f16/f32 逐位同）；CPU 敏感（差 8.4%）。
判决：归约顺序差异 + 病态反向放大，**不是 bug**；要逐位一致只能匹配归约顺序或上 f64，对能力无影响，**不建议做**。
完整版见 `HANDOFF-real-model-run.md` 末尾"2026-12-11 补充"。

---

## 3. SFT 质量线：已测过的全部格子

### 3.1 口径（重要，别混用）
- **loss 是格式指标**：同 prompt 同格式、只轮换答案内容，loss 只差 **0.26%**。
- 进度条 `loss=` 是 **epoch 累计均值**，`data=N/den` 的 den 每 epoch 重置。
- **唯一可信的硬指标**：生成 exact-match（严格字符串相等）+ **"永远输出同一常数"的基线** + teacher-forced 答案 NLL（`eval_nll.py`，GBNF 强制）。
  ⚠️ NLL 目前**只在同一侧（同为服务端 / 同为训练端）内可比**：训练 CE 与服务端 NLL 差 2×，未对平（§4.1）。

### 3.2 配对 rank（同 lr 1e-5、关回滚、各 4 ep）
| epoch | rank8 | rank32 | rank64 |
|---|---|---|---|
| 1 | 1.4314 | 1.1816 (−17.5%) | 1.0731 (−25.0%) |
| 2 | 1.0649 | 0.7985 | **1.3600（已失稳）** |
| 3 | 0.8493 | **4.6309** | 2.7522 |
| 4 | 0.7480 | **7.1413** | 2.7174 |

⇒ **秩 = 步长旋钮**（ΔW 尺度 ∝ rank × lr）。高秩必须配按比例更小的 lr，否则只是把发散点提前。

### 3.3 rank32 + lr 3e-6（全守卫，12 ep）
`1.4245 1.0029 0.7725 0.6293 0.5595 0.5217 0.5586 0.5190 0.5534 0.5279 0.5812 0.5362`
- 到达 0.56：**ep5**（rank8 需 ep12，2.4×）；平台均值 **0.5426** vs rank8 **0.5620**（同高）
- 生成 exact-match **1/36**
⇒ 秩买速度，不买容量。

### 3.4 长度/多样性分解（rank8、lr 1e-5、8 ep、100 条）
| 语料 | prompt | 答案 | 8ep 末 loss | 最高频输出 | exact | 常数基线期望 |
|---|---|---|---|---|---|---|
| digit | 索引「题N」 | 100 条任意 3 位数（000–099 置换） | 0.2131 | `054` 27/30 | **0/30** | 0 |
| prog100 | 真题面 | 程序轨迹（25 个不同值） | 0.6291 | `{"value": -1}` 22/30 | 3/30 | **4** |
| grid100 | 真题面 | 网格导航（~25 token） | 0.5597 | 退化移动序列 | **0/30** | 0 |

⇒ 三臂**全部塌成常数**，且 exact 都没超过常数基线（prog 的 3/30 是众数巧合）。
⇒ 长度不是墙（digit 3 字符与地板 2 字符同条件，地板能背）；条目数/多样性也不是简单标量（prog 只有 25 个值照样塌）。

### 3.5 排除矩阵（九项）
后端/算子精度 ✗（CPU f32 1/36）；秩 ✗（三格闭合，速度非容量）；增益幅度 ✗；回滚守卫 ✗（去掉必退化，是承重墙）；
数据量/epoch ✗（100 条 ×40 ep，ep17→40 零改善）；题面稀释 ✗（答案占比 27.7%→95%，地板只 0.394→0.326）；
答案长度 ✗；只抬封顶 ✗；**pipeline 可学性 ✅**（恒定答案 0.039 / 98.8%）。

---

## 4. ★ 当前真正的未解问题（从这里开始）

### 4.1 训练侧与评测侧的数字对不平（2×）

| 量 | 值 | 出处 |
|---|---|---|
| 训练 CE（digit，修正 tokenizer，8 ep 末） | 0.4388 | `night1210/digit_ps.log` |
| 由它反推的每记录答案预算 | 0.4388 × 15.9 ≈ **7.0 nats** | 15.9 token/条 |
| teacher-forced 答案 NLL（同适配器） | 3.44/token × `n_tok` | `night1210/nll_digit_ps.jsonl` |
| 若 n_tok=4 → | **13.8 nats** | 与 7.0 差 **2×** |
| 若 n_tok=3 → | 10.3 nats | 仍差 1.5× |

**要查的两件事（按顺序）**
1. `eval_nll.py` 的 `n_tok`：对 `060` 单独 tokenize 是 **3** 个 token（`night1210/eval_nll.py:forced_nll` 统计的是服务端返回的 `completion_probabilities` 条数），但实测 row 里 `n_tok=4`。**先解释这个 4**：打印每条 forced token 的 text，确认是否夹了空 token / 前导 token。这会单独把 13.8 改成 10.3。
2. **LoRA 施加系数两侧是否一致**：
   - 服务端：`src/llama-adapter.cpp:712` → `scale = 1.0f/sqrtf((float) a->ne[0])`
   - 训练侧：在 `src/llama-graph.cpp` / `ggml-opt` 的 LoRA 反传路径里找同一系数
   - 经验对照（已做一半）：用 `GGML_FT_APPLY_LORA=<adapter>` + `-lr 1e-9 --epochs 1` 在**训练路径**里测同一适配器 → 0.20586（字面流），与该 run 训练末值 0.2131 吻合 ⇒ **文件→训练路径是自洽的**；差异只可能在**服务端的施加方式**。
   - 若确认服务端欠施加，则**所有生成类评测都偏悲观**，需要按比例修正后重跑 §3.4。

### 4.2 训练/评测 token 流不一致（已发现，未定案）

`examples/training/finetune.cpp:262`
```cpp
common_tokenize(ctx, params.prompt, true);          // 第 4 参 parse_special 默认 false
```
⇒ `<|im_start|>` / `<|im_end|>` 被切成字面碎片。同一 6890 字节 digit 语料：

| | token 数 | 每条 | `<|im_start|>` | 窗口数 |
|---|---|---|---|---|
| 训练 | **3589** | 35.9 | 6 个碎片 | 26 |
| 服务 | **1589** | 15.9 | 1 个控制 token | 10 |

**已做的对照**（同配方只改 tokenizer）：loss 0.7108→**0.4388**、exact **仍 0/30**、NLL 3.44（base 6.61）。
⇒ bug 真实且影响评测可比性，但**不改变"记不住"的结论**。
副产品解释：`grid100` 生成 `stop=limit`（跑满 160 token）＝训练里从未出现终止符 248046。

**待你决定**：是否把 `parse_special=true` 变成默认（补丁 `night1210/_patch_parse_special.py on|off`，一键、字节级、不碰行尾）。它会改变**所有**训练行为，所以先想清楚再动。

---

## 5. 资产地图

### 5.1 脚本（全部可复现）
| 脚本 | 用途 |
|---|---|
| `night1210/corpus_model.py` | 三族语料的解析/格式化/求解；**3501/3501 逐字节往返一致**，grid BFS 1833/1833 复现 |
| `night1210/build_splits.py` | 记录对齐切分 train80/holdout20（无 prompt 重叠、无字节重叠） |
| `night1210/gen_ood.py` | indist/ood 集（答案经独立求解器验证） |
| `night1210/make_decomp_corpora.py` | digit / prog100 / grid100（定种子 20261211） |
| `night1210/eval_gen.py` | 贪心生成（llama-server `/completion`，stop=`<|im_end|>`） |
| `night1210/score_exact.py` | 严格字符串相等（记忆判据） |
| `night1210/score_gen.py` | 语义评分（grid 取最后 `[UDLR]{2,}`；prog 取最后 `{"value": N}`；cont 重放 ops） |
| `night1210/eval_nll.py` | GBNF 强制 teacher-forced 答案 NLL（**注意**：logprob 是 grammar 掩码前的原始 softmax） |
| `night1210/eval_disc.py` | K 选 1 判别力 + prompt-swap gap |
| `night1210/compare_grad.py` | 解析两份 GRAD_DUMP，按层/模块汇总相对偏差 |
| `night1210/make_report.py` | 生成 `NIGHT-REPORT-1210.md`（§3e 配对段、§3i 分解段、§3j tokenizer 审计都是脚本算的） |
| `night1210/srvlib.sh` | server 生命周期（`srv_start <adapter|""> <log>` / `srv_kill`，按 WINPID 杀） |
| `night1210/run_s3i_chain.sh` | 本轮 5 段串行链（含 GPU 互斥检查） |
| `night1210/_patch_parse_special.py` / `_patch_dsdbg.py` | 字节级补丁开关（保住 CRLF） |

### 5.2 语料 / 证据适配器（md5 见 `docs/ARTIFACT-MANAGEMENT.md`）
- 语料：`train80 / holdout20 / indist / ood / memo100 / memo100_idx / memo100_floor / memo100_{digit,prog100,grid100}`
- 证据 adapter：`out_e5_revert_ema.best`、`out_shuffle_d7.best`、`out_shuffle_d.best`、`out_n1210_memo_prod.best`、
  `out_n1210_cpu_memo.best`、`out_n1210_memo_idx.best`、`out_n1210_memo_r32.best`、
  **新增** `out_n1210_{r32slow,digit,prog100,grid100}.gguf`、`out_n1210_digit_ps.gguf`
- ⚠️ S3i 链**没有开** `GGML_FT_BEST_CKPT`，所以这批的**终态 adapter 就是证据**，不是 `.best`
- `out_n1210_rank64.gguf`（201 MB）是发散终态，**不是证据**（证据是 `rank64.log` 的四条曲线）

### 5.3 标准命令模板
训练（Vulkan）：
```bash
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
GGML_OPT_SHUFFLE=1 GGML_OPT_SANITIZE_GRAD=1 GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_B_RENORM_MAX=0.014 GGML_OPT_A_RENORM_MAX=0.05 GGML_OPT_B_RENORM_EVERY=10 \
GGML_OPT_DW_RENORM_MAX=1.6 GGML_OPT_DW_EVERY=10 \
GGML_OPT_REVERT_TOL=0.10 GGML_OPT_REVERT_PATIENCE=3 GGML_OPT_REVERT_EVERY=10 \
$L -m qwen35-08b-f16.gguf -f night1210/<corpus>.txt -c 256 -b 256 -ub 256 \
   --epochs N --val-split 0 -lr 1e-5 -t 8 -ngl 99 --lora-r 8 -o out_<tag>.gguf
```
评测：
```bash
export PORT=18099; . night1210/srvlib.sh
srv_start out_<tag>.gguf night1210/srv_<tag>.log
python -I night1210/eval_gen.py  --corpus night1210/<corpus>.txt --out night1210/gen_<tag>.jsonl --per-family 30 --n-predict 160
python -I night1210/score_exact.py --jsonl night1210/gen_<tag>.jsonl --out night1210/score_<tag>.json
srv_kill
```

---

## 6. 陷阱清单（每条都真实踩过）

1. **`common_tokenize` 默认 `parse_special=false`**：训练与 server 不同 token 流（§4.2）。
2. **`llama-perplexity` 与 finetune loss 不是同一把尺**：memo100 1.180 vs 1.722；digit 0.146 vs 0.536。**跨工具不许直接对账**。
3. **进度条 loss 是 epoch 累计均值**，`den` 每 epoch 重置；按 `data=N` 建字典会跨 epoch 撞键（犯过两次，出过假结论）。
4. **`GGML_OPT_SHUFFLE=1` 的置换种子不落盘** → 无法从日志定位"第 N 个窗口"。要做窗口级对照就 `-lr 1e-9 --epochs 1` 且关 shuffle。
5. **进度条 `acc=nan`** 是既有显示问题（五个 run 全是），判读只看 loss 与外部评测。
6. **同一 iGPU 跑两个 `llama-finetune` 会双双冻结**（实测同时停在 iter 72）→ 脚本开头必须互斥检查。
7. **机器休眠静默杀死 detached 训练**（夜链 01:29:06 被杀，日志无报错）。
8. **杀进程只能按 WINPID**（`ps -W` 查），`taskkill //IM` 会误杀兄弟进程；脱离会话用 `powershell Start-Process -WindowStyle Hidden`。
9. **`taskkill` 后 `grep -c` 返回 1** 会打断 `&&` 链。
10. **heredoc 里的 `\\n`/`\\r` 会被展开成真换行**（本仓库已踩 4 次，会写坏 C 字符串/python 脚本）→ 生成代码用 Write 工具或 `chr(10)/chr(13)`。
11. **文本模式写文件会把 CRLF 变 LF**（曾造成 ggml.c 18204 行 diff）→ 改源码用**字节级**补丁脚本（本仓库 `_patch_*.py` 是模板）。
12. **`llama-perplexity` 结果会误导**：在随机 3 位数语料上 PPL 只有 1.24，说明它的统计口径与训练 CE 不同，不能当"真值"。
13. **GBNF 的 logprobs 是掩码前的原始 softmax**（用垃圾字符串验证过），所以 `eval_nll` 的数字是模型的真实条件概率，不是"语法约束后的"。
14. **server `/completion` 的 logprobs 字段**：`completion_probabilities[].prob` 可能为 None；用 `n_probs` + `logprob` 字段（`eval_nll.py` 里的写法）。
15. **本工作区禁止 `git checkout/restore/reset --hard`**：改源码前备份到 `recover/`，撤销只用逆向补丁。
16. **不要跑全量 `ninja -C build-vk`**，只建具体 target（`ninja -C build-vk llama-finetune`），并先确认没有进程占用二进制。
17. **GPU 0x119 `VIDEO_SCHEDULER_INTERNAL_ERROR`**：长跑/满载有风险；出现驱动重置就停手报告。

---

## 7. 下一步：假设排序与实验设计

### P0（阻塞项，先做，不做完别引用绝对 NLL）
**H1: 训练 CE 与服务端 teacher-forced CE 差 2×。**
- H1a：`eval_nll` 的 `n_tok` 多算了 token（3 vs 4）。
  实验：改 10 行打印每条 forced token 的 `token` 文本与 `logprob`，对一个答案逐 token 看。
  判据：若真为 3 tokens，则 13.8 → 10.3，剩余 1.5× 归 H1b。
- H1b：服务端 LoRA 施加系数与训练侧不一致。
  实验：找训练侧系数（`grep -n "sqrt" src/llama-graph.cpp src/llama-model.cpp ggml/src/ggml-opt.cpp`），与 `llama-adapter.cpp:712` 对比；
  再做一个"大 ΔW"适配器（lr 1e-3 训 10 步）分别用训练路径（`GGML_FT_APPLY_LORA` + lr 0）和 server 测同一段文本，比降幅比例。
  判据：两侧降幅比例一致 ⇒ H1b 否；服务端降幅明显小 ⇒ 所有生成评测需按比例修正并重跑。

### P1（成本低、决定后续全部解释）
**H2: parse_special 修复后，"记不住"是否仍然成立。**
- 已有 digit 一格（8 ep，0/30）。建议补 prog100、grid100、memo100 各一格（8 ep，合计 ~20 min）。
- 判据：三格仍 0/30 且答案 NLL 降幅 < 50% ⇒ 结论稳；任一格转正 ⇒ §3 全部需要重做。

### P2（真正的科学问题）
**H3: 墙是"路由"而不是容量。** 用**容量阶梯**取代二维 rank 网格，判据必须双过：
- 记录数 n ∈ {2, 5, 10, 30, 100}，答案取短（3 位数）且互异；
- 必须同时满足：① exact-match **> 常数基线**；② teacher-forced 答案 NLL **显著低于 base**。
- **n=2 是 pipeline 的金丝雀**：n=2 都学不会 ⇒ 不是容量/路由之争，是目标/优化/施加层面的问题（回到 P0）。
- 若 n=2、5 会而 n=10 崩 ⇒ 找到塌缩点，再谈"路由容量"。

**H4: 给路由提供结构（如果 H3 显示纯查表失败）。**
三类，按性价比：
1. 任务本身有可计算结构（程序执行/算术），而不是任意索引查表——看 exact 是否随 n 平滑下降；
2. 过程监督（监督中间量）而不是只监督答案；
3. 换适配器形式（全参 / 更小基座 / 大 rank + 按秩缩放的 lr），验证"是否 LoRA 的瓶颈"。

### P3（可选，别先做）
- answer-only loss masking：只改权重、不提供路由信息，且上界已知（索引 95% 答案占比只值 0.07）。**低预期**。
- 追平 CPU 的归约顺序 / 上 f64：对能力无影响。**不做**。
- 在 memo100 上跑 >1 epoch 长跑"再确认"：40 epoch 已证 ep17→40 零改善。**不做**。

---

## 8. 判据纪律（交付前必读）

1. 生成 **exact-match 必须与"永远输出同一常数"的基线并列**（prog100 的 3/30 就是被这个基线识破的）。
2. loss/PPL 只作格式拟合旁证；**不要用 loss 判能力**（同 prompt 换答案只差 0.26%）。
3. 报数时同时给：语料 md5、adapter md5、epoch 数、lr、rank、是否开回滚、token 数/窗口数。
4. 任何跨工具/跨 token 流的数字相减，先证明刻度一致。

---

## 9. 产物清理（已标注，未执行）

见 `docs/ARTIFACT-MANAGEMENT.md`：
- 第一档立即可回收 **3.54 GB**（临时 f32 基座、探针 adapter、非 best 副本、零更新评测产物）
- 另：`out_n1210_rank64.gguf` 201 MB（发散终态）、`out_n1210_probe_*.gguf` 101 MB（一次性探针）
- **不要删**：`qwen35-08b-f16.gguf`、证据 adapter（md5 表）、`night1210/*`、`recover/*`、文档

---

## 10. 回传约定（找到更好方法后怎么交回）

若你在这条线上得到**可复现的正面结果**（例如 n=2/5/10 的容量阶梯出现明确塌缩点，或换目标函数后 exact 显著超过常数基线），回传时请带这五样：

1. **命令**：完整训练 + 评测命令行（含全部 env 与 `-c/-b/-ub/-lr/--lora-r`）。
2. **原料**：语料生成器 + 语料 md5；adapter md5；对应的 log/jsonl/score 文件路径。
3. **三件套数字**：exact-match（含常数基线）、teacher-forced 答案 NLL（含 base）、`n_tok` 与 token/窗口数。
4. **判据**：明确写出"通过了 §8 的哪两条判据"，以及**没有**通过的部分。
5. **对既有结论的影响**：逐条说明 §2/§3/§4 哪条被推翻、哪条保留。

同时请更新 `docs/TASK-LEDGER.md`（已完成项写结论、搁置项写理由与重启条件）与 `docs/ARTIFACT-MANAGEMENT.md`（新产物归属 + md5），
并在 `NIGHT-REPORT-1210.md` 的生成脚本 `night1210/make_report.py` 里加对应小节——**数字必须由脚本从结果文件算出，不要手抄**。

## 11. 关键文件索引
```
gdn-backward-spike/
├── NIGHT-REPORT-1210.md            # 全部实测数据（脚本生成）
├── HANDOFF-SFT-QUALITY.md          # 本文件
├── HANDOFF-real-model-run.md       # 性能/验证方法（含 VK 慢 17–35% 整节）
├── docs/
│   ├── SFT-ROUND-RESULTS-2026-12-11.md   # 本轮定案
│   ├── TASK-LEDGER.md                    # 总账（进行中/待办/已搁置/已完成/环境事实）
│   └── ARTIFACT-MANAGEMENT.md            # 产物归属、md5 审计、删除命令
├── night1210/                      # 语料 + 全部评测/训练脚本 + 本轮日志
└── recover/                        # 源码回滚备份（含两处临时补丁的 before 版本）
```
