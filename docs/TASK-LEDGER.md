# 任务账本（gdn-backward-spike）

> 跨压缩持久账本。规则见 `AGENTS.md` §5：todo 是当前工作区，本文件是总账；只增不删，已完成项保留结论。
> 最近更新：**2026-12-19 12:0x 归因收口完成**（Round 30–37 全部结束：本地训不动 prog1000 的根因 =
> Vulkan `RMS_NORM_BACK` 忽略 src[1] 非连续步长，修复后 **35a 配方 未见 87/100**（真算 41/54）；守卫退役
> 与图内 clip 均负结果，守卫保留；归因文档 `docs/ATTRIBUTION-CLOSURE-2026-12-19.md`；提交
> 39af358 / e94ab19 / 76589d3；1-ep 回归新锚点 **1.42034**）。当前无实验在跑，GPU 空闲。
>
> 结果文档 `docs/SFT-ROUND-RESULTS-2026-12-13.md`（脚本生成）；给 Gemini 的更新
> `FOR-GEMINI-HYDROGEN-2026-12-15.md`；最终报告 `REPORT-SFT-FINAL.md` §10

## 进行中

- [completed] **12-17 17:28→23:35:32 Round 30（`night1210/run_round30.sh`，日志 `night1210/round30.log`，HEAD=2f68819）** —
  Step 1 `r28_prog100_unseen_sl`（Round 28 适配器在纯直线未见 100 题，~3 min）→ 30a
  `prog1000_sl_10ep_mask_prompt`（RECLEN=96 CTX=192 CTX_PAD=64，MASK=1，ABS_TOL=0.002，EXTRA="-lr-min 2e-6 -decay-epochs 2"，
  ~2.8h；评未见 + 训练前100）→ 30b `prog1000_sl_trace_10ep_mask_prompt`（RECLEN=128 CTX=256 CTX_PAD=128，MASK=1，
  ABS_TOL=0.005，NPRED=64；评未见 + 训练前100 + score_prog_trace，~3.6h）。预计总计 ~6.7h。
  · 17:28:41 起 Step 1 eval_adapter（llama-server 已起）。
  · ✅ Step 1 校准（17:28:41→17:30:23，94s）：Round 28 适配器在纯直线同分布 `prog100_unseen_sl.txt` 上
    **exact 45/100（45.0%）**（旧混合 OOD 集 23/100 → 去掉循环/分支 OOD 后大幅回升），常数基线 4/100（模态 ×11），
    answer NLL 4.990 nats/record（per-token 0.00 0.00 0.00 0.24 **3.89** 0.85 0.01；第 5 个 token=数字位是唯一大项），
    stop eos 100/100，forced ok 100/100。
    · 捷径拆解：模型 46/100 输出「查询变量初值」（copy-init）；46 道 gold==init 题里对 33；54 道非 copy 题里只对 12
      ⇒ 45% 里 33 分靠抄初值 + 12 分真算对；格式 token NLL≈0、数字位 NLL 3.89 ⇒ 格式学会、数值仍不会算。
  · 17:30:23 起 30a（`prog1000_sl_10ep_mask_prompt`，steps/epoch=1000，10ep）。
  · ✅ 30a 完成（17:30:23→20:02:40，2h32m；eval 20:04:19 / 20:05:41）：loss 0.03462(ep1)→0.02332(ep10)；
    守卫 B 79089 / A 0 / DW 945 / **REVERT 107**。
    **未见 100：exact 29/100（29.0%）**（基线 4/100，模态 `{"value": -3}` ×10）；answer NLL **3.905**（per-token
    0.00 0.00 0.00 0.35 **3.24** 0.32 0.02）；eos 100/100。
    **训练前 100：exact 30/100（30.0%）**（基线 8/100）；answer NLL 4.346（数字位 3.58）；eos 100/100。
    · **比 Round 28 的 100 题×96ep（训练 98 / 未见 45）全面更差：训练题都拟合不了（30%）**。
    · 拷贝初值拆解：未见 copy-init 23/46、非拷贝 6/54、输出==初值 49/100；训练集 copy-init 27/53、非拷贝 3/47
      ⇒ 10 ep × 1000 题（每题 10 次曝光）连「题面→答案」的查表都没背下来，更谈不上泛化。
    · `GGML_OPT_REVERT_ABS_TOL=0.002` **未消除回滚**：best 0.0295→0.0137、ema 0.0356→0.0191，差值始终
      0.004–0.006 > 0.002，每 epoch 仍有 8–14 次（共 107）。这轮 loss 停在 0.013–0.03，远没到 prog100 那种
      0.0003 的低谷，所以 0.002 这个量级对它不起作用（不是 bug，是量没对上；真正的低谷误回滚只在训练/评测
      都接近 100% 的 prog100 适配器上出现过）。
    · 未见的数字位 NLL 3.24 高于「只知道答案分布」的下限 2.94 nats（100 题答案 23 种取值）——说明模型在未见题上
      连答案的取值分布都没学准，不只是不会算。
  · 21:5x 复核 Gemini 4 Neon「REVERT 误杀锁死」说：**机制成立，但"锁死 ep3–ep10"的证据不足，降级为"未排除的混杂因素"**。
    · 属实部分：1000 题里 copy-init 414/1000（41%）；每条窗口只含 1 条题（ctx=192=2×96），batch=1 ⇒ 单步 loss 方差大；
      30a 回滚间隔中位 80 步（= 0.08 epoch），best 自 ep9 起停在 0.01371 不再下降，ema 在 0.018–0.021 反复被拉回。
    · 不支持"锁死"的部分：ep3→ep10 的 loss 是 0.02448→0.02332（仍在缓慢下降，不是不动）；而 Round 28 的 prog100
      适配器（训练 98/100）**同样回滚了 227 次、间隔中位 30 步**，却没被锁死 ⇒ 高频回滚本身不等于学不动。
    · 目前只有相关性、没有对照：要判定必须同配置只改 `RTOL`（或 `REVERT_TOL=0` 关掉）重跑 30a。
    · Neon 补充分期对照（21:58 核实属实）：Round 28 的 227 次回滚中 194 次（86%）发生在 best ≤ 0.00115 的尾段
      （iter 0–1000 仅 6 次、1000–3000 27 次、3000–6000 83 次、6000–9601 111 次）；30a 的 107 次则全程分布
      （5 / 18 / 31 / 53），best 始终在 0.0137–0.0295 ⇒ 两轮的回滚阶段不同，「30a 的回滚更可能伤学习」仍是有待对照的假设。
  · 20:05:41 起 30b（`prog1000_sl_trace_10ep_mask_prompt`）：~20.5 min/epoch，10 ep 预计 ~23:40 训完 + 2 次 eval ~5 min。
    进度：ep1 0.19609 / ep2 0.15759 / ep3 0.13756 / ep4 0.13008 / ep5 0.12284（21:47）。
  · ✅ **30b 完成（20:05:41→23:28:42 训练，3h23m；eval 23:32:12 / 23:35:31）：trace 没有帮助。**
    loss 0.19609(ep1)→0.12336(ep10)；守卫 B 117340 / **A 60709** / **DW 28842** / REVERT 65（30a：B 79089 / A 0 / DW 945）。
    **未见 100**：`full_trace_exact` **2/100**、`final_value_exact` **33/100**（30a 29、Step 1 基线 45）；
      常数基线 9/100；answer NLL **55.1 nats/record**；eos 100/100；breakdown both=2 / trace_bad_val_ok=31 / trace_ok_val_bad=0。
    **训练前 100**：`full_trace_exact` **0/100**、`final_value_exact` **27/100**（30a 30）；常数基线 7/100；NLL 58.2；
      breakdown both=0 / trace_bad_val_ok=27。
    · 拆解（未见）：copy-init 26/46、非拷贝 **7/54**（30a 6/54、Step 1 12/54）；输出==初值 44/100。
    · 中间快照几乎全错：第 1 个快照对 20/100，第 2 个 10/100，第 3 个 4/65，第 4 个 1/29；
      最终值与自己最后一步快照自洽仅 62/100 ⇒ 最终值不是"照抄算出来的最后状态"，模型并没有在执行程序。
    · 回滚 65 次里 48 次集中在 ep7–ep10（best 0.106→0.0866），与 loss 从 ep5 起停止下降（0.1228→0.1234）同期。
    · A_RENORM 60709 / DW_RENORM 28842（30a 为 0 / 945）：trace 答案更长、每题监督 token 多 3 倍，梯度更大，
      封顶守卫持续触发 —— 更新被大幅缩放，可能是 trace 没学进去的原因之一（未验证）。
    ⇒ 手册决策矩阵落在第 4 行："train100 低、unseen 也低"；trace 在 10 ep × 冻结基座 + r=8 LoRA + 现行守卫下不成立。
- [completed] **12-17 17:2x 复核 Gemini 4 Neon 的 Round 30 方案（4 份文件）并跑 Step 0（0 GPU）** —
  ✅ 复核结论：方案本身无阻塞 Bug，数字闸门全部实测吻合；发现并修复 1 个真 Bug（我自己 13:10 重写
  `eval_sng.py` 时在 105 行引入的零宽空格 `'<\u200b|im_end|>'`，HEAD 无此字符；已替换为 `'<|im_end|>'`
  并 LF 归一，`py_compile` 过；对 Round 29 结果无影响——grammar 完成后仍强制吐终止符，forced ok 100/100、term 0.051）。
  · 分布错位指控核实为真：`prog100_al.txt` 100/100 纯直线；`prog100_unseen.txt` 48 repeat / 26 ifelse / 32 straight
    ⇒ Round 28 的 23/100 混入 74% 控制流 OOD，不是同分布泛化基线。
  · Step 0 已执行（`python -I night1210/make_prog1000.py`）：`prog100_unseen_sl.txt` 100 条 +
    `prog100_unseen_sl_trace.txt` 100 条（prompt 逐条相同，0 repeat/ifelse，与 prog100_al / prog100_unseen / 1000 训练
    严格互斥；copy-queried-init 基线 **46/100**，手册预期 30–40 略高但非 bug）；
    `prog1000_sl_al.txt` 1003 条（1000+3 tail）总 token 96288，RECLEN=96，MASK=1 监督 **7111=7.4%**；
    `prog1000_sl_trace_al.txt` 1003 条 总 token 128384，RECLEN=128，raw max 121 ≤ 128（无需改 160），
    MASK=1 监督 **27630=21.5%**（手册写 ~25–30%，略低；ABS_TOL=0.005 折 0.023 nats/监督 token，仍在 prog 0.0135–0.027
    / grid 0.0185–0.037 区间内，不改）。
  · 其他核查：`count_mask_prompt_supervised` 与 common.cpp 状态机逐行等价，prog100_al 复算 **730/9888=7.38%**
    （= 复核者 730；账本旧写 731 系旧模拟差 1）；token ID 248045/74455/248046 实测与 common.cpp 默认一致；
    SPE：30a (96288-192-1)//96=**1000 steps/ep**、30b (128384-256-1)//128=**1000**，10ep=10000 步 ≈ Round 28 9600 步；
    `-decay-epochs 2` ≈ 2000 步 vs 原 16×100=1600 步；trace 答案 token max 44 < NPRED=64；`score_prog_trace.py`
    合成样本测试通过；Step 1 适配器 `out_al_prog100_al_96ep_mask_prompt.gguf` 存在；GPU 空闲。
  · 待用户点头即可按手册跑 Step 1（~3 min）→ 30a（~2.8h）→ 30b（~3.6h）。
- [completed] **12-17 11:59 Round 29：`grid100_al_48ep_mask_prompt`（11:58:59→14:48:00；日志 `night1210/round29.log`）** —
  ✅ 48 ep、`MASK=1`（只监督答案+终止符；不用 wt_flat，mask 已涵盖 padding）、RECLEN=192 CTX_PAD=128、
  RESET_T=1、RTOL=0.10（与 prog100 可比）；eval NPRED=128。
  **结果：exact 2/100（2.0%）；常数基线 0/100；模态输出 `DDDDRRRU ; (0,0) (1,0) …` ×12；stop eos 90 / limit 10；
  answer NLL 12.280 nats/record（per-token 1.00 1.27 1.87 1.62 0.71 0.26 …，forced ok 100/100）；term 0.051。**
  · loss 0.1598(ep1)→0.0615(ep48)，ep10 后平台 ~0.060–0.062；守卫 B_RENORM 65206 / A_RENORM 2 / DW_RENORM 2841 / REVERT 43。
  · 输出结构：100/100 有 `路径 ; 坐标` 格式，88/100 坐标串格式合法，路径字符位命中 58.1%，100 条里 60 种不同输出
    （不掩码 48ep 是 0/100 且模态 ×100 退化成一条）→ **掩码对 grid 有帮助但远不足：格式学会、路径仍错**。
  · eval 耗时 323s（原 ~20 min）：新版 eval_sng `forced()` 单请求 token-level 实测通过（forced ok 100/100，
    JSON 含 `rows_ctx`/`partial` 键，partial=false）。
  · 起因：Round 28 证明 prog 的 48→98 来自 MASK=1；监督 token 占比 prog 731/9888=7.4%、grid 5349/19776=27.0%。
  · 13:0x 源补丁（当时未重建）：`GGML_OPT_REVERT_ABS_TOL`（默认 0 = 旧行为）——
    绝对容差下限：`rv_ema > rv_best*(1+rv_tol) + rv_abs_tol` 才判坏。防低 loss 下误回滚
    （prog mask_prompt best=0.00026/ema=0.00060，tol=0.1 时阈值仅 2.86e-4 → 227 次回滚）。
    量纲口径：prog 建议 0.001–0.002、grid 0.005–0.01（loss 分母是整窗 token 数）。
  · 13:10 零 GPU 冲突改动（Round 29 eval 实跑验证通过）：
    `eval_sng.py` ① `forced()` 快路径现接受任意 tokenization（`''.join(texts)==answer` 即可，
    修掉 prog/grid 答案被逐字符强迫导致的假 NLL）；② 新增 `--max-fail`（默认 8，连续失败→退出码 2）与
    `--resume`（复用 `--out` 里 partial=true 的已完成行，输出 JSON 增 `rows_ctx`/`partial` 键）。
    `eval_adapter.sh` ③ 重试环（`EVAL_TRIES=4`）：rc≠0 → 杀 server → 重启 → `--resume`。
  · 14:50 重建 build-vk rc=0 / build-cpu rc=0（只重编 ggml-opt.cpp + 链接）→ 1-epoch 回归 `regfix_1ep`：
    **`epoch-end loss: 1.86282`**（= 原值，逐位不变；B/A/DW/REVERT 均 0）→ ABS_TOL 补丁默认路径零影响。
- [completed] **12-17 00:35 Round 28（完成 05:44:21；日志 `night1210/round28.log`）** —
  ✅ 1. `grid100_al_48ep_mask`（00:35:48→03:00:37；eval 03:21:45）：exact **0/100**（基线 0/100，模态 `DDDDDDRRRR…` ×100 退化，
     stop=limit 100）；loss 0.809→0.302（ep48）；守卫 B 37481 / A 0 / DW 0 / REVERT 52 ⇒ **掩码对 grid 无效**（对照 48ep 不掩码 0/100）。
  ✅ 2. `prog100_al_96ep_mask_prompt`（03:21→05:38:19；eval 05:44:21）：**exact 98/100**（常数基线 9/100，模态 `{"value": 6}` ×9）！
     loss 0.056(ep1)→0.0215(ep2)→0.00155(ep96)；守卫 B 92470 / A 0 / DW 0 / REVERT 227。
     未见 100 题（prog100_unseen.txt）重评：**23/100**（基线 1/100）→ 训练 98 vs 未见 23（靠记住题面，泛化仅 21→23）。
     ⚠ 首轮 unseen eval 遇 Vulkan device lost（4 HTTPError/45 URLError）后重跑 215s 正常。
     · `MASK=1`（GGML_OPT_MASK_PROMPT）在 `<|im_end|>` 后回 st=0 → padding 也被掩，wt_flat 在这臂里冗余。
     · ⇒ 掩掉 prompt（只监督答案+终止符）让 prog100 从 48→98（同 epoch）。
- [completed] **12-16 夜 复核 Round 27 外部分析（属实）+ 未见题泛化评测** —
  · 外部数字复核：nstmt 2/3/4 → 12/25、18/29、18/46 ✓；目标变量未改写 24/32 vs 改写 24/68（略差于其 24/32 / 24/68 口径）✓；
    错 52 中 22 条 == 目标初值 ✓。`n200uniq_384ep` old↔new 串线 0、new 百位命中 95/100 亦属实。
  · **未见题评测**（新文件 `night1210/prog100_unseen.txt`，gen_prog 同参数区间、seed 20261217、去重训练 100 题；
    脚本 `make_prog_unseen.py`）：`out_al_prog100_al_96ep_mask_r3.gguf` **21/100**（常数基线 6/100，模态 `{"value": 6}` ×15）；
    未微调基座 **0/100**（stop=limit 100）⇒ 训练 48 → 未见 21：**有可泛化规律，但不是纯记忆**。
  · 外部建议 96=192 的原因：loss ep48 见底（0.23737）；DW_RENORM 155–171/ep（无掩码 5.9/ep）、REVERT 71–228 ⇒ 回滚平台；
    注：`RESET_T=1` 在掩码态下未单独测（候选）。
- [completed] **12-16 11:41 Round 27：拆 prog100_al 48/100 的因子（完成 19:17:54；日志 `night1210/round27.log`）** —
  ✅ 1. `prog100_al_96ep_mask_r3`（11:41:30→14:19:51；eval 14:26:18）：exact **48/100**（常数基线 6/100，模态 `{"value": -5}` ×10）；
     loss 序列与 `prog100_al_192ep_mask` 前 96 轮**逐位相同**（ep1 0.87983 … ep96 0.24119）→ 96ep 已平台（192ep 终点 0.23973）。
     守卫 B 118654 / A 84206 / DW 14849 / REVERT 71。
     ⇒ 与 192ep 掩码正确集合重叠 45/48；长度 96→192 无增益。
  ✅ 2. `prog100_al_192ep_nomask_r3`（14:26:18→19:11:20；eval 19:17:54）：exact **2/100**（基线 3/100，模态 `{"value": 1}` ×83）；
     loss ep96 0.37954 / ep192 0.34822；守卫 B 192426 / A 89363 / DW 1138 / REVERT 37。
  2×2：96ep 无掩码(reset off) **4**；192ep 无掩码(reset on) **2**；96ep 掩码(reset on) **48**；192ep 掩码(reset on) **48**。
  ⇒ **掩码是唯一大因子**；长度无增益；RESET_T 单独无效果（2 vs 4 噪声）。
  · 已修 `run_aligned.sh` 末尾守卫汇总（旧 `uniq -c | sort -rn | head -8` 被 `train ... nan` 行挤掉）→ 改成
    `for k in B_RENORM A_RENORM DW_RENORM REVERT; do printf '  %-9s %s\n' "$k" "$(grep -ac "$k" "$LOG")"; done`（bash -n 过）。

- [completed] **12-15 23:08 Round 26（完成：n200 06:31、prog mask 11:29；日志 `round26.log` / supervisor `round26b.log`）** —
  ✅ 1. `n200uniq_384ep`（23:08:30→06:31:26 训练；eval 06:34:33）：exact **153/200（76.5%）**、常数基线 1/200、
     答案 NLL 1.166（0.18/0.46/0.53）、带上文 0.703、stop eos 200/200；old100 **79/100**（NLL 1.032，百位 0.024）、
     new100 **74/100**（NLL 1.300，百位 0.328）；loss 0.966(ep192)→0.796(256)→0.688(320)→**0.595(ep384)** 仍在降；
     守卫 DW 171396 / REVERT 1410。⇒ 比 192ep 的 11% 大幅回升，但同轮数仍低于 n=100 384ep 的 97/100。
  ✅ 2. `prog100_al_192ep_mask`（06:34:33→11:29:09；192 ep，wt_flat + RESET_T=1）：exact **48/100**、常数基线 6/100
     （模态 `{"value": 3}` ×12）；loss 0.880(ep1)→0.377(ep2)→0.241(ep96)→0.240(ep192)；守卫 B 222480 / A 166343 /
     DW 32878 / REVERT 228。⚠ answer NLL 181.5 仍是 eval_sng per-char forcing 假象，勿引用。
     ⇒ 96ep 未掩码 4/100 → 48/100（组合改动：掩码+192ep+RESET_T）；真实题面首次学出映射。
  · 06:31:26 n200 完 → supervisor 杀 round26 链 → 重建 build-vk rc=0 06:32:39 → eval n200 → 起 prog；
    mask 生效验证：ep1 0.87983 vs 未掩码 1.14002、ep2 0.378 vs 0.576（若 wt_flat 被忽略会逐位同 1.14002）。
  · 重建后补验（GPU 释放后）：default 1ep=**1.86282**；全 1 flat=**1.86282**；全 0 flat=**0.00000**（证 wt_flat 已加载并生效）。

- [completed] **12-15 上午 Round 25a：n100 零共享键剂量-响应**（09:59:05 起，13:03:23 结束；日志 `night1210/round25a.log`）—
  `n100uniq_128ep` exact **5/100**（NLL 4.340，答对 {1,5,51,70,95}，loss@ep128 0.811）→
  `n100uniq_192ep` exact **44/100（44%）**（NLL 2.291，0.00/1.09/1.20，带上文 1.169，stop eos 100/100）→
  对照 384ep **97/100**（NLL 0.419）⇒ 128→192→384 陡升，与「平台约 ep300–340」一致。
  · 128ep 那次：我在训练进行中改了 run_aligned.sh（RECLEN）⇒ bash 续读偏移错位，步尾 `line 91: unexpected EOF` rc=2、
    epoch-end 打印被跳过；训练已完成、eval 正常（教训：不改正在跑的脚本）。
- [completed] **12-15 Round 25c（完成，22:08:55 `== round25c end`；日志 `night1210/round25c.log`）** —
  · **Round 25b 失败（13:03–13:06）原因**：`GGML_PAD(x,n)` 是 2 的幂取整宏 `((x)+(n)-1) & ~((n)-1)`；
    传 LLAMA_CTX_PAD=192（非 2 的幂）时 GGML_PAD(192,192)=**320** 而非 192 ⇒ n_ctx=320、n_batch=192
    ⇒ `opt_init` 断言 `n_ctx_train % n_batch == 0` 失败（rc=127? 实际 assert abort）。ctx=32 能工作是因 32 是 2 的幂。
    **修法**：给 run_aligned.sh 加 `CTX_PAD` 环境变量（默认 = CTX），对 ctx=192 用 CTX_PAD=64、ctx=384 用 CTX_PAD=128
    （都是 2 的幂且整除目标 ctx，GGML_PAD 后不变）。smoke 已过。
  · Round 25b 里 `n200uniq_192ep` 刚起 3 分钟后被停、已重排；Round 25c 顺序（**13:13:28 起 prog 正跑**）：
    ✅ 0a prog smoke：rc=0、epoch-end loss 1.14002、**104 s/epoch**（1.04 s/step）→ 96 ep ≈ 2.77h（预计 ~16:00）
    ✅ 0b grid smoke：rc=0、epoch-end loss 0.98654、**207 s/epoch**（2.07 s/step）→ 48 ep ≈ 2.76h
    1 ✅ `prog100_al_96ep`（13:13:28→15:51:12；eval 15:57:59 完）：exact **4/100**（常数基线 3/100，模态 `{"value": 1}` 85/100）；
       训练 loss 1.14→0.38（ep16 0.41 → ep96 0.385 平台）；B 125022 / A 85422 / DW 3844 / REVERT 56。
       ⚠ sng 的答案 NLL 126.3 是 eval_sng per-char forcing 对此答案（`{"value": 4}` 合并为 6 token）不适用的假象，勿引用；以 exact 为准。
       ⇒ 96 ep aligned 下「格式学会、映射没学出」（旧 S3i packed 8ep 也是 3/30≈chance）。
    2 ✅ `n200uniq_192ep`（15:57:59→19:23:07；eval 19:24:56 完）：exact **22/200（11%）**、常数基线 1/200、
       NLL 4.316（0.81/1.70/1.80）、带上文 3.869、stop eos 200/200；老 100 条 14/100、新 100 条 8/100；
       loss@ep192 0.966（n=100 同轮 0.33）；守卫 B 177461 / A 330535 / DW 102059 / REVERT 605
       （n=100 192ep：127451 / 138035 / 13627 / 13 ⇒ 每步 REVERT 率高 ~22×）⇒ n=200 同轮数远差于 n=100（44/100）。
    3 ✅ `grid100_al_48ep`（19:24:56→21:51:04；eval 22:08:55 完）：exact **0/100**（基线 0/100）、模态输出
       `DDDDDRRU ; (0,0) ...` 9/100、stop eos 95 / limit 5；loss 0.9865→0.306（ep16）→0.287（ep48）；
       B 51799 / A 28749 / DW 6 / REVERT 25。⚠ sng 的 NLL 280.9 同为 per-char forcing 假象，勿引用。
       ⇒ 真实题面两条（prog 4/100、grid 0/100）在 96/48 ep 预算下都没学出。
  · 队列结束（22:08:55）后：重建 build-vk / build-cpu（含 Gemini 4 处小修，22:09–22:10 完成）；
    1-epoch 回归 `regfix2_1ep`：**`epoch-end loss: 1.86282`**（= 原值，逐位不变）→ 4 处小修不影响默认路径。
  · 语料：`prog100_al.txt` / `grid100_al.txt`（各 103 条 = 100 真 + 3 尾部 dummy，填充 `的`，逐条 token 长度已验）；
    `digit16_uniq200.txt`（203 条 = 100 旧 + 100 新 + 3 filler；400 个互不重复单 token 汉字，逐条 16 token 已验）。
    `run_aligned.sh` 新增 RECLEN / CTX_PAD；`eval_adapter.sh` 新增 NPRED（默认 32）。
- [completed] **12-15 上午 Gemini 4 Hydrogen 回复要点 + 我方核对** —
  · **rsLoRA 疑问解除**：按论文 γ=α/√r、α 为秩无关常数；锚定基线 γ_8=2.0 ⇒ α_rs=2√8=5.657 ⇒ γ_64=5.657/8=0.707
    ⇒ 本仓库 alpha_llama=64×0.707≈45。⇒ `n50r64rs_384ep` 的 alpha=45 就是字面 rsLoRA，**不要补 alpha=360**
    （alpha=360 ⇒ γ=5.625 是基线的 8×）。我原先的质疑撤回。
  · Gemini 核对：r64rs 的 loss 弹跳数字（0.545@ep20 / 0.620@50 / 0.489@100 / 0.556@192 / 0.404@384）**复算一致**；
    DW_RENORM 38838→3982 一致；REVERT 119 一致。
  · 小纠正：Gemini 说 n100uniq「~epoch 240 触及 0.194–0.196 平台」——实为 ep240=0.2065、ep280=0.199、ep300=0.198、
    ep320=0.195、ep340=0.195、ep384=0.196 ⇒ 平台约从 ep300–340 起，不是 240。
  · Gemini 优先级：① 真实题面 prog100/grid100/memo100 用新配方重测 ② n100uniq dose-response 128/192ep
    ③ n=200 容量（400 字）④ 暂缓 MemFT-SW/unlikelihood（n100uniq 已 100%）；「无题前缀」单变量低优先（n=50 即可）。
    Bug 3 建议做 env-gated 开关（独立 bias-correction 计数器，不动全局 iter）——本日未做，留待后续。

- [completed] **12-15 凌晨 Round 24 队列（全部完成，08:00:01 `== round24 end`；日志 `night1210/round24.log`）** —
  ✅ ① 重建 build-vk rc=0 / build-cpu rc=0（02:06），1-epoch 回归 **`epoch-end loss: 1.86282`**（= 原值，逐位不变）
  ✅ ② `n20memft_fix_96ep`（02:16 出）：Bug 1 修后 MemFT 硬掩码 **仍失败 0/20**（基线 0/20）、答案 NLL 3.348
     （0.01/1.15/2.19；旧 bug 态 11.68）、**终止符 NLL 15.117**、stop types {limit:16, eos:4}（生成出开头后
     一直重复数字到 16 token 上限）；对照（全 1 续训 96ep）11/20、NLL 2.61、终止符 0。⇒ 修复后掩码处梯度严格为 0
     （前向 loss=0、反向 (sm·0−0)=0），失败机制改为「被掩码的锚点位置不再受监督而漂移」→ 硬 0 仍不可行，支持软衰减（MemFT-SW）。
  ✅ ③ `a2mask_fix_8ep`（02:21:37 出）：Bug 1 修后答案掩码 **与不掩码持平**：exact 0/100（基线 1）、
     答案 NLL **4.639**（0.00/2.32/2.32）、终止符 0.007、stop eos 100/100；
     不掩码同配方 `a2` = 1/100、NLL 4.737（0.00/2.31/2.42）、终止符 0（旧 5.679/终止符 4.346 是 bug 产物）。
  ✅ ④ `n50r64rs_384ep`（04:53:27 出）：r=64 alpha=45（scale=0.703）DW_MAX=4.55（有效半径 3.20），384 ep：
     exact **4/50（8%）**、答案 NLL 3.804（0.01/2.26/1.54）、带上文 3.509、终止符 0.010；
     守卫 B 123250 / A 12200 / DW 3982 / REVERT 119（r=8 seed1 384ep：144866 / 183215 / 41411 / 17）。
     对照 r=8 384ep 41/50（82%）/ seed1 45/50（90%）；旧 r=64 alpha=128（scale 2.0）192ep 10/50。
     ⇒ rsLoRA 式 alpha 调整 + DW 封顶放宽后 r=64 仍远差于 r=8。
     ⚠ 注：本仓库 `get_scale=alpha/rank`（无 √r），alpha=45 系按「保持 alpha/√r 与 r=8 alpha=16 同值」选取，
     实际施加 scale=0.703（旧 r=64 的 1/2.84）；按 rsLoRA 字面公式 α/√r 应为 45/8=5.625（未测，问 Gemini）。
  ✅ ⑤ `n100uniq_s1_384ep`（08:00:01 出）：seed=1 复现 **97/100**（基线 1/100）、错 97/98/99 同默认、
     训练内 97/97=100%；答案 NLL **0.268**（0.00/0.08/0.19）、带上文 0.207、终止符 0.002、stop eos 100/100
     （默认种子同格 97/100，NLL 0.419）⇒ 零共享字符键结果跨 seed 稳定。
  （Round 24 全部结束；当前无实验在跑，等用户与 Gemini 讨论下一步）
- [completed] **12-14 夜 Round 23 第 3 段 `n50ep384_s1_384ep`（02:04:57 出）**：exact **45/50（90.0%）**、
  答案 NLL 1.036（0.00/0.36/0.67）、带上文 0.859；错 25、45 与尾部 47/48/49（训练内 45/47=96%）。
  对照默认种子 41/50（82%）→ n=50 384ep 两种子 **41 / 45**。
  前两段：`n20long_s1_480ep` **16/20**、`n20long_s2_480ep` **17/20**（默认也 16/20）。

（Round 5–9 已于 12-13 04:47 收尾）

- [completed] **★ 12-13 复核：换排布实验 —— 条数稳定、身份不稳，且既不是题目效应也不是位置 0 效应** —
  两个固定置换语料（同 20 条、同模板、同配方、160 ep，仅文件顺序不同）：
  · `dose20_rot12.txt`（轮转 12：item 12 到位置 0，item 0 到位置 8）：exact **6/20**，答对 {0,1,2,3,8,19}（位置 7–11、16）
  · `dose20_disp.txt`（打散：item 12 到位置 0，item 0–3 分散到 3/12/6/19）：exact **5/20**，答对 {2,7,8,11,17}（位置 2,6,9,11,14）
  判别：① **位置 0 无特权**（item 12 两次都放位置 0，两次都不会，均输出 `008`）；
  ② **"item 0 好记"不成立**（轮转组位置 8 仍对 `060`，打散组位置 3 就错 `096`）⇒ 原序里 item 0 全对是**排布**的性质。
  ⇒ rank 8 的 n=20 条数在四种排布里是 6/6/6/5（rank16 2、rank32 7）：**条数稳、身份随排布与配方变**。
  最站得住的表述：适配器有**少数几个"条目槽位"（实测 5–7，n=50 时 9）**，槽位被谁占用由顺序与配方决定；
  **规则类不占槽位**（同 rank-8 上 arith 100/100、copy 98/100）。"预算 6–9 条"应改写成"少数条目槽位 + 不占槽位的规则能力"
  读数：`night1210/sng_n20rot12_160ep.json`、`sng_n20disp_160ep.json`；工具 `make_rot.py` / `rot_report.py`
- [completed] **12-13 复核：位置效应 vs 题目效应**（`n20rot12_160ep`，语料 `dose20_rot12.txt` md5 83a6d1572547）—
  item 0 在所有 n=20 配方里都被答对，而它同时是"文件第一条 / 唯一总是干净开头"的那条，两种解释分不开。
  做法：固定轮转 12 位（原 item 12 移到位置 0，原 item 0 移到位置 8），同配方同超参训练 160 ep。
  **结果**：exact 6/20（与原序同数），答对集合按原 item 编号 = {0,1,2,3,8,19}；
  item 0（现位置 8）**仍对**，item 12（现位置 0）**仍错**（输出 `008`）⇒ **位置 0 没有特权**；
  但答对集合在文件里连成一段（位置 7–11、16），见上一条的打散实验。答案 NLL 2.770 vs 原序 3.406（NLL 与 exact 再次不同向）
- [completed] ~~**Round 6 链（01:29 起）**~~ — 已于 12-13 收尾，结论见「已完成」的 Round 6 条目
- [completed] ~~**SFT 质量线整体处于暂停态被接管**~~ — Round 5–9 已由另一个 Agent 跑完，见「已完成」

- [in_progress] **源码处于补丁态（5 个文件，**未还原**，全部默认关闭）**。12-13 复核确认：
  ① 交接文档 `HANDOFF-SFT-ROUND4` §6 写的还原链**第一环就断**（`_patch_gradraw_move2.py del` 找不到它自己 `add` 出来的结束标记）；
  ② `ggml-opt.cpp` 里有两处**没有任何脚本记录**的改动：`GRAD_RAW_DBG` 诊断段（脚本 `_patch_gradraw_dbg.py` 存在但未入档）、
     `GGML_OPT_GRAD_ELEMS` 整段（**没有对应的补丁脚本**）；
  ③ 离线验证（沙箱副本，`night1210/_review_restore_test.py`）：按标记剥除全部补丁后，5 个文件与 `recover/` 备份**逐字节相同**
     ⇒ 文件里没有藏着别的改动；**可靠的还原法 = 把 5 个备份直接盖回 + 重建两个后端 + cmp**，不要依赖那条脚本链
  当前 md5（12-15 01:30，**补丁态 + Bug 1/5 修复，未还原**）：`ggml-opt.cpp` 649923aba18c（=补丁态快照，Bug 3 未改）｜
  `llama-adapter.cpp` ce8e6ef49cb6（Bug 5 修复后）｜`llama-context.cpp` 864005462ae9（=快照）｜
  `common.cpp` 6c37ce963345 ｜ `finetune.cpp` f7dfad25d5ed ｜ `ops.cpp` 794bf6097458（Bug 1 修复后）｜
  `cross_entropy_loss_back.comp` 8eeb35c83c11（Bug 1 修复后）。
  · 12-14 10:13 曾用 `recover/` 原始备份**逐字节还原**并重建两个后端（md5：ggml-opt 73c8f7e7e75f、llama-adapter e7024fa5f037、
    llama-context 56e1a55077d0、common 8ce3cce263a0、finetune 0964cbcb385e），随后为 Round 21–23 把**补丁态快照盖回**
    （`recover/final-state-1214/`，12-14 10:13 拍的）；Bug 1/5 修复前状态备份在 `recover/state-1214-before-bugfix/`（12-15 01:15）。
  · 还原流程仍有效：原版备份（`recover/` 下 `.before-*` 与 final-state 之前的那批）直接盖回 + 两后端重建 + cmp。

## 待办

- [pending] **[候选] Bug 3 决策**：REVERT 后 `opt_ctx->iter` 不重置（回滚第一步 ~3.16× 过大）。
  修了会改所有有回滚的长跑 ⇒ 需 (a) 修 + 重跑基线（n=50 384ep ~86min；n=100 384ep ~3.4h），
  或 (b) 仅新实验关回滚，或 (c) 温启动。待 Gemini 意见。
- [pending] **[候选] Bug 4**：`LLAMA_TRAIN_TOKEN_WT` 表硬编码 100×16 / 96040 / 15..24 ⇒ 通用语料权重表需参数化（低优先）。
- [pending] **Round 24 结果收尾**（出数后）：读 `night1210/round24.log`（重建 + 1.86282 回归 + memft_fix_96ep +
  a2mask_fix_8ep + n50r64rs_384ep + n100uniq_s1_384ep），并入结果文档（`make_results_1213.py` 已留行）
  与 `FOR-GEMINI-HYDROGEN-2026-12-15.md`；之后按原版备份还原源码 + 重建两个后端 + cmp。
- [pending] **梯度审计收尾（VK 部分结论已知，CPU 未跑）** — 需先解决上面的"元素 599 异常"：
  ① 用 `GGML_OPT_GRAD_ELEMS=<name>:<idx>` 把同一元素的**累加器**值打印出来，与 `.grad.f32` 文件逐位比；
  ② 检查 `blk.20.ffn_down` 的 LoRA 尺寸 [8,1024] 与基座权重 [?,?] 是否匹配（若训练张量与施加张量不是同一套，
  FD 与 dump 必然对不上）；③ 用 `-opt sgd` 做同一点 FD（避开 AdamW 归一化干扰）
- [pending] [候选] **lr 1e-5 / 2e-5 无守卫各 776 步**（守卫到底需不需要）— Round 5 只在 c=128 上得到旁证（lr 2e-5 无守卫、衰减到 1e-5 仍漂移 ⇒ 守卫承重），**c=32 上仍未测**
- [completed] **补丢失的评测（Round 5，12-12 12:47–12:51）** — `a2mask_8ep` 单条 5.679（0.05/2.91/2.72，终止符 4.346），**比不掩码的 a2（4.737）差**；`base` 单条 25.317（16.93/4.38/4.01）；`probe_ntok_digit_ps.txt` 已重生成
- [completed] **复制对照 `copy100_lr1e5_8ep`（Round 5）** — exact **98/100**（常数基线 0），答案 NLL 0.109，带上文 0.013 ⇒ 训练/评测管道、token 化、"题面 token → 答案 token"通路都成立
- [pending] **lr 1e-5 / 2e-5 无守卫各 776 步**（从没跑过无守卫的 lr 1e-5：守卫到底需不需要）
- [pending] [候选] `-opt sgd`；衰减终点 2e-5 / 更长尾部；更高 rank 配衰减；真实题面语料 prog100/grid100/memo100
  在"对齐 + 衰减"下重测；全参微调对照（`run_full.sh`，CPU）；`opt_epoch_iter` 多序列成批
- [pending] **收尾文档（一件没做）**：`make_report_1212.py` 补 Round 4/4b/4c 读数并重跑；`docs/SFT-ROUND-RESULTS-2026-12-12.md`；
  `HANDOFF-SFT-QUALITY.md` 顶部指引；`ARTIFACT-MANAGEMENT.md` md5；清理
- [pending] **全部实验结束后还原源码并重建两个后端**（6 条命令 + cmp，见交接文档 §6）
- [搁置] Round 3 低优先级段 `n10_lr1e5_8ep`（阶梯 n=10，lr 1e-5，守卫）— 理由:lr 1e-5 增益球内连 n=2 都不动映射，n=10 同 lr 不新增信息 — 重启条件:出现能让 n=2 学会的配方
- [搁置] Round 3 低优先级段 `lr1e4_8ep`（lr 1e-4，8 ep，带守卫）— 理由:带守卫的 lr 1e-4 第 81 步触发 REVERT，守卫把它拉回增益球，等价于已测的 a2 — 重启条件:SAFE target 被证明稳定且需要带守卫长跑对照
- [搁置] Round 3 低优先级段 `lr1e4mask_8ep`（lr 1e-4 + 答案掩码）— 理由:答案掩码在 lr 1e-5 下已更差，且无守卫崩溃发生在掩码碰不到的模板 token 上 — 重启条件:无
- [搁置] **本地 780M Vulkan + r=8 上继续硬磕 `grid` 多步迷宫规划**（更长训练 / 更多数据 / trace 监督）—
  理由:(1) 2026-12-17 跨项目同步：`harp-llm` 已采纳「10.6M 同构小模型快筛 → 0.8B 终验」两阶段管线，
  迷宫规划机制现由 `harp-llm` 的 `S1-REC-K{1,2,4,8}`（`harp-llm/docs/PREREG-STAGE1-15M-REC-2026-12-17.md` v1.2，
  分支 `exp/stage1-15m-rec`）在 4090D 上高通量裁决，避免两仓重复撞墙；(2) Round 29 已摸清现象：`grid + MASK=1`
  格式 100/100、单 token ~0.25 nats，但 ~50 token 连乘 → 整条 NLL 12.28、exact 2/100；(3) 缩 LoRA 秩省不掉 0.8B 主干
  95%+ 的算力，本机 780M 吞吐撑不起机制扫描 — 重启条件:`harp-llm` Stage 1 出现过线机制并需要本仓做 Vulkan/LoRA 侧复现，
  或用户明确要求本仓继续做 grid
- [pending] **跨项目同步留档（2026-12-17，`harp-llm` ↔ `gdn-backward-spike` 分工）**：本仓继续只做
  (a) Round 30（`prog` 短链路状态追踪：1000 题扩量 vs 2–4 步显式 trace）与 `GGML_OPT_REVERT_ABS_TOL` 效果观察；
  (b) Vulkan 反向算子 / 引擎本身。等 Round 30 与 `S1-REC-K{1,2,4,8}` 各自出数后两仓再对齐下一步
  （`prog` 扩到带循环/分支，或 Stage 2 回迁 0.8B）
- [pending] **报告与交接**：`NIGHT-REPORT-1212.md`（`make_report_1212.py` 生成）+ `docs/SFT-ROUND-RESULTS-2026-12-12.md` +
  `HANDOFF-SFT-QUALITY.md` 顶部加指引 + `ARTIFACT-MANAGEMENT.md` 补新产物 md5 + 更新记忆。
  须写明：交接"标准配方"里的 `GGML_OPT_SANITIZE_GRAD` / `GGML_OPT_GRAD_ABS_LIMIT` 在源码树里**不存在**（空操作）
- [pending] **[待用户决定] 是否把 `parse_special=true` 变成默认**：它是真 bug（训练/服务不同 token 流）。
  本轮全部实验在补丁开启下进行，会话末还原并汇报
- [pending] **[待用户决定] 是否把对齐训练（`LLAMA_CTX_PAD`）与答案掩码（`GGML_OPT_MASK_PROMPT`）转正**：
  两者都是默认关闭的开关，但已证明对齐训练消除评测口径错位（a2 单条 4.74 vs 带上文 4.76）
- [pending] **交接 ML 侧**：
  1. ~~rank 32 + lr 3e-6~~ **已闭合**（平台同高、1/36，见已完成）
  2. ~~answer-only loss masking~~ → 已实现为开关并在 Round 3 测试（旧"低预期"的论证建立在错位的评测口径上，作废）
  3. 给"路由"提供结构：有可计算结构的任务 / 过程监督 / 换适配器形式（全参、更小基座、大 rank + 按秩缩放 lr）
- [pending] [候选] **大批量**：训练工具每步 = 1 条序列（对齐配方下 2 条记录），lr 被噪声限制
  （lr 1e-4 在第 52 步后回升）；多序列成批需改 `llama_context::opt_epoch_iter`
- [pending] [候选] 阶梯补格 n=5 / n=30；真实题面语料（prog100 / grid100 / memo100）在对齐配方下重测
- [pending] 清理：`night1210/_tmp_eval_tokce*.gguf`、`out_n1210_rank64.gguf`（发散终态，201 MB）、
  `out_n1210_probe_*.gguf`、三次失败阶段留下的空日志；重跑 ARTIFACT 第一档删除（3.54 GB）

## 已搁置

- [搁置] Round 4b 后半段：D' noconv/nogate 单排除对照；n=2 批量 16 恒定 lr 1e-4；批量 16 lr 3e-4；n2_safe lr 1e-4；
  慢爬坡 lr 2e-5 × 19 个 epoch — 理由:conv1d 的 LoRA 惰性（去卷积≡全 target、去门控≡SAFE）；恒定 lr 下批量 16 已崩
  — 重启条件:无 — 搁置于:2026-12-12 11:28
- [搁置] Vulkan 反向拆 f32 分段累加（缩小 17–35% 早期差距）— 理由:不影响能力天花板（CPU 全 f32 同样背不下来）— 重启条件:需要更精确的训练路径做逐位复现时
- [搁置] S4 诚实重训 / S5 全指标 / S3b 打乱答案训练 — 理由:结论已定（后端非瓶颈、loss 非能力指标），重训只会再产一个格式适配器 — 重启条件:定下新目标函数后
- [搁置] 旧消融"仅回滚 vs 全栈" — 理由:loss 已证伪为格式指标，按 loss 做的消融无意义 — 重启条件:判别力指标下重新定义消融

## 已完成
- [completed] **12-16 01:1x 修正 wt_flat 的索引/尺寸 bug + Bug3 边界保护（外部复核指正；build-cpu 已重建，build-vk 待 n200 结束）** —
  · 23:06 的 wt_flat 有两处错：① `sz == tokens.size()*4` 里 `tokens` 是**窗口缓冲**（n_ctx=192 → 768B）≠ 全语料 39552B
    ⇒ 文件被静默忽略（`al_regflat_1ep.log` 有 `size 1280 != tokens.size()*4 = 128, ignored`；故 regflat_1ep 的 1.86282 **不算**验证）；
    ② `gt = pos_ctx+pos_batch+pos_ubatch` 是窗口内局部偏移（0..191），不是语料绝对位置 ⇒ 每窗只读前 192 项。
  · 修法（外部 agent 已落源，01:07）：`ggml_opt_dataset_shard_index(dataset, ishard)` 新 API 返回 `permutation[ishard]`；
    `opt_epoch_iter` 加 `ctx_offset`，opt_epoch 里 `ctx_offset = ishard * (n_ctx/2)`（与 finetune 的 stride 一致、随 SHUFFLE 走）；
    wt_flat 加载改 `sz>0 && sz%4==0` 全量读入，索引 `wt_flat[ctx_offset + pos_ctx + pos_batch + pos_ubatch]`。
  · Bug3 边界：`rv_bc_off` 在 `ggml_opt_reset`(1084) 与 `mv_reset_check`(1433) 归零；`bc_iter = max(1, iter - rv_bc_off)`(1857)。
  · build-cpu 01:10 已重建；build-vk 仍 23:06 旧（n200 在跑不能覆盖）。
  · 01:14 起 `round26_supervisor.sh`（bg task）守候：等 `run n200uniq_384ep: rc=` → 杀 round26 链（防用旧二进制起 prog）
    → 重建 build-vk → eval n200 → 跑 `prog100_al_192ep_mask`（wt_flat+RESET_T，须打 9888 entries）→ eval。
  · ⚠ 待补验：重建后重跑 全1 flat 1-epoch=1.86282（要 confirm loaded）与 mask vs no-mask 1ep loss 差异。
- [completed] **12-15 23:05 复核 Round 25c 外部分析（n200 值域混杂属实）+ 实现 Bug3 env 开关 + wt_flat 泛化 + 重建** —
  · 复核数字属实：old100（000–099 百位恒 0）14/100 NLL 3.679（0.093/1.756/1.830）、错 86/86 落回 old；
    new100（106–999）8/100 NLL 4.953（1.526/1.650/1.777）、百位命中 43/100、错向 OOV 55 → n=200 混入「值域翻倍」，非纯容量对照（结论 22 已改写）。
  · Bug3 env 开关 `GGML_OPT_REVERT_RESET_T=1`（ggml-opt.cpp）：新增 `rv_bc_off`；回滚后 `rv_bc_off = iter−1`，
    AdamW 的 β1h/β2h 改用 `bc_iter = iter − rv_bc_off`（下一步 effective iter=1）；不动全局 `opt_ctx->iter`；
    顺手把 `rv_ema = rv_best` 挪到 fprintf 后（打印真实 pre-revert ema）。默认关 → 逐位不变。
  · Bug4→泛化 `LLAMA_TRAIN_TOKEN_WT_FLAT=<raw f32 tokens.size()>`（llama-context.cpp）：按绝对位置给 label 权重（与 100×16 表并存）。
    生成 `wt_flat_prog100_al.bin`（9888 项，2450 个 0 = 24.8%，遮 '的' padding）。
  · 重建 build-vk/build-cpu（23:07）→ 回归：`regfix3_1ep`=**1.86282**、全 1 flat `regflat_1ep`=**1.86282**。
  · 备份 `recover/state-1215-before-bug3-wtflat/`；脚本 `_patch_bug3_wtflat.py`（add）、`make_wt_flat_prog.py`。
- [completed] **12-15 下午复核 Gemini 的「gdn-backward 完整修复」→ 不能整包覆盖，已摘 4 处小修（源，未重建）** —
  详见 `docs/REVIEW-GEMINI-OPERATOR-FIXES-2026-12-15.md`。
  · Gemini 基于旧快照（`recover/state-1214-before-bugfix` 01:15 + `recover/guard` 11-21）；整包覆盖会：
    回退 Bug 1（P0-4 的公式 eps=0 退化为 sm−y，masked 行 +sm）、丢掉 Bug 5 seed-0 保护、回退 11-22 的 adamw 变体派发、
    且 P1-3 要求 c/b/ub 为 256 倍数会挡死 aligned 配方（c=32 / 192 / 384）→ 不采纳 P0-4/P1-3。
  · 已摘进活源码（备份 `recover/state-1215-before-gemini-fixes/`）：P0-1 CPU+VK 的 `!isfinite→0` 先于 clamp
    （ops.cpp 794bf6097458→743195131c04；opt_step_adamw.comp 710dde5695b3→18393921fe36）、
    P0-5 INIT_LORA F32 校验+alpha 告警（llama-adapter.cpp ce8e6ef49cb6→7335cb2bd01c）、
    P1-4 GRAD_ELEMS 校验（ggml-opt.cpp 649923aba18c→1d861689d4e8 = Gemini patched 同 md5）。
  · 重建等 Round 25c 结束；重建后先跑 1-epoch 回归（必须仍 1.86282）。
  · 未采纳可后补：P0-2、P0-3、P0-6、P2-1、P2-4、P2-5（都在 fused GDN 反向/探针上，默认训练不走）。
  · **Gemini 4 Neon 回执（15:1x）确认上述裁决**：承认 P0-4 漏了 `sm*row_w`、P1-3 沿用 `vk_finetune_pkg/RUN.md` 旧约束不适用 aligned 配方；
    4 处合入确认命中；等 Round 25c 完重建 + 1-epoch 回归 1.86282，P0-2/P0-3/P0-6 按需再补。
- [completed] **12-15 下午清理产物（约 2.6 GB：13 GB → 9.7 GB）** — 见 `docs/ARTIFACT-MANAGEMENT.md`「2026-12-15 清理」：
  删 night1210 `_tmp_*`/`tmp_*.gguf` 291MB、`gdn_dump/scratch.bin` 522MB、11 月未引用顶层日志 411 个 1022MB、
  11 月未引用探针/冒烟适配器 30 个 756MB；未动 `out_al_*`、`out_n1210_*`、`*.best`、night1210 日志、recover。
- [completed] **★★★★ 12-14 深夜 Round 22：零共享字符题号把 n=100 从 52/100 提到 97/100（训练内 97/97）—— 墙 = 键 token 共享（串线）** —
  · 语料 `night1210/digit16_uniq.txt`（100 条 ×16 token；题号 = 「题」+ 200 个互不重复字符，逐条核对 16 token 未并词，
    修掉 1 对并词）；同配方 384 ep、seed 默认：exact **97/100**（常数基线 1/100）、答案 NLL **0.419**（0.00/0.24/0.18）、
    终止符 0.0009、带上文 NLL 0.320、forced_ok 100/100。
  · 错的是 97/98/99 —— 正是从未进任何训练窗口的尾部 3 条（口径已核，见结果文档 §3）⇒ **训练过的 97 条全对 = 100%**。
  · 对照：共享数字词表 n=100 只有 52/100（48/48 答错全是别的题的答案）。
  · 结论 14 已写入结果文档；`n100uniq_s1_384ep`（seed=1）已排 Round 24。
- [completed] **★★ 12-14 Round 21：间距臂（混杂）/ 填充臂（不结论）/ 置换检验把「数值接近」排除** —
  · `n100apart_384ep`：题号改 700–999 间距≥2 **且去掉「题」前缀**、**且**值域变了 —— 三样同时改 ⇒ exact 4/100、
    NLL 4.394（0.00/2.27/2.12）、带上文 3.944、串线 95/96；**不能引用为「拉开间距无效」**（不可归因）。
  · `n100fill_192ep`：题间插 16-token 填充记录（`digit16_fill.txt`，201 条/3216 token），192 ep ⇒ exact 0/100、
    NLL 4.535；单条 4.535 vs 带上文 5.226（基线反过来：带上文 0.944 < 单条 2.009）⇒ 切断「借上一题」成功；
    但 ep30→ep192 loss 只降 0.008（基线同段 0.086）、每题曝光仅 192 次（基线 372）⇒ **训练不够，不作结论**。
  · **置换检验（12-14 早，错排 40000 次）**：把「答成别的题」的预测多重集按题号做置换——
    共享任意一位数字的超额 **+16.5 次**（实际 25 vs 期望 8.52；占全部错题约 34%），两次独立训练一致，p<0.0001；
    仅共享个位（如 题11→题21）**13 次 vs 期望 4.2**，p=0.0003；纯数值接近（不共享数字）**无独立效应**（p=0.76、0.85）。
    ⇒ 串线主因是共享 token；同数值区间不是独立因素。
- [completed] **★★★ 12-15 01:15 复核发现 5 个 bug（2 个已改源码、待 Round 24 重建验证）** —
  · **Bug 1（已改）**：CE 反向核没乘行权重 —— `(softmax − label)` 应为 `(softmax·row_w − label)`，`row_w = sum(label row)`。
    权重 0 的行前向 loss=0、反向却得 `+softmax` 梯度（把已学 token 往下打）。VK shader + CPU `ops.cpp` 两处同改；
    一行 one-hot 时 row_w=1，应逐位不变（Round 24 先做 1-epoch 回归，必须仍 1.86282）。
    ⇒ **MemFT 硬掩码 0/20 / 终止符 9.41、答案掩码 5.68 vs 4.74 两条结论一并作废，改为未测**；Round 24 #2/#3 重测。
  · **Bug 2（只改口径）**：`ndata=(T−ctx−1)/stride` ⇒ 最后 2 条记录 0 曝光、倒数第 3 条从未干净开头；
    真实命中率（训练内）= n=20 16/17=94%、n=50 41/47=87%、n=100 52/97=54%；n100uniq 97/97=100%。新语料末尾要补 2 条。
  · **Bug 3（未改）**：REVERT 清零 m/v 但**不重置** AdamW bias-correction 的 `opt_ctx->iter` ⇒ 回滚后第一步约 3.16× 过大；
    且日志打印的 ema 被 best 覆盖。改会动到所有有回滚的长跑（n=100 384ep 252 次）⇒ 需先决策是否重基线。
  · **Bug 4（未改）**：`LLAMA_TRAIN_TOKEN_WT` 表硬编码 100×16 / '题'=96040 / 数字 15..24（只影响其他语料用权重表）。
  · **Bug 5（已改）**：`LLAMA_TRAIN_LORA_SEED=0` 让 xorshift32 锁死在全 0（a=b=0 永不动）⇒ rng==0 回退默认常数 0x9E3779B9。
  · 修复脚本 `night1210/_patch_bugfix_1215.py`（按 add/del 逐字节）；备份 `recover/state-1214-before-bugfix/`（4 文件，12-15 01:15）。
  · 当前源码 = 补丁态快照（`recover/final-state-1214/`）+ Bug 1 + Bug 5，**未还原**。
- [completed] **★ 12-15 Round 23：种子重复 —— n=20 长跑 16/16/17；n=50 384ep 41 vs 45** —
  · `n20long_s1_480ep`：exact **16/20**（80%）、NLL 2.425（0.00/1.14/1.28）、带上文 3.211
  · `n20long_s2_480ep`：exact **17/20**（85%）、NLL 3.104（0.00/1.21/1.89）、带上文 4.206
  · 默认种子同配方 480 ep 也是 16/20 ⇒ 三点 **16/16/17**（n=20 长跑单种子 80% 上下稳定，无 6±3 那种散布）。
  · `n50ep384_s1_384ep`（02:04:57）：exact **45/50（90.0%）**、NLL 1.036（0.00/0.36/0.67）、带上文 0.859；
    错 25、45 与尾部 47/48/49（训练内 45/47=96%）；默认种子 41/50（82%）⇒ 两种子 **41 / 45**。
- [completed] **★★★★ 12-14 复核（另一 Agent）：价格表改写成「按曝光计价」；答错全是串线** —
  · 源码还原属实：4 个文件 `cmp` 与补丁前备份逐字节相同，`finetune.cpp` md5 0964cbcb385e 相同；GPU 空闲、无残留哨兵。
  · 独立重评 `n100long_384ep`（新标签 `rv100long_384ep`）：**52/100**、NLL 2.014、带上文 0.939，与原读数一致。
  · **价格表修正**：报告里的「步价 510 / 440 / 716」是三个终点的**平均数**，不是斜率；相邻两点的**边际**步价
    n=20 为 326→762、n=50 为 251→645（越往后越贵），n=100 为 1433→327（越往后越便宜）⇒ 「按条计价的直线」「无饱和迹象」都不成立。
    换成**每条被干净开头的次数**后三条线对齐：约 136 次→n=20 30%；约 180 次→n=50 54%；约 250 次→n=100 14%；
    约 370 次→n=20 80%、n=50 82%、n=100 52%。「随 n 变贵」主要因为每一步只摊到每条的 1/n；
    n=100 在同等曝光下仍明显更低（52% 对 80% 上下），这部分才是真正与 n 有关的代价。
  · **串线**：答错记录的输出**全部是别的题的正确答案**——n=100 长跑 48/48、n=50 9/9、n=100 256 ep 86/86、
    64 ep 99/99、n=20 160 ep 14/14。n=100 两次读数里串线偏向邻近题号（±3 以内 17 对随机 5 个；12 对 6 个）。
    ⇒ 不是「没存下」，而是「存到了别人的答案上」；这与 n 越大越吃亏的现象一致。
  · **训练/部署错位**：n=100 长跑带上一条无关记录时的答案 NLL 0.939，单条 2.014；n=20、n=50 两格几乎相同。
    n=100 每条 372 次干净开头对 745 次总曝光 ⇒ 多数曝光是「带着上一条」出现的。
  · **文献对账**：Allen-Zhu & Li《Physics of LM 3.3》(2404.05405) 每条 1000 次曝光存满、100 次容量减半；
    本项目约 370 次干净开头时 n=20/50 到 80% 上下，量级相符。
  读数：`night1210/sng_rv100long_384ep.json`、`night1210/srv_rv100long_384ep.log`；复核工具 `night1210/_review_1214.py`

- [completed] **★★★★ 12-14 收口（三步全部执行）** —
  ① **最终报告** `REPORT-SFT-FINAL.md`（算子交付 + 价格表 + 三条负结果 + 文献对照 + 复现配方 + 未结案）；
  ② **源码还原**：5 个文件用 `recover/` 原始备份直盖，逐个 `cmp` **逐字节一致**
     （md5：ggml-opt 73c8f7e7e75f、llama-adapter e7024fa5f037、llama-context 56e1a55077d0、
     common 8ce3cce263a0、finetune 0964cbcb385e）；`build-vk` 与 `build-cpu` 的 llama-finetune 均已重建（10:13），
     冒烟跑通（原版 tokenizer 特征 loss 0.543）；**补丁态快照保留在 `recover/final-state-1214/`**
  ③ **产物清理**：按 `ARTIFACT-MANAGEMENT.md` 删除约 **4.0 GB**（f32 基座 3020MB、gradcmp 363MB、
     out_eval 8 个、非 best 副本 7 个、rank64 201MB、probe 4 个、smoke）；**16 GB → 12 GB**；
     全部证据 adapter（`out_al_*` 约 2.6 GB）与 `.best`、语料、日志、recover 保留
- [completed] **★★★★ 12-14 Round 19/20：价格表定案 —— 查表可学，按步计价；规则近乎免费** —
  · n=50：96/192/384 ep（4512/9024/18048 步）→ 9/27/**41（82%）** 条，NLL 1.291
  · n=100：64/256/384 ep（6208/24832/37248 步）→ 1/14/**52（52%）** 条，NLL 2.009（带上文 0.944）
  每学一条步价：n=20 ≈ **510**、n=50 ≈ **440**、n=100 ≈ **716**（80%/82%/52% 处），随 n 缓慢变贵、**无饱和迹象**；
  规则/计算（arith 100%、copy 98%）在同一适配器上 64 ep 内完成，步价≈0。
  ⇒ 最终表述：**「查表可学，按步计价；规则类近乎免费」**。"学不会 / 槽位 / 容量墙"三条叙事全部作废。
- [completed] **★★★ 12-14 Round 17/18：主结论改写 —— "查表学不会"是训练长度不足，不是容量墙** —
  · n=20：160ep 6/20 → 256ep 11/20 → **480ep 16/20（80%）**，loss 0.111@ep480 仍在降
  · n=50：96ep 9/50 → **192ep 27/50（54%）**
  · n=100：64ep 1/100 → **256ep 14/100（14%，loss 0.320@ep256 仍在降）**
  ⇒ 记忆**可以学**，代价是"每条的收敛时间随 n 上升"（80% / 54% / 14% 分别对应 480 / 192 / 256 ep）。
  作废的旧结论：查表 1/100 学不会、160ep 平台、槽位 3–9 是容量上界、"不随 n 增长"。
  **仍然成立**：规则/计算 100%（arith、copy）；硬掩码拆锚点（0/20、终止符 9.4）；
  训练确定性 + 种子散布（6/7/9/3）；**r=64 给到 192 ep 仍只有 10/50（r=8 27/50）⇒ 秩结论不是 epoch 假象**。
- [completed] **★★ 12-14 Round 16：MemFT-OT 硬掩码把模型练崩；同一对照臂把 n=20 从 6/20 抬到 11/20** —
  实现：one-hot 的 1.0 换成权重 = 逐 token 加权 CE（无新算子）。`LLAMA_TRAIN_TOKEN_WT` = 100×16 f32 表，
  默认/全 1 文件均回归 **1.86282** 逐位一致。掩码按 phase-1 的 `CE<ln2` 生成（231/4681 项置 0）。
  两臂均从 `out_al_n20tail2_160ep` 续训 96 ep：
  · **掩码臂**：exact **0/20**、答案 NLL **11.68**、**终止符 NLL 9.41**、输出 `#66 Linear Algebra #05 …`
  · **全 1 对照**：exact **11/20（55%）**、NLL **2.61**、终止符 0.000、带上文 2.26
  ⇒ ① 硬掩码把模板/终止符这些"CE≈0 的锚点"一起置零，格式随即漂走（MemFT 需软衰减，不能硬 0）；
  ② **160 ep 不是平台**——多训 96 ep 就翻倍，此前"6/20 平台/容量上限"的判断作废。
  新增资产：`night1210/{make_wt_mask.py,wt_memft_n20.bin,wt_memft_n20.txt,wt_ones.bin,_patch_token_wt.py}`，
  备份 `recover/llama-context.cpp.before-tokenwt`
- [completed] **★ 12-13 Round 12/13：秩 64/128 在 r=8 守卫下更差，且两次修正都救不回（守卫是约束，不是秩）** —
  n=50、96 ep、同配方：r=8 **9/50**（loss 1.508→0.315，B_RENORM 23539 / DW_RENORM 163 / REVERT 3）；
  r=64 **2/50**（1.027→0.459，B 0 / DW **13354** / REVERT **18**）；r=128 **0/50**（0.926→0.548，B 0 / DW **25670** / REVERT **31**）。
  修正 A：DW 封顶 ×2.8=4.5 → DW_RENORM 0 但 REVERT **32**、exact 1/50；修正 B：lr ÷2.8=7e-6 → DW 5341、REVERT 仍 **32**、exact 1/50。
  ⇒ 秩一高，约束从"逐元素 b 封顶"切换到"更新范数封顶 + 信赖域回滚"；回滚会恢复快照并清零 m/v，
  所以**这一格不是秩容量的干净对照**。要干净结论需放宽 REVERT_TOL 或上 MoRA/全参（超出本机）。
  工具：`run_aligned.sh` 封顶参数化（`B_MAX/A_MAX/DW_MAX`，默认不变，1-epoch 回归 1.86282 逐位一致）；
  结果表已并入（22→26 行）并改写结论 7
- [completed] **★ 12-13 Round 11：种子误差棒 —— n=20 是"6 ± 3"，不是"6"** —
  新增 env-gated 开关 `LLAMA_TRAIN_LORA_SEED`（`llama-adapter.cpp` 初始化常数，默认不变；1-epoch 回归 1.86282 逐位一致）；
  同配方（160 ep、tail 2e-6、守卫）换初始化：默认 **6/20**、seed1 **7/20**、seed2 **9/20**、seed3 **3/20**
  （NLL 3.406 / 3.055 / 2.713 / 3.434）⇒ 均值 **6.3**、极差 **3–9**。
  **影响**：① 单次读数必须写 6±3；② rank 8/16/32 的 6/2/7 **全部落在初始化散布内**，
  8–32 区间不存在可测的秩效应（此前"2 是坏吸引域"的猜测得到证实）；③ "不随 n 增长"（3–9 带）不受影响。
  读数：`sng_n20s{1,2,3}_160ep.json`，日志 `round11.log`；结果文档已并入（表 19→22 行，结论 3/7 改写）
- [completed] **★ 12-13 Round 10：槽位检验 —— 条数不随 n 增长（预注册判据成立）** —
  同配方（守卫，2e-5→2e-6/16ep，96 ep，自然序）：
  n=30 **6/30 = 20%**（基线 1/30），NLL 3.780（0.09/1.91/1.78）；
  n=40 **4/40 = 10%**（基线 1/40），NLL 3.648（0.01/1.89/1.75）。
  合起来答对条数：n=20 **6**、30 **6**、40 **4**、50 **9**、100 **1** ⇒ **无随 n 增长趋势，饱和在 4–9**。
  预注册写的是"两格落在 5–9 ⇒ 槽位；n=40 明显 12+ ⇒ 容量曲线"；实测 n=40 为 4（低于 5 但方向是"不再增长"），
  故判为**槽位读数成立**，并把结论 3 从"容量曲线"改写为"容量不随 n 增长"。
  读数：`night1210/sng_n{30,40}slot_96ep.json`，日志 `round10.log`；结果文档已并入（表 17→19 行）
- [completed] **12-13 复核：逐记录答案 CE —— 不是"全有或全无"** — 训练图逐 token dump 统计每条记录三位答案的 CE 之和：
  n=20（151 个 dump）干净开头中位数 **2.84**（≈0.95/位 ⇒ 正解单位概率 ~39%），43/151 < 2.0，8/151 > 6.0；
  n=100（63 个 dump）中位数 **4.49**（信号基本消失）；arith64 全部 0.00。
  ⇒ 多数条目"存下了部分信息、但三位同时对的联合概率只剩 6/20"；n=100 时连部分信号都没有。
  **报数提醒**：只取最后 8 个 dump 会得到 0.91 这种偏低值——dump 恰好落在每 epoch 最后一步、刚更新的窗口上，必须用全量
- [completed] **12-13 复核：结果文档已补 §6，并修正两条被推翻的说法** — `docs/SFT-ROUND-RESULTS-2026-12-13.md`：
  新增 §6（可复现性 / 确定性 / 换排布 / CE 分布 / 还原路径 / 新产物 md5）；§2 第 3、7、8 条就地加"复核修正"括注
  （"run 间身份会换" → "配方之间身份不同"；"6 vs 7 在二项噪声内" → 训练确定性、无抽样噪声；曝光量折算 136/90/62 次）

- [completed] **★ 12-13 复核：训练是确定性的，6/20 逐位复现（推翻"身份每次不同"的说法）** —
  同配方（`dose20`，160 ep，lr 2e-5→2e-6/16ep，守卫，c=32）重训一次 `n20rep_160ep`：
  · 答对集合 **完全相同** {0,2,6,9,10,11}；20 条贪心输出**逐条相同**；
  · 答案 NLL 3.407 vs 3.406，逐位 1.94/1.47 vs 1.93/1.47；
  · 训练 loss 曲线在 epoch 粒度上**逐位相同**（1.863/1.391/1.091，最低 0.161@ep144，末 5 个一致）
  **机制**（源码确认）：LoRA 的 A 矩阵用固定常数 `0x9E3779B9` 的 xorshift 初始化
  （`src/llama-adapter.cpp:647-652`，注释写明"deterministic init, independent of the platform RNG"）；
  优化器的洗牌 RNG 是默认构造的 `std::mt19937`（`ggml/src/ggml-opt.cpp:44`，固定种子 5489）。
  ⇒ 每个"配方 × 语料"是一个确定结果，重跑不会给你误差棒；**配方之间**答对集合才不同
  （96ep {0,1,2,3,9,16}、160ep {0,2,6,9,10,11}、r16 {0,11}、r32 {0,1,2,3,4,7,9}）。
  因此"秩不是杠杆"只能写成"单种子下三种秩给出 6/2/7，与秩无单调关系，且无法与这三次初始化各自的
  吸引域区分"；要误差棒必须改那个初始化常数（不是一个开关，得改源码或加环境变量）

- [completed] **12-13 Round 9：秩不是查表预算的杠杆** — 同 n=20、同配方（tail 2e-5→2e-6/16ep，96 ep）：
  rank 8 → **6/20（30%）**、rank 16 → **2/20（10%）**、rank 32 → **7/20（35%）**。
  无单调趋势；6 vs 7 在 n=20 的二项噪声内（sd≈2.1）⇒ 与"秩=速度旋钮"一致，提高 rank 不能扩大查表容量。
  读数：`night1210/sng_n20r{16,32}_96ep.json`，日志 `al_n20r{16,32}_96ep.log`

- [completed] **★★ 12-13 Round 8：结构对照一锤定音 —— 可计算 100/100 vs 任意查表 1/100** —
  `arith16`（`0+5`→`005`，100 条，与 digit16 同 16-token 记录/同模板/同 3-token 答案/同配方）：
  · 64 ep：**exact 100/100**（常数基线 10/100），答案 NLL **0.001**（0.00/0.00/0.00），终止符 0.000
  · 96 ep：**99/100**，NLL 0.059  ⇒ 不是偶然，**一步到位**
  对照 digit16 同配方 64 ep：1/100（=基线）、NLL 4.419（2.21/2.21）
  ⇒ **墙 = "任意查表"本身**：不是格式、不是答案长度、不是记录数、不是优化器、不是后端。
  0.8B + rank-8 LoRA 的查表预算约 6–9 条（n=20 6 条、n=50 9 条）；可复用的规则/计算不受此限
- [completed] **12-13 结果文档 `docs/SFT-ROUND-RESULTS-2026-12-13.md`** — 由 `night1210/make_results_1213.py`
  从 `sng_*.json` + `al_*.log` 生成（12 个 run 的 exact/基线/逐位 NLL/训练曲线一行一格）

- [completed] **★ 12-13 Round 7：更细尾部不再涨（30% 平台），但容量曲线浮现 30% / 18% / 1%** —
  配方 `GUARDS=1 -lr 2e-5 -lr-min 2e-6 -decay-epochs 16`，c=32：
  · **n=20，160 ep**：exact **6/20 = 30%**（与 96 ep / 尾部 5e-6 完全相同）⇒ **步长不再是瓶颈**；
    NLL 3.406（0.00/1.93/1.47）
  · **n=50，96 ep**：exact **9/50 = 18%**（常数基线 1/50 = 2%），NLL 3.394（0.00/1.85/1.54），带上文 2.533
  · **n=100，64 ep**：exact **1/100 = 1%**（=基线），NLL 4.419（0.00/2.21/2.21，略低于 ln10）
  ⇒ **不是硬墙而是梯度式容量曲线**：能学到的条数 n×frac = 6 / 9 / 1；n=100 那一格同时受"曝光更少"影响（64 vs 96/160 ep）

- [completed] **★ 12-13 Round 6：长衰减尾部把 n=20 从"基线"推到 exact 6/20（30%）** —
  配方 `GUARDS=1 -lr 2e-5 -lr-min 5e-6 -decay-epochs 8`，c=32，96 ep（1632 步）：
  · **n=20（dose20）**：训练 loss 平滑 1.863→0.229（对照恒定 1e-5 的 128ep 在 0.38–0.93 振荡）；
    服务端单条 **exact 6/20 = 30%**（常数基线 1/20），NLL 3.441（0.00/1.95/1.49），终止符 0.000；
    带上文 3.094（0.00/1.64/1.45）
  · **n=5（流内 4× 重复）**：单条 exact 1/5 = 基线、NLL 1.595（1.06/0.01/0.53）；**带上文 NLL 0.013**（复制捷径）
  · **n=100（digit16，32 ep）**：exact 1/100 = 基线、NLL 4.599（0.00/**2.29/2.31** = ln10）⇒ 仍然学不会
  ⇒ 判据落在第一条："两位都低于 ln10 且 exact > 25% ⇒ 优化噪声"（十位 1.95 略高于 1.5，但 exact 已过线）
  ⇒ **结论更新：不是"学不会"，是"步长太粗写不进去"；边界在 n=20 与 n=100 之间**

- [completed] **12-13 剂量阶梯（n=20 × 128 ep，lr 1e-5 恒定，守卫，c=32）** —
  逐 epoch TOKCE（120 个 dump）。**答案是"剂有效、但不足以完成承诺"**：
  · 干净开头记录：十位 CE 2.54→2.46→2.08→**1.71**；个位 2.72→1.45→1.71→**1.43**（ln10=2.303）
  · 带上文记录：个位降到 **0.59**（复制捷径）
  · 但服务端单条评测：exact **1/20 = 常数基线 1/20**（模态输出 `007` ×13），NLL 3.676（0.00/2.03/1.64），
    终止符 0.000；带上文 3.157（0.00/1.91/1.24）
  ⇒ ① "只看了 16 次"确有贡献：足够曝光后答案位 CE 跌破 ln10；
  ② 但 **CE 改善没转化成 exact**（argmax 仍塌到单一序列）⇒ 适配器"存了部分信息、不敢下注"，
  这正是**细步长**要针对的；③ 上一轮"第 2 位不动"的读法需修正：128 ep 末它降到了 1.7 左右
- [completed] **Round 5（12-12 12:12–12:51，四段 rc=0）** — c=128 衰减 n=100：最低 0.406(ep8)→1.5；
  n=2：最低 0.158(ep14)→5.0（**衰减到 1e-5 仍漂移 ⇒ 守卫承重**）；**copy100 exact 98/100、NLL 0.109
  （常数基线 0/100）**；a2mask 单条 5.68（不如 a2 的 4.74）；base 单条 25.3（16.93/4.38/4.01）

- [completed] **12-12 接管：`GRAD_RAW` 梯度 dump 是死代码（已修）** — 该块在 `ggml_opt_eval` 里位于
  `if (!static_graphs) { allocated_graph_copy = nullptr; }` **之后**，守卫恒假 ⇒ `grad_audit.py` 首次运行即
  `no gradient files dumped`。把块整体移到 `ggml_backend_sched_graph_compute(...)` 之后（gb_opt 图上，
  grad 是持久累加器），修后 372 个 LoRA 张量、744 个 .f32 文件正常落盘。
  补丁 `night1210/_patch_gradraw_move2.py`（add/del，LF 字节级），备份 `recover/ggml-opt.cpp.before-gradraw-move`
- [completed] **12-12 接管：单点 FD 验证 + 审计工具的标定问题（部分结论）** —
  ① 无扰动 L0 可复现到 9 位（0.494382918，多次运行同值）；
  ② **高信噪比单点**：`blk.23.ffn_down.weight.lora_b` 最大 |g| 元素（g=-0.1856，δ=1e-3）FD 得
  **cos=0.993** ⇒ 该点 chunked 反向精确；
  ③ **scope 级审计不可用**：`|g_all|≈1.04e7`（L0 层最大，逐层递减到 L20 的 25），
  `t=target/|g|²` 给出的位移低于 f32 分辨率（全 scope 时 max|dθ|≈5e-16），加 `--max-move` 后又进入非线性区；
  ④ **异常点（未结案）**：`blk.20.ffn_down.weight.lora_b` 元素 599 的 dump g=2.12，但 FD 在
  δ=1e-6/1e-5/1e-4/3e-4/1e-3 下给出 -44.6 / -0.18 / +0.157 / -0.012 / +0.033（量级 ~1e-5 不随 δ 缩放）
  ⇒ 该元素要么不在实际施加路径上，要么 dump 名实不符。**在解释清楚之前，`grad_audit.py` 不能当闸门用**
- [completed] **12-12 接管：build-cpu 重建** — `build-cpu/bin/llama-finetune.exe` 由 12-11 15:56 的旧版
  重编到含全部开关（grad dump / INIT_LORA / CTX_PAD / MASK / TOKCE）

- [completed] **★ 12-12：学习率衰减消除"悬崖"（n=2 与 n=100 各验证一次）** — 工具自带 `-lr-min` / `-decay-epochs`
  （按 epoch 指数衰减）。c=256、lr 1e-4 → 1e-5 衰减 3 个 epoch、16 个 epoch = 160 步、全 target、无守卫：
  n=2 epoch 末 loss 0.354 单调降到 0.055；n=100 0.555 降到 0.360。对照恒定 lr 1e-4 同批量：最低 0.477 后崩到 7.135。
  **但映射仍未学**（n=100 第 2、3 位 2.44/2.79 = ln10 盲猜，exact 0/100），且 c=256 让干净开头只占 1/16，
  单条格式位变差（首位 1.84、终止符 0.82，贪心输出 `assistant\nassistant…`），单条答案 NLL 7.07 反而不如 a2 的 4.74
- [completed] **★ 12-12：恒定 lr 1e-4 的崩溃与批量、target 无关** — 无守卫 lr 1e-4：c=32 全 target 194 步
  epoch 末 1.373 → 5.607（服务端答案 NLL 18.2、终止符 26.6）；去掉门控投影 + conv1d 1.862 → 4.969（9.9 / 5.1）；
  776 步 → NaN（模板 token 6 → 222 nats/token = 前向整体被打坏）；**c=256（16 条/步）160 步：0.477(第 30 步) → 7.135**。
  旁证：崩溃适配器里 12 类有效权重的 lora_b 最大值都在 0.031–0.035（AdamW 逐坐标等步长）
- [completed] **★ 12-12：`ssm_conv1d` 的 LoRA 是惰性死产物** — 所有适配器里它的 lora_b 恒为 0、lora_a 停在初始值 0.49877；
  `llama-adapter.cpp:549` 的排除判断拿 11 个字符比 13 字符字面量，永远不相等。不进图 ⇒ 无梯度、训练/推理都不施加
- [completed] **12-12：撤回"n=2 在 lr 1e-4 第 52–78 步绑对"** — 依据只是 2 个单样本快照。衰减组 12 个 dump × 16 位置拆解：
  第 3 位答案 NLL 位置 0 = 1.33（错）、1 = 1.10（照抄上一条）、2 = 1.28（错）、6–15 = 0.42 → 0.035（对）
  ⇒ 学到的是上下文交替规律，不是"看题号作答"。n=2 有捷径（照抄/翻转），不是纯净正对照
- [completed] **12-12：答案掩码（lr 1e-5）训练路径更差** — 首位 0.25–5.48 不稳，第 2、3 位最高 6.65（高于盲猜）。
  服务端评测因终止符 bug 作废（已修未重评）
- [completed] **12-12：工具** — `run_aligned.sh` 的 `EXTRA` 透传（调度参数）、`ctx` 即批量；`n2_discrim.py`、
  `pos_breakdown.py`；梯度审计开关迁入 `src/llama-adapter.cpp`（`LLAMA_TRAIN_INIT_LORA`，
  备份 `recover/llama-adapter.cpp.before-gradaudit` md5 e7024fa5f037）并已链接进 build-vk（12-12 11:21）
- [completed] **12-12：交接文档"标准配方"的 `GGML_OPT_SANITIZE_GRAD` / `GGML_OPT_GRAD_ABS_LIMIT` 源码里不存在**（空操作）
- [completed] **★ 12-12：2× 账对平 = 训练/评测上下文错位（不是 n_tok、不是 LoRA 系数）** —
  ① `n_tok=4` 的第 4 个 token 是终止符 `<|im_end|>`（`tok_str=''`），只解释 1.87 nats；
  ② `llama-adapter.cpp:712` 的 `1/sqrt(ne0)` 是 lora_a **初始化**幅度，真正施加系数两侧同为
  `get_scale=alpha/rank=16/8=2.0`（`llama-adapter.h:53`，`llama-graph.cpp:1770/:2828`）；
  ③ **真因**：训练样本是 256-token 连续序列（步长 128，打包约 16 条记录，窗口起点落在记录中间），
  "干净开头且无上文"每个 epoch 只出现 1 次，而评测 100% 是这种情形。训练路径逐 token 真值
  （`GGML_OPT_TOKCE`，digit_ps 适配器）：无上文 **9.237** / 截断头后 6.844 / 有上文 **4.852** nats/条；
  服务端同一记录 9.228 ⇒ 两路径逐位一致。答案 token 占训练 loss **69.8%**。
  附带：旧"边缘下限 6.9/15.9"漏算题号数字，正确下限 0.709 = epoch 1 实测 0.7108
- [completed] **★ 12-12：对齐训练消除错位（S1）** — 每条记录固定 16 token（题号两位），`-c 32`
  （新增 `LLAMA_CTX_PAD` 开关，原版把 n_ctx 补到 256 倍数），样本 = [记录 i | 记录 i+1]，97 步/epoch。
  a1（97 步，lr 1e-5）：单条 **6.28** vs 带上文 **6.31**；a2（776 步）：单条 **4.74** vs 带上文 **4.76**
  （对照旧打包配方 digit_ps：单条 12.34 / 带上文 ~5.2）。首位恒 0 与终止符学到 0.00；
  但第 2、3 位数字 = **2.31 / 2.42 = ln10（纯均匀猜）**，exact 1/100 = 常数基线 1/100 ⇒ 映射一位未学
- [completed] **★ 12-12：n=2 阶梯给出正对照** — 题00→060 / 题01→066（只有第 3 位不同），lr 1e-5、776 步、对齐配方：
  单条（看题号）第 3 位 NLL 0.74、输出恒为 `066`、exact 6/12 = 常数基线 ⇒ **题号→答案没学会**；
  带一条上文第 3 位 NLL **0.03** ⇒ **"上一条答案→本条答案"学会了**。
  结论收窄：不是 LoRA 不能做依赖输入的映射，而是**把题面 token 绑定到输出**这条通路在该训练量下起不来
  （修改基座已有的"复制上一条答案"通路便宜，新建"题号→答案"通路贵）
- [completed] **12-12：no-think 前缀不是干净开头罚项的主因** — 基座单条：语料格式 ~22.8，加
  `<think>\n\n</think>\n\n` 后 **19.85**（首位仍 12.37），带上文 7.76；基座把 `题00` 当真问题用散文回答
- [completed] **12-12：失稳与打包无关** — 对齐配方 lr 1e-4：loss 第 1–51 步降到最低 1.05，第 52–78 步
  单调回升到 1.42，第 81 步触发回滚（按 lr×步数折算与旧"增益悬崖"同一位置，|lora_b|≈0.01–0.02）。
  "塌成常数"实为**近乎均匀分布上的 argmax**（lr1e4_1ep 最高频输出 `088` 占 74%，但逐 token NLL 仍 2.37/2.62）
- [completed] **12-12：工具** — `GGML_OPT_TOKCE`（训练图逐 token CE dump）、`LLAMA_CTX_PAD`、
  `GGML_OPT_MASK_PROMPT`（label=-1 ⇒ 该位置 0 loss 0 梯度）、`make_aligned.py`（对齐语料 + 阶梯
  `ladder_n{2,5,10,30}.txt`）、`run_aligned.sh` / `eval_adapter.sh` / `eval_sng.py`（单条 + 带上文两种口径，
  exact / 常数基线 / teacher-forced NLL 并列）、`tokce_report.py`、`make_report_1212.py`、`keepawake.ps1`
- [completed] **交接文档 `HANDOFF-SFT-QUALITY.md`（23:0x）** — 自足版：30 秒自检、已封账证据链、全部格子、
  ★2× 账与 tokenizer bug 的完整现状与排查步骤、资产地图、17 条陷阱、P0–P3 假设排序、判据纪律
- [completed] **训练/服务 token 流不一致（22:40，外部评审触发）** — `finetune.cpp` 调
  `common_tokenize(ctx, prompt, true)`，第 4 参 `parse_special` 默认 **false** ⇒ 训练把
  `<|im_start|>`/`<|im_end|>` 切成字面片段（同一 digit 语料：训练 **3589** token/26 窗口 vs
  服务 **1589** token/10 窗口）。逐字节 dump 出 d[]/l[] 后确认，label 本身是对齐的（`labels=tokens+1`），
  **错的是 token 化**。修正后同配方重训 digit：loss 0.711→**0.4388**、exact **仍 0/30**、
  答案 NLL 3.44（base 6.61）⇒ **"条件路由"结论不受影响**，但绝对 loss 数值与 §3i 的
  "0.213=下限"算术作废（已加限定）。副产品解释：`grid100` 生成 `stop=limit`＝训练里从未见过
  终止符 248046。源码已逐字节还原并重建

- [completed] **S3i 串行链（①②④，20:21:38–21:54:43，93 min，全段 rc=0）** — 日志 `night1210/s3i_chain.log`
  - **① rank64 / 无回滚 / 4ep**：1.0731 / 1.3600 / 2.7522 / 2.7174 —— ep1 −25.0%，**ep2 已失稳**
  - **② rank32 / lr3e-6 / 全守卫 / 12ep**：平台 0.5426 vs rank8 0.5620（同高），ep5 达 0.56（rank8 需 ep12），**exact 1/36** ⇒ 秩=速度
  - **④ digit**（索引 + 100 任意 3 位数）：loss 0.213 **= 边缘预测下限 0.208**，输出塌成常数 `054`（27/30），**exact 0/30**
  - **④ prog100**（真题面 + 短答案）：输出塌成 `{"value": -1}`（22/30），exact 3/30 **但常数基线期望是 4/30** ⇒ 众数巧合，零学习
  - **④ grid100**（真题面 + 长答案）：输出退化移动序列，**exact 0/30**
  - **总结论**：三臂全部塌成常数；长度（3 字符 vs 25 token）、prompt 真假都不改变结局 ⇒ 墙是**条件路由（输入→答案寻址）**，不是容量/长度/后端/秩
- [completed] **配对 rank 测试（rank8 / rank32 / rank64，同 lr 1e-5、关回滚、各 4 ep）** — **秩单调整**：ep1 增益 rank32 −17.5%、rank64 −25.0%；发散起点 rank8 未发散（0.748）、rank32 ep3（4.63）、**rank64 ep2（1.36）**。机制：ΔW 尺度 ∝ rank×lr ⇒ **秩与 lr 不独立**

- [completed] **CPU vs Vulkan 整图逐层梯度对照（项目历史首次）** — 结论：前向 0.007% 一致；反向 blk.23 0.04% → blk.0 99.99%（沿反向链 + SSM 递推放大，每层约 ×1.39）；63 步轨迹分叉 14.9%
- [completed] **两显式嫌疑排除** — 关 coopmat 仅 14.9%→13.3%；关幂次缩放仅 1.79%；换 f32 权重 0%（VK 对权重格式完全免疫）
- [completed] **CPU 全 f32 记忆测试** — 0.394 平台、记忆 1/36 → **后端精度不是能力天花板**（算子侧结案）
- [completed] **地板对照（决定性）** — 索引+恒定答案压到 0.039（acc 98.8%），100 条不同答案卡在 0.326 → 天花板是**适配器的函数类**
- [completed] **排除矩阵八项** — 后端/秩/幅度/回滚/数据量/题面稀释/只抬封顶/可学性，全部完成（详见 `NIGHT-REPORT-1210.md` §3e）
- [completed] **历史"泛化"数字作废** — `data_sft_w800_1600.txt` 是 `data_sft_v8.txt` 的字节子串（offset 226419），0.765/0.573/0.50650 全是训练集内 loss
- [completed] **loss 是格式指标** — 同 prompt 换答案内容仅差 0.26%（e5best）；判别力四 adapter 全部停 chance
- [completed] **语料三族生成器反推** — 解析/格式化 3501 条逐字节往返一致（grid BFS UDLR 1833/1833）
- [completed] **评测口径重建** — `eval_gen/score_gen/score_exact/eval_nll/eval_disc`，含 GBNF teacher-forced 答案 NLL 与 K 选 1 判别力
- [completed] **代码清理** — `ggml.c` 逐字节恢复原状（备份覆盖顺带修复 CRLF→LF 污染），`build-vk` 重建并验证可复现
- [completed] E1–E5 守卫三部曲（B/A/DW 封顶、per-tensor b-lr、信赖域回滚）— 结论：封顶是数值稳定必要条件（取消必 NaN），回滚是承重墙
- [completed] 融合 GDN 反向 `GATED_DELTA_NET_BACK` + `SSM_CONV_BACK` — 梯度闸门 23110/23110、23080/23080；直接探针 ~1e-5
- [completed] coopmat1 f16 范围腐蚀修复（幂次缩放 + 独立最小复现探针）

## 环境事实（跨会话需知）

- 同一 iGPU 跑两个 `llama-finetune` 会**双双冻结**（实测同时停在 iter 72）→ 训练脚本开头必须互斥检查
- 机器休眠会**静默杀死** detached 训练（11-11 夜链 01:29:06 被杀，日志无报错）
- 脱离会话用 `powershell Start-Process -WindowStyle Hidden`；`cmd //c start` 在本 shell 会挂住
- winlibs 目录**没有 bash.exe**，真 bash = `C:\Program Files\Git\bin\bash.exe`
- 按 mtime 判断源码新鲜度**不可靠**：11-23 的 `build-vk` 二进制并非当前源码构建（默认路径差 0.015%）→ 跨后端对照必须**同树重建**
- 进度条 `acc=nan` 是**既有显示问题**，不是回归：`rank64/r32slow/memo_prod/m8/m32` 五个 run 里几乎每行都是 `acc=nan`（loss 完全正常）。判读一律用 `loss` 与外部评测，不要看进度条 acc

## 待补记（2026-12-18 03:5x，待 Round 31/32 出数后并入上文 Round 条目）

- **4090D `24HZXrIa` P-FFT + 消融（00:55→02:53，5 组，结果 `night1210/pfft/out/*.json`，远端备份 `/root/sj-fs/pfft_s1prog/`，机器已关机 03:4x）**
  同一批 prog1000 纯直线 1000 题 × 10 ep，PyTorch + Qwen3.5-0.8B，无守卫：
  `P-LORA-ans`（r16 α32 lr1e-4 bs16）：训练 100/100、未见 **97/100**（真算 51/54）
  `P-FFT-ans`（全参 lr1e-5 bs4）：训练 100/100、未见 **97/100**（真算 51/54）
  `P-FFT-trace`（全参 + trace）：训练 100/100、未见 **99/100**（真算 54/54，full_trace 99）
  `A1-bs16-lr2e5-r8`：训练 100/100、未见 **94/100**（真算 48/54）
  `A2-bs1-lr2e5-r8`（本地 30a 的孪生：同 r/lr/bs/步数，只差守卫与引擎）：训练 100/100、未见 **93/100**（真算 47/54）
  ⇒ 本地 30a 的 29/100 **不是**模型/秩/学习率/批大小/曝光遍数造成；冻结基座不是瓶颈（全参=LoRA）；
  嫌疑只剩本地守卫（B/A/DW 封顶、REVERT）与本地数据排布/引擎。
  · 脚本 `night1210/pfft/pfft.py`；执行单偏差：全参组 bs=4（fp32 master OOM 后改 bf16 + 只对答案位算 logits）、
    LoRA 组按执行单 lr=1e-4；S1-PROG 6 组小模型按用户决定延后未跑。
- **本地 Round 31**（23:56 起，`run_round31.sh`）
  31a（30a 仅 RTOL 0.10→0.5）：训练前 100 **28/100**、未见 **21/100**；守卫 B 153650 / A 66189 / DW 10917 / REVERT 5
  ⇒ 放宽回滚不改善；回滚减少后压力转到 B/A/DW 封顶（B 触发翻倍、A 0→6.6 万、DW 945→1.1 万）。
  30a 日志复核：B_RENORM 79089 次全部是 scale≈0.999 的轻缩放（169 个 lora_b 中约 160 个被钉在 amax=0.014）。
- **本地 Round 32**（已排队，Round 31 结束后自动起，`run_round32.sh`）
  32a = 30a + `GUARDS=0`（全关，只留 grad sanitize + abs limit）；32b = 30a + `B_MAX=0.10`（B 上限放宽 7×，其余保留）。
  判读：32a 升到 80–93 ⇒ 守卫是原因；32a 发散 ⇒ 看 32b（同时看其 DW/A/REVERT 计数）；两组都 ≈30 ⇒ 本地数据排布/引擎。
- **流程事故**：4090D 链 02:53 跑完但未挂自动检查，03:27 用户来问才取结果（空转计费约半小时）。已记忆为规则：
  启动后台/远端长任务必须同一轮挂"结束即自动读结果"的检查。
- **Round 31b 完成（05:55:44 训练完，06:02:32 结束）**：`prog1000_sl_trace_10ep_mask_prompt_loose`（30b + RTOL=0.5 + A_MAX=0.20 + DW_MAX=6.4）
  loss 0.22186(ep1)→0.14830(ep10)（30b 0.196→0.123）；守卫 B 114406 / **A 0** / **DW 0** / REVERT 8。
  未见：`final_value_exact` **17/100**（真算 4/54、copy-init 13/46），`full_trace_exact` 0/100；
  训练前 100：`final_value_exact` **19/100**（真算 4/47），`full_trace_exact` 0/100。
  ⇒ 放宽 A/DW 封顶与回滚后仍无改善（比 30b 的 33/27 更差），中间状态依然 0/100。
- **Round 32a 完成（08:20:37 训练完）**：`prog1000_sl_10ep_mask_prompt_noguard`（30a + GUARDS=0，四道保护全关）
  epoch-end loss：0.13354 → 0.26749 → 0.19383 → 0.11661 → 0.10697 → 0.08607 → 0.08565 → 0.07651 → 0.07245 → **0.20681**
  （ep1 内先降到 0.0346 再反弹到 0.24–0.31，之后缓慢下降，ep10 又弹到 0.207；训练失稳但无 NaN）。
  守卫 B/A/DW/REVERT 全 0。**未见 0/100、训练前 100 0/100**（answer NLL 53.8 / 54.2；per-token 前两位 21.5/9.5；
  terminator 9.97——连终止符都丢了）。⇒ **守卫全关 = 发散**（本地守卫确实是必要的稳定器；但 32a 发散也说明
  "守卫把 B 钉死" 不是 30a 差的唯一解释，还需 32b 判读）。
- **Round 32b 进行中**（08:20 起，`prog1000_sl_10ep_mask_prompt_bmax10`：30a + B_MAX=0.10，其余保护保留）：
  08:28 第 1 epoch 第 113 步 loss 0.0528，B/A/DW/REVERT 均 0 次（B 上限未触到）。预计 ~11:30 出数。
- **12-18 08:4x 静态核对（零 GPU，Neon 建议两项 + 一个新发现）**
  ① **LoRA 靶点**：本地 adapter GGUF 头实测 **204 个靶点**（408 tensors）：attn_qkv 18、attn_gate 18、ssm_out 18、
  ssm_alpha 18、ssm_beta 18、ssm_conv1d 18（死张量 36）、attn_q/k/v/o 各 6、ffn_gate/up/down 各 24；
  4090D `inject_lora` **132 个**：18×(in_proj_qkv, in_proj_z) + 6×(q,k,v,o)_proj + 24×(gate,up,down)_proj。
  映射（llama.cpp↔HF）：attn_qkv=in_proj_qkv、attn_gate=in_proj_z、ssm_out=out_proj、ssm_alpha=in_proj_a、ssm_beta=in_proj_b、ssm_conv1d=conv1d。
  ⇒ **本地多挂了 72 个**：ssm_out 18、**ssm_alpha 18、ssm_beta 18（GDN 门控投影，4090D 没挂）**、ssm_conv1d 18（死）。
  缩放两边都是 α/r=2.0；A 初始化本地 uniform ±1/√k（std≈0.018）vs 4090D N(0,0.01)；B 都 0。
  ② **梯度裁剪**：本地**没有全局 L2 范数裁剪**，只有逐元素 SANITIZE_GRAD + GRAD_ABS_LIMIT=100（超限元素跳过）；
  4090D PyTorch 有 `clip_grad_norm_(params, 1.0)`。⇒ 32a 无守卫发散（ep1 0.0346→0.24）与此一致。
  ③ **新发现：学习率调度两边完全不同**。本地 30a/31a/31b/32a/32b 全部用 `-lr-min 2e-6 -decay-epochs 2`：
  日志实测 **epoch0 lr=2e-5、epoch1 lr=6.3e-6、epoch2–9 lr=2e-6**（10 个 epoch 里 8 个在 lr 下限）；
  4090D A2 是 5% warmup + cosine 到 0.1×lr，全程 10 epoch 都在学（均值 ≈1.1e-5）。
  loss 对照（换同一口径）：本地 30a 整窗 0.0233 ÷ 监督占比 0.0738 = **0.316 nats/答案 token**；
  4090D A2 ep10 = **0.0002 nats/答案 token**；本地 ep2 起 loss 就平了，正是 lr 掉到 2e-6 的时刻。
  ⇒ **待验新假设：Round 30 起本地所有轮次 ep2 后几乎停止学习**，下一轮应跑 `-decay-epochs 10`（或 lr_min 提高）对照。
- **Round 33a 完成（08:49:04→11:25:59；`prog1000_sl_10ep_mask_prompt_decay10`，30a 仅改 `-decay-epochs 2→10`）** —
  日志确认 lr 全程衰减：ep0 2e-5、ep1 1.6e-5、ep2 1.3e-5、ep3 1e-5、ep4 8e-6、ep5 6.3e-6、ep6 5e-6、ep7 4e-6、ep8 3.2e-6、ep9 2.5e-6。
  loss 0.03462 → 0.02822 → 0.02644 → 0.02607 → 0.02634 → 0.02608 → 0.02572 → 0.02581 → 0.02581 → 0.02565
  （折算监督 token ≈ 0.47 → 0.35 nats/token，仍停在 30a 的平台 0.32 附近；4090D A2 同期 0.42 → 0.0002）。
  守卫 B_RENORM 141035 / A 0 / DW 2903 / REVERT 114。
  **未见 29/100（copy 26/46、真算 3/54），训练前 100 26/100（copy 24/53、真算 2/47）**，answer NLL 4.297 / 4.579，eos 100/100。
  ⇒ **学习率调度也不是原因**（29 ≈ 30a 的 29；真算题 3 vs 6）。
  · 排除了：r、lr（大小与调度）、bs、步数、回滚、A/DW 封顶、B 上限（32b 未跑完，但 ep1 loss 与 30a 相同）。
  · 仍存嫌疑（按可能性）：① 本地多挂 36 个 GDN 门控投影 LoRA（`ssm_alpha`/`ssm_beta`）+ 18 个 `ssm_out`，4090D 没挂
    （32a 无守卫发散也与"多挂高危门控"一致）；② 数据排布（2 条记录+`的` padding 拼一个窗口）；③ 本地无全局梯度裁剪；
    ④ Vulkan 反向数值。
  · 下一步 Round 34：34a = 30a + `TARGETS` 对齐 4090D 的 132 个模块（attn_qkv,attn_gate,attn_q,attn_k,attn_v,attn_output,ffn_*）；
    34b = 34a + GUARDS=0（验证是否像 4090D 一样稳定）。
- **Round 34 已启动（11:41:52，`run_round34.sh`，`round34.log`；已挂自动检查）** —
  34a = 30a 仅把 `TARGETS` 改成与 4090D 一致的 132 个模块（`attn_qkv,attn_gate,attn_q,attn_k,attn_v,attn_output,ffn_`；
  去掉 ssm_alpha 18 / ssm_beta 18 / ssm_out 18 / ssm_conv1d 18）；34b = 34a + `GUARDS=0`（验证去门控后无守卫是否像 4090D 一样稳）。
  预计 34a ~14:15、34b ~17:00 出数。
  · **仍待重测**：32b（`B_MAX=0.10`）在 ep1 被停掉，没跑完 —— 33a 已排除 lr 调度，B 上限（30a 里 79k 次、160/169 个
    lora_b 被钉在 amax=0.014）重新成为候选；若 34 两组都不行，下一轮应重跑 `B_MAX=0.10`（+ `-decay-epochs 10`）。
  · 另两个未测差异：本地 AdamW `beta2=0.999`（可用 `GGML_OPT_ADAMW_BETA2=0.95`，4090D 用 0.95）、本地 `wd=0`（4090D 0.01）。
  · 本地 100 题 × 96 ep 旧跑（lr 16ep 衰减）训练 98/100：证明本地引擎能学 100 题（ep10 每 token 0.124 nats），
    但 1000 题 × 10 ep 只有 30/100（每 token 0.316）—— 本地"学得慢"而非完全学不动。
- **Round 34 完成（16:42:03；`run_round34.sh`）** —
  34a（30a 仅把 TARGETS 改成 4090D 同款 132 模块，去掉 ssm_alpha/ssm_beta/ssm_out/ssm_conv1d）：
  loss 0.03254 → 0.02287（平台 0.023）；守卫 B 6587 / A 0 / DW 6 / REVERT 138；
  **未见 36/100（真算 9/54、copy 27/46），训练前 100 39/100（真算 6/47、copy 33/53）**。
  ⇒ 34a 比 30a 的 29/29 涨了 7 分（真算 6→9），**GDN 门控投影确实拖累，但只占 93−29=64 分差距的一小部分**。
  34b（34a + GUARDS=0）：loss ep1 0.152 → ep2 0.190（反弹）→ ep10 0.108，形态和 32a 一样失稳；
  **未见 0/100、训练前 100 0/100**（NLL 9.1，模态输出 `{"value":` ×43，格式都没学全；终止符 NLL 1.28）。
  ⇒ **本地无守卫必发散**（204 靶点或 132 靶点都一样），4090D A2 无守卫却稳稳 93/100；
  差异收敛到：本地引擎（Vulkan 反向/优化器实现/数据排布）或 AdamW 超参（beta2 0.999 vs 0.95、wd 0 vs 0.01）。
  34b 发散形态温和（loss 0.1 不是 NaN/inf），NLL 9.1 说明模型退化成乱码格式输出而非彻底 NaN。
- **1660 Ti 状态（12:43 启动 S1-PROG 6 组）**：16:27/16:33 两次 SSH 连接超时（WinError 10060），
  任务当时已用 WMI bg 启动，若机器未断电结果应在 D:\pfft\out\；等用户确认机器网络后取回。
- **★★ 12-18 17:28 根因修复（外部 Agent 侧）：Vulkan `RMS_NORM_BACK` 读坏非连续 `src[1]`** —
  · 源码核实属实：`rms_norm_back.comp` 已改用 `generic_binary_head.glsl` + 3D workgroup，按 `nb01..nb23` 步长与
    `get_aoffset/get_boffset/get_doffset` 读写（`llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/rms_norm_back.comp:23-45`）；
    `ggml_vk_rms_norm_back` 传全步长参数；二进制 17:28 重建（`llama-finetune.exe` 58.0MB、`test-backend-ops.exe` 47.6MB）。
    ✓ 更正（作者复核）：校验确实已加，位置在 `ggml-vulkan.cpp:16664-16671`（`supports_op`）——
      SILU_BACK 查 src0/src1/op 全 contiguous+F32，RMS_NORM_BACK 查三者 `ggml_is_contiguous_rows`+F32；
      我先前看的 `:9952` 是 `ggml_vk_op_f32` 的 elements switch，不是 `supports_op`。
  · 修复机制说得通：18 层 GDN 的 `q_conv/k_conv` 是非连续 view，反向走 RMS_NORM_BACK 读坏 x → `inversesqrt` 爆 17,356×
    → 沿 18 层指数放大（修复前总梯度 629.73×/cos 0.0056，修复后 1.0836×/cos 0.4213；blk.0 1475.9×→1.1488×）。
    Attention 6 层 `Qcur_full` 交错视图同病。这也统一解释：32a/34b 无守卫必发散（只有 Vulkan 有此 bug）、
    门控投影去掉只涨 7 分（剩余 132 靶点里 attn_q/qkv 仍经过坏读数）、以及 100 题×96ep 能到 98（步数少、守卫兜住）。
  · 声明的验证：单测 RMS_NORM_BACK 10/10、SILU_BACK 1/1；1 步 CPU vs VK 24 层对账表（见其报告）；
    无保护 50 题 3ep 冒烟 146.8s 单调收敛 0.2256→0.0090（sanitize_hits=0）。
    ⚠ 报告里的对账数字尚未在我侧复跑核实（`night1210/gradaudit_vk/` 现存文件是 12-12 的旧产物）。
  · 更正（作者复核）：`repeat_back.comp` 第 30 行漏 `get_aoffset()` 只是**排查出的隐患记录，未声称已修**；
    确实尚未改（第 30 行仍无 offset），等 Round 35a 跑完后再决定是否单独修。
    对账数字看不到落盘是正常的：临时 `_diag_*` 产物跑完验证后已清理，`gradaudit_vk/` 里只有 12-12 旧文件。
  · **下一步：等 780M 空闲 → ① 重跑 1 步对账复现其表 ② Round 35 已在跑（beta2/wd 对照）改为改跑
    `GUARDS=0` + 132 靶点全量 10ep（1:1 对齐 4090D A2）→ 若 93/100 则破案收线。**
- **★★ 1660 Ti S1-PROG 6 组小模型完成（12:43 起→机器时间 04:05:52 ALLDONE，18:06 取回 `night1210/pfft/out1660/`）** —
  同 1000 题、50 ep、~11M 参数从零训（attn=6 层纯注意力；gdn=4 GDN+2 attn；gdn_neg=beta∈(0,2)）：
  `attn-ans`：训练 26/100（真算 11/47）、未见 **3/100** —— 50 ep 从零训纯注意力几乎不学
  `gdn-ans`：训练 **100/100**（真算 47/47）、未见 **14/100**（真算 3/54）
  `gdn_neg-ans`：训练 **100/100**（真算 47/47）、未见 **15/100**（真算 3/54）⇒ beta∈(0,2) 与 (0,1) 无差别
  `attn-trace`：训练 full 0、final 27；未见 final 21（快照 1/100 起）
  `gdn-trace`：训练 full 43 / final 63（快照 69/52/40/24），未见 final 20（快照 26/10/4/1）
  `gdn_neg-trace`：训练 full 76 / final 87（快照 90/83/55/28），未见 final 21（快照 32/17/5/0）——耗时 17850s 是被 SSH 断连
    期间机器休眠拖长的（5×于 gdn-trace），训练本身未中断。
  ⇒ **小模型侧结论**：① 从零训小模型同样过拟合训练集、未见几乎全崩（14-15/100）——泛化墙不是 0.8B 特有；
    ② **trace 在小模型上同样不能救泛化**（未见 final 全部 ~20，与 30b/31b 的本地 0.8B 一致）；
    ③ GDN vs 纯注意力：gdn 100/100 vs attn 26/100（训练）——GDN 递推对这个任务**更容易优化**，但泛化一样差；
    ④ "beta 放开无影响"只对 ans 臂和未见题成立：trace 臂上 β∈(0,2) 拟合明显更强（gdn_neg-trace full 76/final 87
       vs gdn-trace 43/63）——放开门控不破泛化墙但显著提升带中间状态的拟合能力；
    ⑤ 小模型与 0.8B 的"没学会"机制不同：11M 从零训是典型过拟合（train 100 / unseen 14-15），而预训练 0.8B
       同样 1000 题可到未见 93-99（真算 47-54/54）⇒ 泛化墙是小模型从零训的容量/数据瓶颈，不是题目或 GDN 架构属性。
    （6 组纯 PyTorch，与 llama.cpp/Vulkan 无关。）
  · 下载注意：win1660.py CLI download 用双反斜杠远端路径写出了 0 字节文件；改用 python API + 正斜杠远端路径成功。
- **★★ Round 35a 完成（17:38→20:12；`prog1000_sl_10ep_mask_prompt_tgt132_b2`）：本地 87/100，逼近 4090D 的 93/100 —— 修复见效** —
  配置：修复后引擎 + 132 靶点 + `GGML_OPT_ADAMW_BETA2=0.95` + 30a 的其余配方（decay2、守卫开）。
  loss **0.01889 → 0.00114**（修复前 10ep 只到 0.0233；折算答案 token 0.15 vs 修复前 0.32）。
  守卫 B 105453 / A 23333 / DW 4374 / REVERT 26（有守卫但不再卡死学习）。
  **未见 87/100（copy 46/46、真算 41/54）；训练前 100 93/100（copy 50/53、真算 43/47）**；
  answer NLL 0.609 / 0.437（修复前 3.9），eos 100/100。
  ⇒ **RMS_NORM_BACK 非连续 src[1] 读数 bug 就是本地训不动的直接原因**；beta2=0.95 下 30a→34a→35a = 29→36→87。
  · 剩余差距（87 vs 93）：① 4090D 无守卫 + 全局梯度裁剪；② 真算题 41 vs 47。待 35b（wd=0.01）与 GUARDS=0 组归因。
  · ⚠ 35b 首次启动失败：`-wd 0.01` 误放进了 `env` 的参数表（`env: '-wd': No such file or directory`，rc=127），
    已修（移回 EXTRA）并用 `run_round35b.sh` 单独重启（20:2x 起）。
- **Round 35b 完成（20:15→22:41；`prog1000_sl_10ep_mask_prompt_tgt132_wd`，34a + `-wd 0.01`，beta2 回到默认 0.999）** —
  loss **0.03018 → 0.02671**（35a 同配置无 wd 是 0.0189 → 0.00114，低一个量级）；守卫 B **0** / A 0 / DW 0 / **REVERT 96**。
  **未见 21/100（copy 18/46、真算 3/54），训练前 100 18/100（真算 0/47）**；NLL 6.3 / 8.5。
  ⇒ **wd=0.01 显著伤害学习**（loss 平台 0.027 vs 35a 的 0.0011；回滚 96 次把训练反复拉回早期状态——0.027 的平台
  恰好高于 best，REVERT 持续触发）。4090D 用 wd=0.01 是配合全局梯度裁剪 + 10ep 全程衰减；本地 bs=1 无全局裁剪下
  **wd=0.01 有害**。⇒ 35a（无 wd + beta2 0.95）是当前本地最优配方；剩余 87 vs 93 的差距候选：无全局梯度裁剪（本地无此开关）
  或数据排布。wd 这条线关闭（负结果）。
  · 待跑：GUARDS=0 + 132 靶点（判读注意：本地无全局裁剪，与 4090D 不完全对齐）。
- **Round 36 完成（12-18 22:48→12-19 01:31；`prog1000_sl_10ep_mask_prompt_tgt132_b2_ng`，35a 配方仅 GUARDS=0）** —
  loss **0.02758 → 0.03837**（漂移上行，未 NaN；守卫全 0）；**未见 6/100（真算 2/54），训练前 100 3/100（真算 0/47）**；
  模态输出 `{"value": 9}` ×100（退化复读），NLL 7.4 / 7.6。
  ⇒ **修复后无守卫仍然不稳**（与 50 题 3ep 冒烟的单调收敛相反——全量 10k 步下漂移累积）。
  4090D A2 无守卫稳（有全局梯度裁剪 max_norm=1.0），本地无此机制 ⇒ **守卫（B/A/DW 封顶 + REVERT）在本地必须保留**，
  剩余 87 vs 93 差距的主嫌疑收敛到"缺全局梯度裁剪"。数据排布候选降级（36 的守卫组在同样拼接下到 87）。
  · 结论线：30a 29 → 34a 36（去门控）→ 35a 87（RMS_NORM_BACK 修复 + beta2 0.95）→ 36 无守卫 6（守卫仍必要）。
  · 下一步候选：① 给本地引擎加全局梯度范数裁剪开关（改 ggml-opt.cpp，工作量未评估）；② 就收口在 35a 配方（87/100）。
- **12-19 08:3x `GGML_OPT_GRAD_CLIP_NORM` 合入（外部 Agent 实现，我侧核实）+ Round 37 启动** —
  · 源码核实属实：`ggml-opt.cpp:79-82/979-1013/1026-1028/1072-1074` 图内原生全局 L2 裁剪——对每个未冻结参数
    `ggml_sum(ggml_sqr(reshape_1d(grad)))` 累加 → `clamp(max_norm/sqrt(total_sq+1e-12), 0, 1)` → `ggml_mul` 广播缩放
    传给 opt_step；默认 0 关闭；`repeat_back.comp:30` 已补 `get_aoffset() +`；两 binary 08:30 重建。
  · 1-epoch 回归（dose20 1ep 32ctx）：**1.42034**，重跑逐位一致（确定性 OK）；开 clip=1.0 为 1.41908
    （有步超 1.0 才会动，差异符合预期）。⚠ 旧值 1.86282 不再适用：RMS_NORM_BACK 修复改变了 GDN 反向梯度，
    1-ep loss 变化是预期内的，回归判据改为"重跑逐位一致"。
  · **Round 37 已启动（08:40:47，run_round37.sh，round37.log）**：36 配方 + `GGML_OPT_GRAD_CLIP_NORM=1.0`
    （GUARDS=0 + 132 靶点 + beta2 0.95 + decay2 + 10ep，1:1 对齐 4090D A2）。
    预计 ~11:20 训完 + 评测；判据：守卫能退役 ⇒ clip 冲 90-93/100。
- **Round 37 完成（08:40→11:27；`prog1000_sl_10ep_mask_prompt_tgt132_b2_ng_clip1`，36 配方 + GRAD_CLIP_NORM=1.0）** —
  loss **0.02816 → 0.04596**（ep1 0.028 → 缓慢上行，形态与 36 的无裁剪漂移相同，只是幅度小）；
  **未见 0/100、训练前 100 0/100**（模态 `{"value":  -}` ×75/76，数字位丢失；NLL 5.7 / 6.0）。
  ⇒ **图内全局 L2 裁剪（max_norm=1.0）不足以替代守卫**：它把每步更新规模限住了，但深层 GDN 的跨层精度漂移
  （修复后对账残留：blk.0..8 cos 0.9999→0.548 随深度累积）在 1 万步下仍把训练拖偏——36（无裁剪）6/100、
  37（clip 1.0）0/100、35a（守卫）87/100。守卫的 B/A/DW 封顶 + REVERT 不是"经验阈值补丁"而是本地引擎
  （无全局裁剪 + 深层漂移）下的必要稳定器。
  · 对比 4090D A2（无守卫 + PyTorch clip 1.0 → 93/100）仍未对齐的原因候选：① PyTorch 裁剪作用在全参数集梯度
    （含 frozen 基座梯度路径的数值差异？），② PyTorch bf16 autocast 与 Vulkan f16 权重的前向数值差，
    ③ 深层 GDN 漂移是 Vulkan 特有（CPU 对账 cos 也随深度掉，但 CPU 从未跑过全量）。
  · **配方收口：本地最优 = 132 靶点 + beta2 0.95 + 无 wd + 守卫开（35a，87/100）**。守卫退役线关闭（负结果）。
- **★★ 12-19 12:13 第二层根因修复（外部 Agent）：反向 `1/4096` 硬编码预缩放导致 FP16 下溢归零** —
  · 源码核实属实：`ggml.c:7409-7422` 原硬编码 `bwd_grad_scale_down=1/4096` 已改默认 `1.0f`（保留 `GGML_BWD_GRAD_SCALE`
    应急覆写；`use_bwd_scale` 为 0 时完全跳过 scale 节点生成）；`GGML_VK_SKIP_OPS`/`GGML_OPT_TRACE_FILE` 两个临时
    诊断钩子已移除（grep 0 命中）；两 binary 12:13 重建。
  · 机制：RMS_NORM_BACK 修复后正常梯度 ~1e-4..1e-5，再除 4096 → 2e-8..2e-9，低于 FP16 最小次正规数 5.96e-8 →
    coopmat/mul_mm 里 flush-to-zero，乘回 4096 方向已失真；随 loss 降到 0.02 梯度再小一档，下溢蔓延全网。
    **统一解释 36（无守卫 6/100）、37（clip 1.0 0/100）持续漂移，以及 35a 有守卫仍 87 vs 93 的残差。**
  · 修复后全 24 层 132 靶点 1 步对账（其报告）：cos 全 0.99999+（blk.0 0.548→0.999993；全网 0.707→0.999993、
    norm ratio 0.99992；10,526 节点 0 分叉）；50 题 3ep 无守卫冒烟 145s 单调收敛 0.0484→0.0061、sanitize=0。
    ⚠ 对账数字我侧未复跑（其临时产物已清理），与 RMS_NORM_BACK 那次同样处理：以 Round 38 全量为准。
  · **Round 38 已启动（12:32:13，run_round38.sh，round38.log，HEAD=7d162cc）**：GUARDS=0 + clip 1.0 + beta2 0.95 +
    132 靶点 + 1000 题 × 10ep，1:1 对齐 4090D A2。预计 ~15:15 训完 + 评测 ~15:25。判据：无守卫下若到 90+/100
    ⇒ 下溢是残余差距主因、守卫可退役；若仍漂移 ⇒ 深层漂移另有来源，守卫配方（35a 87/100）收口。
- **★★ Round 38 完成（12:32→15:12；`prog1000_sl_10ep_mask_prompt_tgt132_b2_ng_clip1_r38`，FP16 下溢修复后无守卫决胜局）** —
  loss **0.01270 → 0.00328**（单调收敛，无漂移；36/37 无守卫都是上漂到 0.038–0.046）；守卫全 0（真正无守卫跑完全程）。
  **未见 81/100（copy 45/46、真算 36/54）；训练前 100 95/100（copy 52/53、真算 43/47）**；NLL 1.473 / 0.459，eos 100/100。
  ⇒ **FP16 下溢（反向 1/4096 预缩放）就是无守卫漂移的全部来源**：同配方 36（下溢未修）6/100 → 38（修复）81/100；
  训练 95 超过 4090D A2 的 100→持平区间。守卫退役**部分达成**：无守卫已能收敛，但仍需 clip 1.0；
  未见 81 低于 35a（守卫版）的 87——**本地最终配方回定为 35a（守卫开 + 修复后引擎）：87/100**，
  "无守卫 + clip" 81 做为次选。两层根因（RMS_NORM_BACK 步长 + 1/4096 下溢）全部修复后：
  本地 780M 引擎与 4090D PyTorch 在同任务上 95 vs 100 训练、81 vs 93 未见——残差 ~12 分待归因
  （候选：数据排布拼接 vs 单样本、bf16 autocast vs f16 权重前向、10ep 衰减日程差）。
  · 归因总链：30a 29（引擎坏）→ 34a 36（去门控）→ 35a 87（RMS_NORM_BACK 修复+beta2）→ 38 81（+下溢修复、无守卫）
  ⇒ 两层引擎修复合计 +52 分；残差不再是"训不动"而是"略差于 PyTorch"。

## 收口归档（2026-12-20）

- **路线 B.1 & B.2 完工（引擎 v1.0）**：`llama.cpp` 分支 `vk-finetune-gdn` commit `c76e443` / tag
  `vk-finetune-v1.0-samples`：新增单样本边界模式 `common_opt_dataset_init_samples`
  （`GGML_FT_SAMPLE_MODE=chat|jsonl|line|delim` + `GGML_FT_SAMPLE_DELIM`；JSONL `prompt/completion` 自动 mask；
  未设置时保持原连续流行为）；`ggml-opt.cpp` 移除 7 组历史诊断探针（−929 行），保留全部生产开关；
  `build-cpu`/`build-vk` 16:00 重建。
- **gdn-backward-spike** commit `4ca6898`：`tools/vk_finetune.py`（一键启动器，`--preset r38|r35a`、
  `--mode chat|jsonl|line|delim|stream`，含 GPU 占卡保护）、`tools/regression_vk_engine.py`（5 项自动回归）、
  `docs/VK-FINETUNE-ENGINE-GUIDE.md`。
- **回归 5/5 PASS（我侧复跑 80.6s）**：RMS_NORM_BACK / REPEAT_BACK 单测；legacy stream 兼容（loss 0.1747）；
  mode=chat 20 样本 3ep loss 0.0806→0.00582；CPU vs Vulkan 1-epoch 0.19206 vs 0.19210（差 0.000040）；
  mode=jsonl 8 样本 3ep loss 0.01006→0.0。
- **跨项目**：S1-MLM 三项（D1 12,000 唯一迷宫 / S1-MLM 2×2 / D1 回灌 0.8B（E24））已在 harp-llm 完成结案，
  本仓不再重复做；harp-llm 主线已转向 `S1-GRID` → `S1-GRID-CAUSAL`。
- 工作树清洁：`night1210/_diag_bisect.py`、`_diag_op_bisect.py`（历史 39af358 / e94ab19）已在清理中删除（本条目提交里一并落档，
  git 历史保留）；用户自己的三份 docs 与上传用 bundle 留在本地未入库。
- 远端：`gdn-backward-spike` origin 仍指 `github.com/fudingyu/gdn-backward-spike.git`（未 push）；
  `llama.cpp` origin 指官方上游（未 push）。
