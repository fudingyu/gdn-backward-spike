# EXEC-REPORT：任务 A — 冻结转置缓存默认预算 1024 → 1536

执行时间：2026-11-20。执行者：执行 Agent（按 EXEC-MANUAL-next-optimizations.md §2）。
工作区：`C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp`（未提交）。
备份：`gdn-backward-spike/recover/budget1536/`（ggml.c.pre + md5.txt）。

## 0. 结论

任务 A 三条验收全部通过。改动为单行默认值 + 两行注释（加法式，未触碰任何 LSA 相关行）。

| 验收项 | 门禁 | 结果 |
|---|---|---|
| 1a 默认无 env 5ep | md5 == `3136a022…` | **逐位一致** ✓ |
| 1b 缓存开 + stats 5ep | materialized=149、稳态 149/149 hits、无 OOM、md5 一致 | **全部满足** ✓ |
| 2 回归 | CONT / OUT_PROD 套件通过 | 2/2 backends passed，OK ✓ |
| 3 备份 | 改前备份到 recover/budget1536/（.pre + md5） | ✓ |

## 1. 改动

文件：`ggml/src/ggml.c`，函数 `ggml_tcache_read_env()`（原 7125 行，无行号漂移）。

```c
// 1536 MB caches all 149 frozen transposes (1417 MB) on the 780M 7.93 GiB
// heap with no OOM; set GGML_CACHE_FROZEN_TRANSPOSES_MAX_MB=0 to disable for c=512.
size_t max_mb = 1536;   // was 1024
```

改前 md5（ggml.c）：`1964b937909933fdf6c0e1e001fc0433`（备份 `recover/budget1536/ggml.c.pre`）。

## 2. 实测证据

### 2.1 改前基线复现（旧二进制，默认无 env，5ep）
- loss：0.16780 / 0.15815 / 0.14929 / 0.13196 / 0.10950（与手册权威基线逐位一致）
- 适配器 md5：`3136a02269be43e62d2a5b6fd49aeec6`
- 日志：`run_pre1536_5ep.log`

### 2.2 验收 1a：改后默认无 env（缓存关，新默认值）
- loss：0.16780 / 0.15815 / 0.14929 / 0.13196 / 0.10950（逐位一致）
- 适配器 md5：`3136a02269be43e62d2a5b6fd49aeec6` ✓
- 日志：`run_post1536_default_5ep.log`，产物 `out_post1536_default.gguf`

### 2.3 验收 1b：`GGML_CACHE_FROZEN_TRANSPOSES=1 GGML_CACHE_FROZEN_TRANSPOSES_STATS=1`
stats 计数（每次 graph compute 后一行）：

| build | materialized | entries | valid | bytes | hits（累计） | misses（累计） |
|---|---|---|---|---|---|---|
| 1（首算） | 149 | 149 | 149 | 1417.0 MB | 0 | 149 |
| 2 | 0 | 149 | 149 | 1417.0 MB | 149 | 149 |
| 3 | 0 | 149 | 149 | 1417.0 MB | 298 | 149 |
| 4 | 0 | 149 | 149 | 1417.0 MB | 447 | 149 |
| 5 | 0 | 149 | 149 | 1417.0 MB | 596 | 149 |

- 首 build 全量准入 **149/149**（bytes=1417.0 MB，对比旧预算 1024 只装 89 个）；其后每 build 增量 hits=149、misses 不再增长 ⇒ **稳态 149/149 全命中** ✓
- **无 OOM**：c=256 训练 5ep 正常结束、适配器正常保存
- loss 轨迹与 md5：`3136a022…` 逐位一致 ✓
- 日志：`run_post1536_cache_5ep.log`，产物 `out_post1536_cache.gguf`

### 2.4 验收 2：回归套件
```
$ test-backend-ops test -o CONT     -b Vulkan0 → 2/2 backends passed, OK (EXIT=0)
$ test-backend-ops test -o OUT_PROD -b Vulkan0 → 2/2 backends passed, OK (EXIT=0)
```
日志：`test_CONT_1536.log`、`test_OUT_PROD_1536.log`。构建日志 `build_budget1536.log`（EXIT=0，仅有既有 warning）。

## 3. 注意事项 / 与手册措辞的差异（如实记录，未强行改代码）

1. **stats 打印需显式开缓存**：`ggml_frozen_transpose_cache_after_compute()` 开头 `if (!enabled || backend == NULL) return;`，缓存默认关。手册验收 1 把"默认无 env md5"与"stats 显示 149"写在同一条，实测需拆成两次运行：1a 纯默认验 md5，1b 加 `GGML_CACHE_FROZEN_TRANSPOSES=1 ..._STATS=1` 验计数。两次 md5 一致，缓存零数值影响再次得到证明。
2. **`GGML_CACHE_FROZEN_TRANSPOSES_MAX_MB=0` 不能禁用缓存**：`ggml_tcache_read_env()` 里 `if (v > 0) max_mb = v;`，v=0 时不覆盖，默认预算仍是 1536。手册 §2 注释与 §4.2 任务 C"MAX_MB=0 禁用/显存优先"的写法据此不准确——真正禁用需**不设** `GGML_CACHE_FROZEN_TRANSPOSES=1`（它本就默认关）。我已按手册照抄注释，但在此标注：**任务 C 放行 c=512 时，不要依赖 MAX_MB=0 来禁用缓存，直接不设 `GGML_CACHE_FROZEN_TRANSPOSES=1` 即可**。若要让 MAX_MB=0 语义成立，需另改代码（超出任务 A 一行改动范围，未擅动）。
3. 墙钟不作判据（LSA 进程干扰），本任务全部结论为 md5 / stats 计数器 / 套件级证据。

## 4. 改动文件清单（未提交）

1. `ggml/src/ggml.c` — `ggml_tcache_read_env()` 默认值 1024→1536 + 2 行注释（唯一生产代码改动）

## 5. 备份位置

`C:\MyData\Development\ZCode\gdn-backward-spike\recover\budget1536\`：`ggml.c.pre`（md5 `1964b937…`）+ `md5.txt`。撤销只需逆向 Edit 把 1536 改回 1024 并删两行注释，无需任何路径级回滚。
