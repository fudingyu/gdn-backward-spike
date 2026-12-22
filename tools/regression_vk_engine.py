#!/usr/bin/env python3
"""Fast automated regression suite for the local AMD 780M Vulkan fine-tuning engine.

Verifies:
  1. test-backend-ops on Vulkan0 for RMS_NORM_BACK and REPEAT_BACK
  2. Legacy stream mode backward compatibility (no GGML_FT_SAMPLE_MODE)
  3. Per-sample independent boundary mode: GGML_FT_SAMPLE_MODE=chat (exact count, masking, loss drop)
  4. CPU vs Vulkan 1-epoch parity in per-sample chat mode (deterministic seed, no shuffle)
  5. Per-sample JSONL mode: GGML_FT_SAMPLE_MODE=jsonl ({"prompt", "completion"} auto-masking)
  6. Native BF16 LoRA smoke test (3 steps, 0 NaN + saved LoRA reload eval)
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(r"C:\MyData\Development\ZCode\gdn-backward-spike")
LLAMA_ROOT = Path(r"C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp")
VK_BIN = LLAMA_ROOT / "build-vk" / "bin"
CPU_BIN = LLAMA_ROOT / "build-cpu" / "bin"
MINGW_BIN = Path(
    r"C:\winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3\mingw64\bin"
)
VULKAN_BIN = Path(r"C:\VulkanSDK\1.4.363.1\Bin")

MODEL_PATH = REPO_ROOT / "qwen35-08b-f16.gguf"
MODEL_BF16_PATH = REPO_ROOT / "qwen35-08b-bf16.gguf"
PROG_CORPUS = REPO_ROOT / "night1210" / "prog1000_sl_al.txt"
TARGETS_132 = "attn_qkv,attn_gate,attn_q,attn_k,attn_v,attn_output,ffn_"


def build_env(extra=None):
    env = os.environ.copy()
    path_parts = [
        str(MINGW_BIN),
        str(VULKAN_BIN),
        str(REPO_ROOT),
        str(REPO_ROOT / "vk_finetune_pkg"),
        env.get("PATH", ""),
    ]
    env["PATH"] = os.pathsep.join(path_parts)
    if extra:
        for k, v in extra.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = str(v)
    return env


def ensure_gpu_idle():
    proc = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-Process -Name 'llama*' -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        errors="replace",
        timeout=15,
    )
    busy = [
        line.strip()
        for line in proc.stdout.splitlines()
        if re.search(r"llama-(finetune|server|perplexity)", line, re.I)
    ]
    if busy:
        raise RuntimeError(f"GPU busy with running llama process(es): {busy}")


def run_cmd(cmd, env, cwd=REPO_ROOT, timeout=300):
    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    dt = time.time() - t0
    return proc.returncode, proc.stdout, dt


def parse_epoch_losses(log_text):
    norm = log_text.replace("\r", "\n")
    rows = re.findall(r"data=0*(\d+)/0*(\d+)\s+loss=([-\d.eE+naNinfINF]+)", norm)
    ep = []
    for cur, total, loss_s in rows:
        if cur == total:
            ep.append(float(loss_s))
    return ep


def extract_first_chat_records(src_path: Path, count: int) -> str:
    text = src_path.read_text(encoding="utf-8")
    delim = "<|im_start|>user\n"
    parts = text.split(delim)
    # parts[0] is before first delim (normally empty)
    recs = [delim + p for p in parts[1 : 1 + count]]
    if len(recs) < count:
        raise RuntimeError(f"Expected {count} records in {src_path}, found {len(recs)}")
    return "".join(recs)


def check_backend_ops():
    print("[1/6] Backend ops unit tests (Vulkan0: RMS_NORM_BACK, REPEAT_BACK)...")
    exe = VK_BIN / "test-backend-ops.exe"
    env = build_env()
    for op in ("RMS_NORM_BACK", "REPEAT_BACK"):
        rc, out, dt = run_cmd([str(exe), "-b", "Vulkan0", "-o", op], env, timeout=180)
        passed = rc == 0 and "OK" in out and "FAILED" not in out
        print(f"  - {op}: rc={rc}, time={dt:.1f}s, pass={passed}")
        if not passed:
            print(out[-1500:])
            return False
    return True


def check_legacy_stream(tmpdir: Path):
    print("[2/6] Legacy stream mode backward compatibility (Vulkan)...")
    corpus = tmpdir / "legacy8.txt"
    corpus.write_text(extract_first_chat_records(PROG_CORPUS, 8), encoding="utf-8")
    out_gguf = tmpdir / "legacy8.gguf"

    env = build_env(
        {
            "GGML_FT_SAMPLE_MODE": None,
            "GGML_FT_SAMPLE_DELIM": None,
            "GGML_OPT_MASK_PROMPT": "1",
            "GGML_OPT_SHUFFLE": "0",
            "GGML_OPT_SANITIZE_GRAD": "1",
            "GGML_OPT_GRAD_ABS_LIMIT": "100",
            "GGML_OPT_ADAMW_BETA2": "0.95",
            "GGML_OPT_GRAD_CLIP_NORM": "1.0",
            "GGML_VK_FORCE_F32_ACC": "1",
            "GGML_VK_OUT_PROD_F16": "0",
            "LLAMA_CTX_PAD": "32",
        }
    )
    cmd = [
        str(VK_BIN / "llama-finetune.exe"),
        "-m", str(MODEL_PATH),
        "-f", str(corpus),
        "-c", "96", "-b", "96", "-ub", "96",
        "--epochs", "1", "--val-split", "0",
        "-lr", "2e-5", "-t", "8", "-ngl", "99",
        "--lora-r", "8", "--lora-targets", TARGETS_132,
        "-o", str(out_gguf),
    ]
    rc, out, dt = run_cmd(cmd, env)
    losses = parse_epoch_losses(out)
    san = len(re.findall(r"sanitize", out, re.I))
    ok = (
        rc == 0
        and len(losses) == 1
        and losses[0] == losses[0]
        and losses[0] < 10.0
        and "[common_opt_dataset_init_samples]" not in out
        and out_gguf.exists()
    )
    print(f"  - rc={rc}, time={dt:.1f}s, losses={losses}, sanitize_mentions={san}, pass={ok}")
    if not ok:
        print(out[-1500:])
    return ok


def check_chat_sample_mode(tmpdir: Path):
    print("[3/6] Per-sample mode=chat (20 samples, 3 epochs, Vulkan)...")
    corpus = tmpdir / "chat20.txt"
    corpus.write_text(extract_first_chat_records(PROG_CORPUS, 20), encoding="utf-8")
    out_gguf = tmpdir / "chat20.gguf"

    env = build_env(
        {
            "GGML_FT_SAMPLE_MODE": "chat",
            "GGML_FT_SAMPLE_DELIM": None,
            "GGML_OPT_MASK_PROMPT": "1",
            "GGML_OPT_SHUFFLE": "1",
            "GGML_OPT_SANITIZE_GRAD": "1",
            "GGML_OPT_GRAD_ABS_LIMIT": "100",
            "GGML_OPT_ADAMW_BETA2": "0.95",
            "GGML_OPT_GRAD_CLIP_NORM": "1.0",
            "GGML_VK_FORCE_F32_ACC": "1",
            "GGML_VK_OUT_PROD_F16": "0",
            "LLAMA_CTX_PAD": "32",
        }
    )
    cmd = [
        str(VK_BIN / "llama-finetune.exe"),
        "-m", str(MODEL_PATH),
        "-f", str(corpus),
        "-c", "96", "-b", "96", "-ub", "96",
        "--epochs", "3", "--val-split", "0",
        "-lr", "5e-5", "-t", "8", "-ngl", "99",
        "--lora-r", "8", "--lora-targets", TARGETS_132,
        "-o", str(out_gguf),
    ]
    rc, out, dt = run_cmd(cmd, env)
    losses = parse_epoch_losses(out)
    m = re.search(
        r"common_opt_dataset_init_samples: mode=chat samples=(\d+) dropped=(\d+) truncated=(\d+) ctx=(\d+) avg_tok=([\d.]+) avg_sup=([\d.]+)",
        out,
    )
    info = m.groups() if m else None
    ok = (
        rc == 0
        and m is not None
        and int(m.group(1)) == 20
        and int(m.group(2)) == 0
        and 4.0 <= float(m.group(6)) <= 20.0
        and len(losses) == 3
        and losses[2] < losses[0]
        and out_gguf.exists()
    )
    print(f"  - rc={rc}, time={dt:.1f}s, info={info}, losses={[round(x, 5) for x in losses]}, pass={ok}")
    if not ok:
        print(out[-2000:])
    return ok


def check_cpu_vk_parity(tmpdir: Path):
    print("[4/6] CPU vs Vulkan parity in mode=chat (4 samples, 1 epoch, deterministic)...")
    corpus = tmpdir / "parity4.txt"
    corpus.write_text(extract_first_chat_records(PROG_CORPUS, 4), encoding="utf-8")

    common_env = {
        "GGML_FT_SAMPLE_MODE": "chat",
        "GGML_FT_SAMPLE_DELIM": None,
        "GGML_OPT_MASK_PROMPT": "1",
        "GGML_OPT_SHUFFLE": "0",
        "GGML_OPT_SANITIZE_GRAD": "1",
        "GGML_OPT_GRAD_ABS_LIMIT": "100",
        "GGML_OPT_ADAMW_BETA2": "0.95",
        "GGML_OPT_GRAD_CLIP_NORM": "1.0",
        "GGML_VK_FORCE_F32_ACC": "1",
        "GGML_VK_OUT_PROD_F16": "0",
        "LLAMA_CTX_PAD": "32",
    }
    res = {}
    for label, exe, ngl in (
        ("vk", VK_BIN / "llama-finetune.exe", "99"),
        ("cpu", CPU_BIN / "llama-finetune.exe", "0"),
    ):
        out_gguf = tmpdir / f"parity_{label}.gguf"
        cmd = [
            str(exe),
            "-m", str(MODEL_PATH),
            "-f", str(corpus),
            "-c", "64", "-b", "64", "-ub", "64",
            "--epochs", "1", "--val-split", "0",
            "-lr", "2e-5", "-t", "8", "-ngl", ngl,
            "--lora-r", "8", "--lora-targets", TARGETS_132,
            "-o", str(out_gguf),
        ]
        rc, out, dt = run_cmd(cmd, build_env(common_env), timeout=300)
        losses = parse_epoch_losses(out)
        res[label] = (rc, losses, dt, out)

    vk_rc, vk_l, vk_dt, vk_out = res["vk"]
    cpu_rc, cpu_l, cpu_dt, cpu_out = res["cpu"]
    diff = abs(vk_l[0] - cpu_l[0]) if (vk_l and cpu_l) else float("inf")
    ok = vk_rc == 0 and cpu_rc == 0 and len(vk_l) == 1 and len(cpu_l) == 1 and diff < 1e-3
    print(
        f"  - vk={vk_l} ({vk_dt:.1f}s) vs cpu={cpu_l} ({cpu_dt:.1f}s), diff={diff:.6f}, pass={ok}"
    )
    if not ok:
        if vk_rc != 0 or not vk_l:
            print("--- VK ---\n" + vk_out[-1200:])
        if cpu_rc != 0 or not cpu_l:
            print("--- CPU ---\n" + cpu_out[-1200:])
    return ok


def check_jsonl_mode(tmpdir: Path):
    print("[5/6] Per-sample mode=jsonl (8 prompt/completion records, 3 epochs, Vulkan)...")
    jsonl_path = tmpdir / "samples8.jsonl"
    records = [
        {"prompt": f"Q: What is {a} + {b}?\nA:", "completion": f" {a + b}\n"}
        for a, b in [(2, 3), (4, 5), (7, 1), (6, 2), (3, 6), (5, 4), (8, 1), (1, 7)]
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    out_gguf = tmpdir / "jsonl8.gguf"

    env = build_env(
        {
            "GGML_FT_SAMPLE_MODE": "jsonl",
            "GGML_FT_SAMPLE_DELIM": None,
            "GGML_OPT_MASK_PROMPT": "0",
            "GGML_OPT_SHUFFLE": "1",
            "GGML_OPT_SANITIZE_GRAD": "1",
            "GGML_OPT_GRAD_ABS_LIMIT": "100",
            "GGML_OPT_ADAMW_BETA2": "0.95",
            "GGML_OPT_GRAD_CLIP_NORM": "1.0",
            "GGML_VK_FORCE_F32_ACC": "1",
            "GGML_VK_OUT_PROD_F16": "0",
            "LLAMA_CTX_PAD": "32",
        }
    )
    cmd = [
        str(VK_BIN / "llama-finetune.exe"),
        "-m", str(MODEL_PATH),
        "-f", str(jsonl_path),
        "-c", "64", "-b", "64", "-ub", "64",
        "--epochs", "3", "--val-split", "0",
        "-lr", "5e-5", "-t", "8", "-ngl", "99",
        "--lora-r", "8", "--lora-targets", TARGETS_132,
        "-o", str(out_gguf),
    ]
    rc, out, dt = run_cmd(cmd, env)
    losses = parse_epoch_losses(out)
    m = re.search(
        r"common_opt_dataset_init_samples: mode=jsonl samples=(\d+) dropped=(\d+) truncated=(\d+) ctx=(\d+) avg_tok=([\d.]+) avg_sup=([\d.]+)",
        out,
    )
    info = m.groups() if m else None
    ok = (
        rc == 0
        and m is not None
        and int(m.group(1)) == 8
        and int(m.group(2)) == 0
        and 1.0 <= float(m.group(6)) <= 6.0
        and len(losses) == 3
        and losses[2] < losses[0]
        and out_gguf.exists()
    )
    print(f"  - rc={rc}, time={dt:.1f}s, info={info}, losses={[round(x, 5) for x in losses]}, pass={ok}")
    if not ok:
        print(out[-2000:])
    return ok


def check_bf16_lora_smoke(tmpdir: Path):
    print("[6/6] Native BF16 LoRA smoke + reload (3 samples, 1 epoch, Vulkan)...")
    if not MODEL_BF16_PATH.exists():
        print(f"  - Missing BF16 base model: {MODEL_BF16_PATH}")
        return False
    corpus = tmpdir / "bf16_3.txt"
    corpus.write_text(extract_first_chat_records(PROG_CORPUS, 3), encoding="utf-8")
    out_gguf = tmpdir / "bf16_smoke.gguf"

    env = build_env(
        {
            "GGML_FT_SAMPLE_MODE": "chat",
            "GGML_FT_SAMPLE_DELIM": None,
            "GGML_OPT_MASK_PROMPT": "1",
            "GGML_OPT_SHUFFLE": "0",
            "GGML_OPT_SANITIZE_GRAD": "1",
            "GGML_OPT_GRAD_ABS_LIMIT": "100",
            "GGML_OPT_ADAMW_BETA2": "0.95",
            "GGML_OPT_GRAD_CLIP_NORM": "1.0",
            "GGML_VK_FORCE_F32_ACC": "0",
            "GGML_VK_OUT_PROD_F16": "0",
            "LLAMA_CTX_PAD": "32",
        }
    )
    train_cmd = [
        str(VK_BIN / "llama-finetune.exe"),
        "-m", str(MODEL_BF16_PATH),
        "-f", str(corpus),
        "-c", "64", "-b", "64", "-ub", "64",
        "--epochs", "1", "--val-split", "0",
        "-lr", "2e-5", "-t", "8", "-ngl", "99",
        "--lora-r", "8", "--lora-targets", TARGETS_132,
        "-o", str(out_gguf),
    ]
    rc, out, dt = run_cmd(train_cmd, env, timeout=180)
    losses = parse_epoch_losses(out)
    has_nan = bool(re.search(r"(loss|acc)=[-+]?(nan|inf)\b", out, re.I))
    train_ok = (
        rc == 0
        and not has_nan
        and len(losses) == 1
        and losses[0] == losses[0]
        and losses[0] < 10.0
        and out_gguf.exists()
        and out_gguf.stat().st_size > 1_000_000
    )
    if not train_ok:
        print(f"  - train FAIL: rc={rc}, time={dt:.1f}s, losses={losses}, has_nan={has_nan}")
        print(out[-1500:])
        return False

    reload_cmd = [
        str(VK_BIN / "llama-finetune.exe"),
        "-m", str(MODEL_BF16_PATH),
        "--lora", str(out_gguf),
        "-f", str(corpus),
        "-c", "64", "-b", "64", "-ub", "64",
        "--epochs", "1", "--val-split", "1",
        "-t", "8", "-ngl", "99",
    ]
    r_rc, r_out, r_dt = run_cmd(reload_cmd, env, timeout=180)
    r_losses = parse_epoch_losses(r_out)
    r_nan = bool(re.search(r"(loss|acc)=[-+]?(nan|inf)\b", r_out, re.I))
    reload_ok = (
        r_rc == 0
        and not r_nan
        and len(r_losses) == 1
        and r_losses[0] == r_losses[0]
        and r_losses[0] < 10.0
    )
    ok = train_ok and reload_ok
    print(
        f"  - train: rc={rc}, time={dt:.1f}s, loss={losses}, lora_bytes={out_gguf.stat().st_size}; "
        f"reload: rc={r_rc}, time={r_dt:.1f}s, val_loss={r_losses}, pass={ok}"
    )
    if not reload_ok:
        print(r_out[-1500:])
    return ok


def main():
    ensure_gpu_idle()
    t_all = time.time()
    results = {}
    with tempfile.TemporaryDirectory(prefix="vk_ft_reg_") as td:
        tmpdir = Path(td)
        results["backend_ops"] = check_backend_ops()
        results["legacy_stream"] = check_legacy_stream(tmpdir)
        results["chat_samples"] = check_chat_sample_mode(tmpdir)
        results["cpu_vk_parity"] = check_cpu_vk_parity(tmpdir)
        results["jsonl_samples"] = check_jsonl_mode(tmpdir)
        results["bf16_lora_smoke"] = check_bf16_lora_smoke(tmpdir)

    print("\n=== Regression Summary ===")
    all_ok = True
    for name, ok in results.items():
        print(f"  {name:16s}: {'PASS' if ok else 'FAIL'}")
        all_ok = all_ok and ok
    print(f"Total time: {time.time() - t_all:.1f}s")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
