#!/usr/bin/env python3
"""One-command launcher for local AMD 780M Vulkan LoRA fine-tuning (llama-finetune).

Presets:
  r38   (default) Unguarded + in-graph global L2 grad clip (1.0) + beta2=0.95 + 132 targets
  r35a            Guarded (B/A/DW renorm + revert) + beta2=0.95 + 132 targets

Sample modes (--mode):
  chat   Split corpus by '<|im_start|>user\\n' (per-sample clean KV/GDN boundary + padding)
  jsonl  One JSON object per line: {"prompt","completion"} (auto prompt-mask) or {"text"}
  line   One sample per non-empty line
  delim  Split by custom --delim string
  stream Legacy flat-stream sliding-window mode (no GGML_FT_SAMPLE_MODE)
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(r"C:\MyData\Development\ZCode\gdn-backward-spike")
LLAMA_ROOT = Path(r"C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp")
DEFAULT_VK_EXE = LLAMA_ROOT / "build-vk" / "bin" / "llama-finetune.exe"
DEFAULT_CPU_EXE = LLAMA_ROOT / "build-cpu" / "bin" / "llama-finetune.exe"
DEFAULT_MODEL_F16 = REPO_ROOT / "qwen35-08b-f16.gguf"
DEFAULT_MODEL_BF16 = REPO_ROOT / "qwen35-08b-bf16.gguf"
DEFAULT_MODEL = DEFAULT_MODEL_F16
MINGW_BIN = Path(
    r"C:\winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3\mingw64\bin"
)
VULKAN_BIN = Path(r"C:\VulkanSDK\1.4.363.1\Bin")

TARGETS_132 = "attn_qkv,attn_gate,attn_q,attn_k,attn_v,attn_output,ffn_"


def wait_gpu_idle(max_wait_s=30):
    deadline = time.time() + max_wait_s
    while True:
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
        if not busy:
            return
        if time.time() >= deadline:
            raise RuntimeError(f"GPU busy after {max_wait_s}s: {busy}")
        time.sleep(2)


def parse_args():
    p = argparse.ArgumentParser(description="Local Vulkan LoRA fine-tuning launcher")
    p.add_argument("-f", "--file", required=True, help="Training corpus path")
    p.add_argument("-o", "--output", required=True, help="Output LoRA adapter .gguf path")
    p.add_argument("-m", "--model", default="", help="Base GGUF model path (overrides --dtype default)")
    p.add_argument(
        "--dtype",
        choices=["f16", "bf16"],
        default="f16",
        help="Base model dtype when -m/--model is omitted (default: f16; bf16 uses qwen35-08b-bf16.gguf)",
    )
    p.add_argument("--preset", choices=["r38", "r35a"], default="r38", help="Stability recipe")
    p.add_argument(
        "--mode",
        choices=["chat", "jsonl", "line", "delim", "stream"],
        default="chat",
        help="Dataset boundary mode (default: chat)",
    )
    p.add_argument("--delim", default="", help="Custom delimiter when --mode delim")
    p.add_argument("--backend", choices=["vk", "cpu"], default="vk", help="Execution backend")
    p.add_argument("-c", "--ctx", type=int, default=96, help="Context / batch length per sample")
    p.add_argument("--ctx-pad", type=int, default=32, help="LLAMA_CTX_PAD alignment multiple")
    p.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    p.add_argument("--lr", default="2e-5", help="Peak learning rate")
    p.add_argument("--lr-min", default="2e-6", help="Minimum learning rate for decay")
    p.add_argument("--decay-epochs", type=int, default=2, help="Epochs for LR decay (0 disables)")
    p.add_argument("--rank", type=int, default=8, help="LoRA rank")
    p.add_argument("--targets", default=TARGETS_132, help="Comma-separated --lora-targets")
    p.add_argument("--beta2", default="0.95", help="AdamW beta2")
    p.add_argument("--clip-norm", default="", help="Override GGML_OPT_GRAD_CLIP_NORM (0 disables)")
    p.add_argument("--mask-prompt", type=int, choices=[0, 1], default=1, help="Mask prompt in chat/stream mode")
    p.add_argument("--shuffle", type=int, choices=[0, 1], default=1, help="Shuffle samples each epoch")
    p.add_argument("--val-split", default="0", help="Validation split fraction")
    p.add_argument("-t", "--threads", type=int, default=8, help="CPU threads")
    p.add_argument("--log", default="", help="Optional log file path (tee to stdout + file)")
    p.add_argument("--extra", nargs="*", default=[], help="Extra arguments forwarded to llama-finetune")
    p.add_argument("--dry-run", action="store_true", help="Print resolved env and command without running")
    return p.parse_args()


def main():
    args = parse_args()
    if args.mode == "delim" and not args.delim:
        print("Error: --delim is required when --mode delim", file=sys.stderr)
        return 2

    exe = DEFAULT_VK_EXE if args.backend == "vk" else DEFAULT_CPU_EXE
    ngl = "99" if args.backend == "vk" else "0"
    model_path = (
        Path(args.model)
        if args.model
        else (DEFAULT_MODEL_BF16 if args.dtype == "bf16" else DEFAULT_MODEL_F16)
    )

    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(
        [
            str(MINGW_BIN),
            str(VULKAN_BIN),
            str(REPO_ROOT),
            str(REPO_ROOT / "vk_finetune_pkg"),
            env.get("PATH", ""),
        ]
    )

    custom_env = {
        "GGML_VK_FORCE_F32_ACC": "0" if args.dtype == "bf16" else "1",
        "GGML_VK_OUT_PROD_F16": "0",
        "GGML_OPT_SANITIZE_GRAD": "1",
        "GGML_OPT_GRAD_ABS_LIMIT": "100",
        "GGML_OPT_ADAMW_BETA2": str(args.beta2),
        "GGML_OPT_SHUFFLE": str(args.shuffle),
        "LLAMA_CTX_PAD": str(args.ctx_pad),
    }

    if args.mode == "stream":
        env.pop("GGML_FT_SAMPLE_MODE", None)
        env.pop("GGML_FT_SAMPLE_DELIM", None)
    else:
        custom_env["GGML_FT_SAMPLE_MODE"] = args.mode
        if args.mode == "delim":
            custom_env["GGML_FT_SAMPLE_DELIM"] = args.delim
        else:
            env.pop("GGML_FT_SAMPLE_DELIM", None)

    if args.mode in ("chat", "stream") and args.mask_prompt:
        custom_env["GGML_OPT_MASK_PROMPT"] = "1"
    else:
        custom_env["GGML_OPT_MASK_PROMPT"] = "0"

    if args.preset == "r38":
        clip = args.clip_norm if args.clip_norm != "" else "1.0"
        if clip != "0":
            custom_env["GGML_OPT_GRAD_CLIP_NORM"] = clip
        for k in (
            "GGML_OPT_B_RENORM_MAX",
            "GGML_OPT_A_RENORM_MAX",
            "GGML_OPT_B_RENORM_EVERY",
            "GGML_OPT_DW_RENORM_MAX",
            "GGML_OPT_DW_EVERY",
            "GGML_OPT_REVERT_TOL",
            "GGML_OPT_REVERT_PATIENCE",
            "GGML_OPT_REVERT_EVERY",
        ):
            env.pop(k, None)
    else:  # r35a guarded
        custom_env.update(
            {
                "GGML_OPT_B_RENORM_MAX": "0.014",
                "GGML_OPT_A_RENORM_MAX": "0.05",
                "GGML_OPT_B_RENORM_EVERY": "10",
                "GGML_OPT_DW_RENORM_MAX": "1.6",
                "GGML_OPT_DW_EVERY": "10",
                "GGML_OPT_REVERT_TOL": "0.10",
                "GGML_OPT_REVERT_PATIENCE": "3",
                "GGML_OPT_REVERT_EVERY": "10",
            }
        )
        if args.clip_norm and args.clip_norm != "0":
            custom_env["GGML_OPT_GRAD_CLIP_NORM"] = args.clip_norm
        else:
            env.pop("GGML_OPT_GRAD_CLIP_NORM", None)

    env.update(custom_env)

    cmd = [
        str(exe),
        "-m", str(model_path),
        "-f", str(Path(args.file)),
        "-c", str(args.ctx),
        "-b", str(args.ctx),
        "-ub", str(args.ctx),
        "--epochs", str(args.epochs),
        "--val-split", str(args.val_split),
        "-lr", str(args.lr),
        "-t", str(args.threads),
        "-ngl", ngl,
        "--lora-r", str(args.rank),
        "-o", str(Path(args.output)),
    ]
    if args.targets:
        cmd += ["--lora-targets", args.targets]
    if args.decay_epochs > 0:
        cmd += ["-lr-min", str(args.lr_min), "-decay-epochs", str(args.decay_epochs)]
    if args.extra:
        cmd += args.extra

    if args.dry_run:
        print("=== ENV ===")
        for k in sorted(custom_env):
            print(f"  {k}={custom_env[k]}")
        print("=== CMD ===")
        print(" ", " ".join(cmd))
        return 0

    if args.backend == "vk":
        wait_gpu_idle()

    t0 = time.time()
    log_fp = open(args.log, "w", encoding="utf-8") if args.log else None
    lines = []
    try:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            if log_fp:
                log_fp.write(line)
            lines.append(line)
        rc = proc.wait()
    finally:
        if log_fp:
            log_fp.close()

    full = "".join(lines).replace("\r", "\n")
    rows = re.findall(r"data=0*(\d+)/0*(\d+)\s+loss=([-\d.eE+naNinfINF]+)", full)
    ep = [l for cur, tot, l in rows if cur == tot]
    dt = time.time() - t0
    print(f"\n=== vk_finetune summary: rc={rc}, elapsed={dt:.1f}s ===")
    if ep:
        print("  epoch-end loss:", " -> ".join(ep))
    for k in ("B_RENORM", "A_RENORM", "DW_RENORM", "REVERT"):
        cnt = full.count(k)
        if cnt:
            print(f"  {k:9s}: {cnt}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
