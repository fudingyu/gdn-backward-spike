#!/bin/bash
# Pre-flight validation: exercise every code path the night chain depends on, with tiny
# parameters. Not a scientific run - it only proves the wiring works, so the night is not
# wasted on a typo. All artefacts are removed at the end.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
D=night1210
PORT=18099
. $D/srvlib.sh
B=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin

echo "=== V1: S1 path (finetune + inline GGML_FT_APPLY_LORA) ==="
python -I $D/make_tiny.py
GGML_FT_APPLY_LORA="out_e5_revert_ema.best.gguf" GGML_OPT_SANITIZE_GRAD=1 \
GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
$B/llama-finetune.exe -m qwen35-08b-f16.gguf -f $D/v_tiny.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 1e-9 -t 8 -ngl 99 --lora-r 8 -o $D/v_tiny_out.gguf \
   > $D/v_s1.log 2>&1
echo "V1 rc=$? $(tr '\r' '\n' < $D/v_s1.log | grep -a 'loss=' | tail -1 | sed 's/.*loss=/loss=/')"

echo "=== V2: discriminative path ==="
srv_kill
if srv_start "out_e5_revert_ema.best.gguf" "$D/v_srv.log"; then
  python -I $D/eval_disc.py --corpus $D/holdout20.txt --out $D/v_disc.jsonl \
      --url "http://127.0.0.1:$PORT" --per-family 2 --k 4 --tag v 2>&1 | tail -6
  srv_kill
else
  echo "V2 SERVER FAILED"
fi

echo "=== V3: paired answer-NLL path ==="
srv_kill
if srv_start "" "$D/v_srv2.log"; then
  python -I $D/eval_nll.py --corpus $D/holdout20.txt --out $D/v_nllp.jsonl \
      --url "http://127.0.0.1:$PORT" --per-family 2 --paired --tag v 2>&1 | tail -6
  srv_kill
else
  echo "V3 SERVER FAILED"
fi

echo "=== V4: generation + scoring path ==="
srv_kill
if srv_start "" "$D/v_srv3.log"; then
  python -I $D/eval_gen.py --corpus $D/holdout20.txt --out $D/v_gen.jsonl \
      --url "http://127.0.0.1:$PORT" --per-family 2 --n-predict 48 --tag v 2>&1 | tail -2
  srv_kill
  python -I $D/score_gen.py --jsonl $D/v_gen.jsonl --out $D/v_score.json 2>&1 | head -8
else
  echo "V4 SERVER FAILED"
fi

echo "=== V5: perplexity + --lora path ==="
GGML_VK_OUT_PROD_F16=0 GGML_VK_FORCE_F32_ACC=1 \
  $B/llama-perplexity.exe -m qwen35-08b-f16.gguf -f $D/v_tiny.txt -c 256 -b 256 -ub 256 \
  --chunks 20 -ngl 99 -t 8 --lora out_e5_revert_ema.best.gguf > $D/v_ppl.log 2>&1
echo "V5 $(tr '\r' '\n' < $D/v_ppl.log | grep -a 'Final estimate' | tail -1)"

srv_kill
echo "=== validation done; cleaning ==="
rm -f $D/v_disc.jsonl $D/v_gen.jsonl $D/v_nllp.jsonl $D/v_score.json \
      $D/v_s1.log $D/v_srv.log $D/v_srv2.log $D/v_srv3.log $D/v_ppl.log \
      $D/v_tiny.txt $D/v_tiny_out.gguf 2>/dev/null
echo OK
