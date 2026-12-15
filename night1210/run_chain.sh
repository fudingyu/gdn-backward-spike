#!/bin/bash
# Night 1210 master chain. Strictly serialized: exactly one GPU job at a time.
#
# Order puts the highest-value results first, so a cut-short night still answers the main
# question. Wall-time estimates from measured per-item rates (12-10 smoke runs).
#
#   S1   format/content control   4 adapters x {gold, shuffled answers}          [20 min]
#   S1b  stream PPL matrix        base/dbest/d7best/e5best + base/e5best ood     [25 min]
#   S2   discriminative matrix    4 adapters, top1 vs chance, prompt-swap gap    [55 min]
#   S2b  answer-NLL baseline      base + e5best, paired gold-vs-wrong            [24 min]
#   S3   memorization ceiling     100 records x 40 epochs + gen exact-match      [50 min]
#   S4   honest retrain           train80, 3 epochs, final recipe                [4.0 h]
#   S5   new-adapter sweep        PPL + NLL + disc + gen                         [40 min]
#   S6   incumbent generation     base/e5best gen acc, same protocol             [30 min]
#   S3b  shuffled-answer training 1 epoch (training-side content-blindness)      [80 min]
#
# Total ~9 h. If the night has to be cut, cut S3b first, then S6 - S1..S3 alone already
# settle "is the loss a format metric" and "which lever is the bottleneck".
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
D=night1210
mkdir -p $D
T0=$(date +%s)
echo "###### CHAIN START $(date +'%Y-%m-%d %H:%M:%S') ######"

run_stage() { # name script
  local name=$1 script=$2
  echo ""
  echo "======== $name  $(date +%H:%M:%S) ========"
  bash "$script" 2>&1 | tee "$D/stage_${name}.log"
  local rc=${PIPESTATUS[0]}
  echo "-------- $name exit=$rc elapsed=$(( ($(date +%s)-T0)/60 ))min $(date +%H:%M:%S) --------"
}

run_stage s1_format $D/run_s1_format.sh
run_stage s1b_ppl   $D/run_s1b_ppl.sh
run_stage s2_disc   $D/run_s2_disc.sh
run_stage s2b_nll   $D/run_s2b_nll.sh
run_stage s3_memo   $D/run_s3_memo.sh
run_stage s4_train  $D/run_s4_train80.sh
run_stage s5_eval   $D/run_s5_eval_new.sh
run_stage s6_gen    $D/run_s6_gen_incumbent.sh
run_stage s3b_shuf  $D/run_s3b_shuf_train.sh

echo ""
echo "###### CHAIN DONE $(date +'%Y-%m-%d %H:%M:%S') total=$(( ($(date +%s)-T0)/60 ))min ######"
echo "report: python -I night1210/make_report.py"
