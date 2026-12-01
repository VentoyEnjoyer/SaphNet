#!/bin/bash
# SIM-0.5 protocol-fix validation runs (launched by the assistant).
# Batch 1: decisive instruments on the RAW king-safety target
# Batch 2: same instruments on the MCKE (material-residualized) target
# Batch 3: coordination sweep with the eligible-pair normalization
cd /home/oliver/Desktop/Projects/SaphNet
PY=/home/oliver/Alpine-Engine/.venv/bin/python
LOG=experiments/results/sim05_fixes_run.log

{
echo "=== BATCH 1: king_safety decisive instruments ($(date)) ==="
for arm in full material_only eval_zeroed eval_permuted zeroed randomized baseline; do
  $PY -m experiments.exp_relationship_ablations --target king_safety \
      --arm "$arm" --seeds 0 1 2 --epochs 4 || echo "FAILED arm=$arm"
done

echo "=== BATCH 2: king_safety_residual (MCKE) ($(date)) ==="
for arm in full material_only eval_zeroed eval_permuted zeroed randomized baseline; do
  $PY -m experiments.exp_relationship_ablations --target king_safety_residual \
      --arm "$arm" --seeds 0 1 2 --epochs 4 || echo "FAILED arm=$arm"
done

echo "=== BATCH 3: coordination (normalized) full sweep ($(date)) ==="
$PY -m experiments.exp_relationship_ablations --target coordination \
    --seeds 0 1 2 --epochs 4 || echo "FAILED coordination sweep"

echo "=== ALL BATCHES DONE ($(date)) ==="
} 2>&1 | tee "$LOG"