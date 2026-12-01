#!/bin/bash
# Follow-up runs for the SIM-0.5 protocol-fix campaign.
# Waits for the main three-batch chain to finish, then runs:
#   A. composition baselines (linear + MLP) on the tactical target — the one
#      family that showed a POSITIVE descriptor ablation in SIM-0.5; without
#      a material_only row its positive result cannot be interpreted
#   B. the nonlinear composition baseline on king_safety and king_safety_residual
#   C. --inventory-split passes on the decisive arms (seen vs unseen val rows)
cd /home/oliver/Desktop/Projects/SaphNet
PY=/home/oliver/Alpine-Engine/.venv/bin/python
LOG=experiments/results/sim05_followup_run.log

wait_for_chain() {
  while pgrep -f "run_sim05_fixes.sh" > /dev/null; do sleep 20; done
}

{
echo "=== waiting for main chain ($(date)) ==="
wait_for_chain
echo "=== chain finished ($(date)) ==="

echo "=== A. tactical composition baselines ($(date)) ==="
for arm in material_only material_only_mlp eval_zeroed eval_permuted; do
  $PY -m experiments.exp_relationship_ablations --target tactical \
      --arm "$arm" --seeds 0 1 2 --epochs 4 || echo "FAILED tactical $arm"
done

echo "=== B. MLP composition baseline on the other targets ($(date)) ==="
for target in king_safety king_safety_residual; do
  $PY -m experiments.exp_relationship_ablations --target "$target" \
      --arm material_only_mlp --seeds 0 1 2 --epochs 4 || echo "FAILED $target mlp"
done

echo "=== C. inventory-split passes ($(date)) ==="
for target in king_safety king_safety_residual coordination tactical; do
  for arm in full material_only material_only_mlp eval_zeroed eval_permuted; do
    $PY -m experiments.exp_relationship_ablations --target "$target" \
        --arm "$arm" --seeds 0 1 2 --epochs 4 --inventory-split \
        || echo "FAILED invsplit $target $arm"
  done
done

echo "=== FOLLOW-UP DONE ($(date)) ==="
} 2>&1 | tee "$LOG"