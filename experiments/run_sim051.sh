#!/bin/bash
# SIM-0.5.1 — tactical pawn-structure anomaly investigation, then the two
# untested families (attack, defense) under the full instrument set.
cd /home/oliver/Desktop/Projects/SaphNet
PY=/home/oliver/Alpine-Engine/.venv/bin/python
LOG=experiments/results/sim051_run.log

{
echo "=== SIM-0.5.1: tactical pawn_structure diagnostics ($(date)) ==="
# reference arms (full / no_pawn_structure) already exist in the CSV; the
# three new per-group instruments are run here.
for arm in eval_zeroed:pawn_structure eval_permuted:pawn_structure randomized:pawn_structure; do
  $PY -m experiments.exp_relationship_ablations --target tactical \
      --arm "$arm" --seeds 0 1 2 --epochs 4 || echo "FAILED tactical $arm"
done

echo "=== attack: full instrument sweep ($(date)) ==="
$PY -m experiments.exp_relationship_ablations --target attack \
    --seeds 0 1 2 --epochs 4 || echo "FAILED attack sweep"

echo "=== defense: full instrument sweep ($(date)) ==="
$PY -m experiments.exp_relationship_ablations --target defense \
    --seeds 0 1 2 --epochs 4 || echo "FAILED defense sweep"

echo "=== inventory splits for attack/defense decisive arms ($(date)) ==="
for target in attack defense; do
  for arm in full material_only material_only_mlp eval_zeroed eval_permuted; do
    $PY -m experiments.exp_relationship_ablations --target "$target" \
        --arm "$arm" --seeds 0 1 2 --epochs 4 --inventory-split \
        || echo "FAILED invsplit $target $arm"
  done
done

echo "=== SIM-0.5.1 DONE ($(date)) ==="
} 2>&1 | tee "$LOG"