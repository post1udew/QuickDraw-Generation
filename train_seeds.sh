#!/usr/bin/env bash
# Run from the QuickDraw project root. Each worker owns one training seed.
set -Eeuo pipefail
seed=${1:?training seed}
export CUDA_VISIBLE_DEVICES=${2:?GPU index} CUDA_DEVICE_ORDER=PCI_BUS_ID
base=${3:?study directory}
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
py=${PYTHON:-.venv/bin/python}
s="$base/seed-$seed"
mkdir -p "$s"
exec 9>"$s/train.lock"
flock -n 9 || exit 1
exec >>"$s/train.log" 2>&1
stage(){ echo "$(date -Is) $*" | tee "$s/train.status"; }
trap 'stage "FAILED at line $LINENO"' ERR
for b in unet attention-unet; do
  d="$s/$b"
  for m in fm meanflow; do
    stage "training $b $m"
    args=(--algorithm "$m" --backbone "$b" --classes all --seed "$seed" --batch-size 128 --steps 6000 --save-every 2000 --run-dir "$d" --device cuda)
    if [[ "$m" == meanflow ]]; then args+=(--config configs/experiments/meanflow-uniform-intervals.yaml); fi
    if [[ ! -s "$d/$m/step_000006000.pt" ]]; then
      if compgen -G "$d/$m/step_*.pt" >/dev/null; then args+=(--resume); fi
      "$py" -u train.py "${args[@]}"
    fi
    test -s "$d/$m/step_000006000.pt"
  done
done
stage DONE
