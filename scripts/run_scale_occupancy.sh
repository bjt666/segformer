#!/usr/bin/env bash
# Train the requested variants and evaluate each best checkpoint on validation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CONFIG=configs/segformer_b0_pyramid.yaml
DATA_ROOT=${DATA_ROOT:-dataset}
SEED=${SEED:-42}
BATCH_SIZE=${BATCH_SIZE:-8}
MASK_ENCODING=${MASK_ENCODING:-legacy}
RUN_ROOT=${RUN_ROOT:-outputs/gf16m_pyramid_s${SEED}}

if (( $# == 0 )); then
  set -- baseline a b ab
fi
for MODE in "$@"; do
  case "$MODE" in
    baseline|a|b|c|ab|ac|bc|abc|a-no-scale-loss|ab-features|ab-presence) ;;
    image512|dense|pool-uniform|pool-adaptive|dense-uniform|dense-adaptive|dense-uniform-c) ;;
    *) printf 'Unknown variant: %s\n' "$MODE" >&2; exit 2 ;;
  esac
done

PRETRAINED=as_configured
pretrained_args=()
if [[ -n ${PRETRAINED_MODEL:-} ]]; then
  PRETRAINED=local_or_hub_override
  pretrained_args=(--pretrained-model "$PRETRAINED_MODEL")
fi

for MODE in "$@"; do
  variant_args=()
  case "$MODE" in
    a|ab|ac|abc|a-no-scale-loss|ab-features|ab-presence) variant_args+=(--native-scale-selection) ;;
  esac
  case "$MODE" in
    b|ab|bc|abc|ab-features|ab-presence|pool-uniform|pool-adaptive|dense-uniform|dense-adaptive|dense-uniform-c)
      variant_args+=(--occupancy-transfer) ;;
  esac
  case "$MODE" in
    c|ac|bc|abc|dense-uniform-c) variant_args+=(--progressive-decoder) ;;
  esac
  case "$MODE" in
    image512) variant_args+=(--input-scale 2) ;;
    dense|dense-uniform|dense-adaptive|dense-uniform-c) variant_args+=(--dense-encoder) ;;
  esac
  case "$MODE" in
    pool-uniform|dense-uniform|dense-uniform-c) variant_args+=(--occupancy-pooling uniform) ;;
    pool-adaptive|dense-adaptive) variant_args+=(--occupancy-pooling adaptive) ;;
  esac
  case "$MODE" in
    a-no-scale-loss) variant_args+=(--native-scale-weight 0) ;;
    ab-features) variant_args+=(--occupancy-gate-cues features) ;;
    ab-presence) variant_args+=(--occupancy-gate-cues presence) ;;
  esac
  RUN="$RUN_ROOT/$MODE"
  printf 'Training %s (%s) in %s\n' "$MODE" "$PRETRAINED" "$RUN"
  python train.py --config "$CONFIG" --data-root "$DATA_ROOT" --output-dir "$RUN" \
    --seed "$SEED" --batch-size "$BATCH_SIZE" --mask-encoding "$MASK_ENCODING" \
    "${pretrained_args[@]}" "${variant_args[@]}"
  python - "$RUN/summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if summary["status"] != "completed":
    raise SystemExit("Training incomplete. Resume from checkpoints/last.pt before evaluation.")
PY
  python evaluate.py --data-root "$DATA_ROOT" --checkpoint "$RUN/checkpoints/best.pt" \
    --split val --output-dir "$RUN/evaluation/val" --batch-size "$BATCH_SIZE" --occupancy-diagnostics
done
