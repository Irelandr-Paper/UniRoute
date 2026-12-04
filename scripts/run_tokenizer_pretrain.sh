#!/usr/bin/env bash
set -euo pipefail

# Road tokenizer pretraining.

ROOT_PATH="./dataset"
TRAJ_EMB_DIM=256
TOKENIZER_BS=1024
MAX_STEPS=100000
MIN_STEPS=10000
VAL_STEPS=2000
LR=5e-4
GPU=0
DRY_RUN="${DRY_RUN:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

ALL_CITIES=(Beijing Chengdu Xian Porto SanFrancisco)
CITIES=()
for city in "${ALL_CITIES[@]}"; do
  if [[ "$city" != "${HOLDOUT_CITY:-}" ]]; then
    CITIES+=("$city")
  fi
done
if [[ -n "${HOLDOUT_CITY:-}" && ${#CITIES[@]} -eq ${#ALL_CITIES[@]} ]]; then
  echo "Unknown HOLDOUT_CITY: $HOLDOUT_CITY" >&2
  exit 1
fi

run_cmd() {
  echo
  printf '+'
  printf ' %q' "$@"
  echo
  if [[ "${DRY_RUN}" != "1" ]]; then
    "$@"
  fi
}

des="C${#CITIES[@]}T_tokenizer_DIM${TRAJ_EMB_DIM}${HOLDOUT_CITY:+_holdout_${HOLDOUT_CITY}}"
echo "==== Tokenizer pretraining dim=${TRAJ_EMB_DIM} cities=${CITIES[*]} ===="
run_cmd \
  "${PYTHON:-python3}" run.py \
  --stage tokenizer_pretrain \
  --des "${des}" \
  --tokenizer_cities "${CITIES[@]}" \
  --root_path "${ROOT_PATH}" \
  --traj_emb_dim "${TRAJ_EMB_DIM}" \
  --max_steps "${MAX_STEPS}" \
  --min_steps "${MIN_STEPS}" \
  --val_steps "${VAL_STEPS}" \
  --tokenizer_bs "${TOKENIZER_BS}" \
  --lr "${LR}" \
  --gpu "${GPU}" \
  ${EXTRA_ARGS}
