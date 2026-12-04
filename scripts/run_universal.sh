#!/usr/bin/env bash
set -euo pipefail

# Universal UniRoute run.
# Set TOKENIZER_CKPT to a pretrained checkpoint, or explicitly to "" for random initialization.

ROOT_PATH="./dataset"
TRAJ_FILE="traj_filter.csv"

GPU=0
TRAJ_EMB_DIM=256
AR_LAYERS=4
DRY_RUN="${DRY_RUN:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

CITIES=(Beijing Chengdu Xian Porto SanFrancisco)

if [[ -z "${TOKENIZER_CKPT+x}" ]]; then
  echo 'Set TOKENIZER_CKPT to a checkpoint, or to "" to train from scratch.' >&2
  exit 1
fi
tokenizer_args=()
if [[ -n "$TOKENIZER_CKPT" ]]; then
  if [[ ! -f "$TOKENIZER_CKPT" ]]; then
    echo "Tokenizer checkpoint not found: $TOKENIZER_CKPT" >&2
    exit 1
  fi
  tokenizer_args+=(--tokenizer_ckpt_path "$TOKENIZER_CKPT")
  default_freeze=1
else
  default_freeze=0
fi
case "${FREEZE_TOKENIZER:-$default_freeze}" in
  1) tokenizer_args+=(--freeze_tokenizer) ;;
  0) ;;
  *) echo "FREEZE_TOKENIZER must be 0 or 1." >&2; exit 1 ;;
esac

run_cmd() {
  echo
  printf '+'
  printf ' %q' "$@"
  echo
  if [[ "${DRY_RUN}" != "1" ]]; then
    "$@"
  fi
}

des="Universal_DIM${TRAJ_EMB_DIM}_ARL${AR_LAYERS}"
echo "==== Universal dim=${TRAJ_EMB_DIM} ar_layers=${AR_LAYERS} ===="
run_cmd \
  "${PYTHON:-python3}" run.py \
  --stage transfer \
  --des "${des}" \
  --source_cities "${CITIES[@]}" \
  --target_cities "${CITIES[@]}" \
  --target_variant zeroshot \
  --root_path "${ROOT_PATH}" \
  --traj_file "${TRAJ_FILE}" \
  --traj_emb_dim "${TRAJ_EMB_DIM}" \
  --ar_layers "${AR_LAYERS}" \
  ${tokenizer_args[@]+"${tokenizer_args[@]}"} \
  --od_loss_reweight \
  --gpu "${GPU}" \
  ${EXTRA_ARGS}
