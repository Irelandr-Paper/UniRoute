#!/usr/bin/env bash
set -euo pipefail

# Leave-one-city-out zero-shot transfer.
# Set one tokenizer checkpoint per held-out city (see README).

ROOT_PATH="./dataset"
TRAJ_FILE="traj_filter.csv"
TOKENIZER_CKPT_BEIJING="${TOKENIZER_CKPT_BEIJING:-}"
TOKENIZER_CKPT_CHENGDU="${TOKENIZER_CKPT_CHENGDU:-}"
TOKENIZER_CKPT_XIAN="${TOKENIZER_CKPT_XIAN:-}"
TOKENIZER_CKPT_PORTO="${TOKENIZER_CKPT_PORTO:-}"
TOKENIZER_CKPT_SANFRANCISCO="${TOKENIZER_CKPT_SANFRANCISCO:-}"

GPU=0
TRAJ_EMB_DIM=256
AR_LAYERS=4
FREEZE_TOKENIZER="${FREEZE_TOKENIZER:-1}"
DRY_RUN="${DRY_RUN:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

ALL_CITIES=(Beijing Chengdu Xian Porto SanFrancisco)
TARGET_CITIES=(Beijing Chengdu Xian Porto SanFrancisco)

MAX_STEPS=100000
MIN_STEPS=10000
VAL_STEPS=2000
PATIENCE=5
TRAIN_BS=128
INFER_BS=1024
LR=5e-4
SEED=42

tokenizer_for() {
  case "$1" in
    Beijing) echo "$TOKENIZER_CKPT_BEIJING" ;;
    Chengdu) echo "$TOKENIZER_CKPT_CHENGDU" ;;
    Xian) echo "$TOKENIZER_CKPT_XIAN" ;;
    Porto) echo "$TOKENIZER_CKPT_PORTO" ;;
    SanFrancisco) echo "$TOKENIZER_CKPT_SANFRANCISCO" ;;
  esac
}

for target in "${TARGET_CITIES[@]}"; do
  if [[ ! -f "$(tokenizer_for "$target")" ]]; then
    echo "Set a tokenizer checkpoint pretrained on the four source cities for target $target." >&2
    exit 1
  fi
done

freeze_tokenizer_args=()
if [[ "${FREEZE_TOKENIZER}" -eq 1 ]]; then
  freeze_tokenizer_args=(--freeze_tokenizer)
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

for target in "${TARGET_CITIES[@]}"; do
  sources=()
  for city in "${ALL_CITIES[@]}"; do
    if [[ "${city}" != "${target}" ]]; then
      sources+=("${city}")
    fi
  done

  des="LOCO_zeroshot_DIM${TRAJ_EMB_DIM}_ARL${AR_LAYERS}"
  echo "==== Zero-shot dim=${TRAJ_EMB_DIM} ar_layers=${AR_LAYERS} target=${target} sources=${sources[*]} ===="
  run_cmd \
    "${PYTHON:-python3}" run.py \
    --stage transfer \
    --target_variant zeroshot \
    --source_cities "${sources[@]}" \
    --target_cities "${target}" \
    --root_path "${ROOT_PATH}" \
    --traj_file "${TRAJ_FILE}" \
    --des "${des}" \
    --traj_emb_dim "${TRAJ_EMB_DIM}" \
    --ar_layers "${AR_LAYERS}" \
    --tokenizer_ckpt_path "$(tokenizer_for "$target")" \
    ${freeze_tokenizer_args[@]+"${freeze_tokenizer_args[@]}"} \
    --od_loss_reweight \
    --max_steps "${MAX_STEPS}" \
    --min_steps "${MIN_STEPS}" \
    --val_steps "${VAL_STEPS}" \
    --patience "${PATIENCE}" \
    --train_bs "${TRAIN_BS}" \
    --infer_bs "${INFER_BS}" \
    --lr "${LR}" \
    --seed "${SEED}" \
    --gpu "${GPU}" \
    ${EXTRA_ARGS}
done
