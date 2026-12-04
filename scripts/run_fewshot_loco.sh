#!/usr/bin/env bash
set -euo pipefail

# Few-shot target adaptation for leave-one-city-out transfer.
# Each source model contains its tokenizer and source-fitted time scale.

ROOT_PATH="./dataset"
TRAJ_FILE="traj_filter.csv"

SOURCE_CKPT_BEIJING="${SOURCE_CKPT_BEIJING:-}"
SOURCE_CKPT_CHENGDU="${SOURCE_CKPT_CHENGDU:-}"
SOURCE_CKPT_XIAN="${SOURCE_CKPT_XIAN:-}"
SOURCE_CKPT_PORTO="${SOURCE_CKPT_PORTO:-}"
SOURCE_CKPT_SANFRANCISCO="${SOURCE_CKPT_SANFRANCISCO:-}"

GPU=0
TRAJ_EMB_DIM=256
AR_LAYERS=4
FREEZE_TOKENIZER="${FREEZE_TOKENIZER:-1}"
DRY_RUN="${DRY_RUN:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

TARGET_CITIES=(Beijing Chengdu Xian Porto SanFrancisco)
FEWSHOT_RATIOS=(0.01 0.05 0.10 0.25)

MAX_STEPS=100000
MIN_STEPS=10000
VAL_STEPS=2000
PATIENCE=5
TRAIN_BS=128
INFER_BS=1024
LR=5e-4
SEED=42

source_ckpt_for() {
  case "$1" in
    Beijing) echo "${SOURCE_CKPT_BEIJING}" ;;
    Chengdu) echo "${SOURCE_CKPT_CHENGDU}" ;;
    Xian) echo "${SOURCE_CKPT_XIAN}" ;;
    Porto) echo "${SOURCE_CKPT_PORTO}" ;;
    SanFrancisco) echo "${SOURCE_CKPT_SANFRANCISCO}" ;;
    *) echo "" ;;
  esac
}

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
  if [[ ! -f "$(source_ckpt_for "${target}")" ]]; then
    echo "Please set SOURCE_CKPT for target=${target} in scripts/run_fewshot_loco.sh." >&2
    exit 1
  fi
done

for target in "${TARGET_CITIES[@]}"; do
  ckpt="$(source_ckpt_for "${target}")"

  for ratio in "${FEWSHOT_RATIOS[@]}"; do
    des="LOCO_fewshot_DIM${TRAJ_EMB_DIM}_ARL${AR_LAYERS}_r${ratio}"
    echo "==== Few-shot dim=${TRAJ_EMB_DIM} ar_layers=${AR_LAYERS} target=${target} ratio=${ratio} ===="
    run_cmd \
      "${PYTHON:-python3}" run.py \
      --stage transfer \
      --target_variant fewshot \
      --target_cities "${target}" \
      --ckpt_path "${ckpt}" \
      --fewshot_ratio "${ratio}" \
      --root_path "${ROOT_PATH}" \
      --traj_file "${TRAJ_FILE}" \
      --des "${des}" \
      --traj_emb_dim "${TRAJ_EMB_DIM}" \
      --ar_layers "${AR_LAYERS}" \
      ${freeze_tokenizer_args[@]+"${freeze_tokenizer_args[@]}"} \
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
done
