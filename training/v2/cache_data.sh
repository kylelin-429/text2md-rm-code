#!/usr/bin/env bash
set -euo pipefail
MDRM_ROOT=${MDRM_ROOT:-/home/coder/md-rm-v2}
MDRM_WORK=${MDRM_WORK:-/mnt/ephemeral/kylelin-md-rm-v2-20261124}
MDRM_CACHE_MODE=${1:-pilot}
export PATH="$MDRM_ROOT/venv/bin:$PATH"
export CUDA_VISIBLE_DEVICES=''
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 WANDB_MODE=disabled
export IMAGE_MAX_TOKEN_NUM=1024
export PYTHONPATH="$MDRM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MDRM_LENGTH_CACHE=1
"$MDRM_ROOT/venv/bin/python" -c 'import json,sys; a=json.load(open(sys.argv[1])); assert a["input_ids_labels_grids_channels_equal"] and a["strict_pixel_cap"]==1048576' "$MDRM_ROOT/length-cache-audit.json"
export HF_DATASETS_CACHE="$MDRM_WORK/cache/datasets"
export MODELSCOPE_CACHE="$MDRM_WORK/cache/modelscope"
case "$MDRM_CACHE_MODE" in
  pilot) DATA_ARGS=(--dataset "$MDRM_WORK/data/pilot-train.jsonl"); MDRM_PROCS=4 ;;
  full) DATA_ARGS=(--dataset "$MDRM_WORK"/data/train/part-*.jsonl); MDRM_PROCS=16 ;;
  eval) DATA_ARGS=(--dataset "$MDRM_WORK/data/native-eval/val.jsonl"); MDRM_PROCS=16 ;;
  *) exit 2 ;;
esac
MDRM_VAL_DATA="$MDRM_WORK/data/mini-val.jsonl"
if [ "$MDRM_CACHE_MODE" = eval ]; then MDRM_VAL_DATA="$MDRM_WORK/data/native-eval/test.jsonl"; fi
exec "$MDRM_ROOT/venv/bin/swift" export \
  --model "$MDRM_ROOT/initial" --model_type qwen3_5 --template qwen3_5 --use_hf true \
  --to_cached_dataset true --output_dir "$MDRM_WORK/cached-1mp-$MDRM_CACHE_MODE" \
  --custom_register_path "$MDRM_ROOT/length_cache.py" --load_from_cache_file false \
  --enable_thinking false --loss_scale default+ignore_empty_think \
  --max_pixels 1048576 --max_length 25600 --truncation_strategy delete --strict true \
  --dataset_num_proc "$MDRM_PROCS" --split_dataset_ratio 0 \
  "${DATA_ARGS[@]}" --val_dataset "$MDRM_VAL_DATA"
