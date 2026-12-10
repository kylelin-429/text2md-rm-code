#!/usr/bin/env bash
set -euo pipefail

MDRM_ROOT=${MDRM_ROOT:-/home/coder/md-rm-v3}
MDRM_WORK=${MDRM_WORK:-/mnt/ephemeral/kylelin-md-rm-v3-20261125}
MDRM_EVAL_WORK=${MDRM_EVAL_WORK:-/mnt/ephemeral/kylelin-md-rm-v2-20261124}
MDRM_MODE=${1:-smoke}
export PATH="$MDRM_ROOT/venv/bin:$PATH"
export PYTHONPATH="$MDRM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME=/home/coder/md-rm/venv/lib/python3.12/site-packages/nvidia/cu13
export NPROC_PER_NODE=${MDRM_GPUS:-4} NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1
export MASTER_PORT=${MDRM_PORT:-29624}
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export IMAGE_MAX_TOKEN_NUM=1024
export MDRM_FA2_ONLY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_MAX_CONNECTIONS=1
export SWIFT_USE_MCORE_GDN=1
export FLA_TILELANG=0 FLA_FLASH_QLA=0 FLA_DISABLE_BACKEND_DISPATCH=0
export FLA_CACHE_MODE=disabled DLMS_HOPPER_GDN_SAFE_PATH=1
export HF_DATASETS_CACHE="$MDRM_WORK/cache/datasets"
export MODELSCOPE_CACHE="$MDRM_WORK/cache/modelscope"
export MDRM_BAND_CONFIG="$MDRM_ROOT/initial/score_band_config.json"
export MDRM_SPARSE_LOGITS=${MDRM_SPARSE_LOGITS:-1}
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_ENTITY=canva-core-cn WANDB_PROJECT=text2md-gemini-reward
export WANDB_MODE=${WANDB_MODE:-online} WANDB_CONSOLE=off
export WANDB_INIT_TIMEOUT=60 WANDB_HTTP_TIMEOUT=30
export MDRM_SOURCE_DB=${MDRM_SOURCE_DB:-/home/coder/md-rm/dataset/data.sqlite}
export MDRM_RANK_LAMBDA=${MDRM_RANK_LAMBDA:-.2}
export MDRM_RANK_TEMPERATURE=5 MDRM_RANK_MIN_GAP=5
export MDRM_PAD_EVAL=1

case "$MDRM_MODE" in
  eval)
    export MDRM_EVAL_ONLY=1 MDRM_EXPECTED_TRAIN_ROWS=1024
    export WANDB_MODE=disabled
    export MDRM_RANK_ENABLED=0 MDRM_VALIDATE_V11=0
    MDRM_OUTPUT=${MDRM_OUTPUT_OVERRIDE:?Native evaluation needs an output directory}
    MDRM_GLOBAL_BS=${MDRM_GBS:-32}
    DATA_ARGS=(--cached_dataset "$MDRM_EVAL_WORK/cached-1mp-pilot/train" --cached_val_dataset "${MDRM_EVAL_CACHE:-$MDRM_EVAL_WORK/cached-1mp-pilot/val}")
    RUN_ARGS=(--train_iters 1 --lr_warmup_iters 0 --eval_iters -1 --eval_steps 1 --save_steps 1000000)
    ;;
  smoke|bench)
    export MDRM_EXPECTED_TRAIN_ROWS=${MDRM_TRAIN_ROWS:?Stress cache row count required}
    export WANDB_RUN_ID=${MDRM_RUN_ID:-mdrm1125v3preflight}
    export MDRM_RANK_ENABLED=1 MDRM_VALIDATE_V11=0
    export MDRM_GROUP_PACKS=${MDRM_GROUP_PACKS:-$MDRM_WORK/prepared/stress-packs.json}
    export MDRM_TRAIN_CACHE=${MDRM_TRAIN_CACHE:-$MDRM_WORK/prepared/stress}
    MDRM_OUTPUT="$MDRM_WORK/$MDRM_MODE"
    MDRM_GLOBAL_BS=${MDRM_GBS:-4}
    DATA_ARGS=(--cached_dataset "${MDRM_TRAIN_CACHE:-$MDRM_WORK/prepared/stress}" --cached_val_dataset "$MDRM_EVAL_WORK/cached-1mp-pilot/val")
    MDRM_STEPS=${MDRM_STEPS:-2}
    RUN_ARGS=(--train_iters "$MDRM_STEPS" --lr_decay_iters "${MDRM_DECAY_STEPS:-2}" --lr_warmup_iters 1 --eval_steps "$MDRM_STEPS" --eval_iters 1 --save_steps "$MDRM_STEPS")
    ;;
  train)
    if [ ! -f "$MDRM_ROOT/preflight-passed.json" ]; then
      echo 'Formal training requires a completed preflight report.' >&2; exit 2
    fi
    "$MDRM_ROOT/venv/bin/python" -c 'import json,sys; assert json.load(open(sys.argv[1]))["passed"]' "$MDRM_ROOT/preflight-passed.json"
    export MDRM_EXPECTED_TRAIN_ROWS=849463
    export WANDB_RUN_ID=${MDRM_RUN_ID:-mdrm1125v3eagle4}
    export MDRM_RANK_ENABLED=1 MDRM_VALIDATE_V11=1
    export MDRM_GROUP_PACKS="$MDRM_WORK/prepared/train-packs.json"
    export MDRM_TRAIN_CACHE="$MDRM_WORK/prepared/train"
    MDRM_OUTPUT="$MDRM_ROOT/runs/formal-v3"
    MDRM_GLOBAL_BS=${MDRM_GBS:-32}
    DATA_ARGS=(--cached_dataset "$MDRM_WORK/prepared/train" --cached_val_dataset "$MDRM_WORK/prepared/val")
    RUN_ARGS=(--num_train_epochs 2 --lr_warmup_iters 100 --eval_steps 500 --eval_iters -1 --save_steps 500)
    ;;
  *) echo "Unknown mode: $MDRM_MODE" >&2; exit 2 ;;
esac
MDRM_OUTPUT=${MDRM_OUTPUT_OVERRIDE:-$MDRM_OUTPUT}
MODEL_ARGS=(--finetune true)
if [ -n "${MDRM_RESUME:-}" ]; then
  MODEL_ARGS=(--mcore_model "$MDRM_RESUME" --finetune false --no_load_optim false --no_load_rng false)
  export MDRM_BAND_CONFIG="$MDRM_RESUME/score_band_config.json"
fi
if [ "$MDRM_MODE" = eval ]; then
  MODEL_ARGS+=(--no_load_optim true --no_load_rng true)
fi
RECOMPUTE_ARGS=(--recompute_granularity "${MDRM_RECOMPUTE:-none}")
if [ "${MDRM_RECOMPUTE:-none}" = full ]; then
  RECOMPUTE_ARGS+=(--recompute_method uniform --recompute_num_layers 1)
elif [ "${MDRM_RECOMPUTE:-none}" = selective ]; then
  RECOMPUTE_ARGS+=(--recompute_modules mlp)
fi

mkdir -p "$MDRM_OUTPUT" "$MDRM_WORK/cache"
EXTRA_PLUGINS=()
if [ -n "${MDRM_DURABLE_S3:-}" ] && [ "$MDRM_MODE" = train ]; then
  EXTRA_PLUGINS+=("$MDRM_ROOT/eagle/durable_checkpoint.py")
fi
exec "$MDRM_ROOT/venv/bin/megatron" sft \
  --model "$MDRM_ROOT/initial" --model_type qwen3_5 --template qwen3_5 --use_hf true \
  --torch_dtype bfloat16 --tuner_type full "${MODEL_ARGS[@]}" --mtp_num_layers 0 \
  --freeze_llm false --freeze_aligner false --freeze_vit true --vit_attn_impl "${MDRM_VIT_ATTN:-flash_attention_2}" \
  --enable_thinking false --loss_scale default+ignore_empty_think \
  --custom_register_path "$MDRM_ROOT/gdn_guard.py" "$MDRM_ROOT/te_fa2_enable.py" \
    "$MDRM_ROOT/soft_band_plugin.py" "$MDRM_ROOT/checkpoint_compat.py" \
    "$MDRM_ROOT/packing_coverage.py" "$MDRM_ROOT/fixed_val_set.py" \
    "$MDRM_ROOT/native_eval_mode.py" "$MDRM_ROOT/freeze_audit.py" \
    "$MDRM_ROOT/validation_ranking.py" "${EXTRA_PLUGINS[@]}" \
  --tensor_model_parallel_size 1 --pipeline_model_parallel_size 1 --context_parallel_size 1 \
  --sequence_parallel false --micro_batch_size "${MDRM_MICRO_BS:-1}" --global_batch_size "$MDRM_GLOBAL_BS" \
  --attention_backend flash_2 --gradient_accumulation_fusion false \
  --cross_entropy_loss_fusion false --calculate_per_token_loss true \
  "${DATA_ARGS[@]}" --split_dataset_ratio 0 \
  --streaming false --lazy_tokenize false --strict true \
  --max_pixels 1048576 --max_length 25600 --truncation_strategy delete \
  --packing true --padding_free true --packing_length "${MDRM_PACK_LENGTH:-16384}" \
  --dataset_num_proc "${MDRM_DATA_PROCS:-16}" --packing_num_proc 1 \
  --dataloader_num_workers 4 --dataloader_prefetch_factor 2 \
  --train_dataloader_shuffle true --seed 42 --data_seed 42 \
  "${RECOMPUTE_ARGS[@]}" \
  --vit_gradient_checkpointing false \
  --optimizer adam --lr 1e-5 --min_lr 1e-6 --lr_decay_style cosine \
  --adam_beta1 0.9 --adam_beta2 0.95 --adam_eps 1e-8 --weight_decay 0.1 --clip_grad 1.0 \
  --use_distributed_optimizer true --overlap_grad_reduce true --overlap_param_gather true \
  --save_safetensors true --no_save_optim false --no_save_rng false --async_save false \
  --save_total_limit 3 --logging_steps 1 \
  --metric_for_best_model "${MDRM_BEST_METRIC:-v11_hpa}" --greater_is_better true \
  "${RUN_ARGS[@]}" --output_dir "$MDRM_OUTPUT" --add_version false \
  --report_to wandb --wandb_project "$WANDB_PROJECT" --wandb_exp_name "${MDRM_RUN_NAME:-qmd-image-softce-v2-$MDRM_MODE}"
