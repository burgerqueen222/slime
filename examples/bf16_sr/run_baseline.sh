#!/usr/bin/env bash
set -euo pipefail

MODE="${1:?usage: run_baseline.sh smoke|baseline}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SLIME_ROOT="${SLIME_ROOT:-$(cd -- "$HERE/../.." && pwd)}"
source "$SLIME_ROOT/scripts/models/qwen3-4B-Instruct-2507.sh"

: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the Megatron checkout}"
: "${MODEL_DIR:?Set MODEL_DIR to the complete Qwen3-4B-Instruct-2507 checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the GSM8K parquet directory}"
: "${RUN_DIR:?Set RUN_DIR to a fresh output directory}"

export PYTHONPATH="$HERE:$SLIME_ROOT:$MEGATRON_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RAY_DEDUP_LOGS=0

mkdir -p "$RUN_DIR"
EVAL_FILE="$DATA_DIR/test.parquet"
EVAL_ARGS=()
ROUNDING_ARGS=()
if [[ -n "${BF16_ADAM_ROUNDING:-}" ]]; then
    ROUNDING_ARGS=(--bf16-adam-rounding "$BF16_ADAM_ROUNDING")
fi
case "$MODE" in
    smoke)
        ROLLOUTS=2
        EVAL_INTERVAL=2
        EVAL_ARGS=(--skip-eval-before-train)
        EVAL_FILE="$RUN_DIR/eval-smoke.parquet"
        python - "$DATA_DIR/test.parquet" "$EVAL_FILE" <<'PY'
import sys
import pyarrow.parquet as pq

source, target = sys.argv[1:]
pq.write_table(pq.read_table(source).slice(0, 4), target)
PY
        ;;
    baseline)
        ROLLOUTS=100
        EVAL_INTERVAL=25
        ;;
    *)
        printf 'Unknown phase: %s\n' "$MODE" >&2
        exit 2
        ;;
esac

cd "$SLIME_ROOT"
python "$HERE/run_driver.py" "${MODEL_ARGS[@]}" \
    --hf-checkpoint "$MODEL_DIR" --load "$MODEL_DIR" --ref-load "$MODEL_DIR" \
    --actor-num-nodes 1 --actor-num-gpus-per-node 1 --colocate \
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
    --prompt-data "$DATA_DIR/train.parquet" --input-key messages --label-key label \
    --apply-chat-template --rm-type math --rollout-shuffle --rollout-seed 42 --seed 1234 \
    --num-rollout "$ROLLOUTS" --rollout-batch-size 4 --n-samples-per-prompt 2 --global-batch-size 8 \
    --rollout-temperature 1 --rollout-max-response-len 512 \
    --eval-interval "$EVAL_INTERVAL" --eval-prompt-data gsm8k "$EVAL_FILE" \
    --n-samples-per-eval-prompt 1 --eval-temperature 0 --eval-max-response-len 512 "${EVAL_ARGS[@]}" \
    --advantage-estimator grpo --use-kl-loss --kl-loss-type low_var_kl --kl-loss-coef 0 \
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
    --attention-backend unfused --attention-dropout 0 --hidden-dropout 0 --no-gradient-accumulation-fusion \
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
    --use-dynamic-batch-size --max-tokens-per-gpu 1024 \
    --rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.30 --sglang-context-length 2048 \
    --sglang-attention-backend "${SGLANG_ATTENTION_BACKEND:-flashinfer}" \
    --sglang-max-total-tokens 32768 --sglang-max-running-requests 64 --sglang-disable-cuda-graph \
    --custom-megatron-init-path profile_baseline.install "${ROUNDING_ARGS[@]}"
