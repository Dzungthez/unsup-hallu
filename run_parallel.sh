#!/bin/bash
# Run the eigenscore + G-Vendi generation pipeline across N GPUs in parallel.
# Each shard handles batch_idx % N == shard_id. Per-sample atomic writes make it
# resumable: re-running skips samples whose .pkl already exists.
#
# Usage:
#   ./run_parallel.sh                      # full dataset, auto-detect GPUs
#   ./run_parallel.sh 0.063                # fraction of data (~500 coqa samples)
#   ./run_parallel.sh 1.0 2                # full dataset on 2 GPUs
#   N_GPUS=8 ./run_parallel.sh             # override gpu count via env
#   GPUS="0,2,3" ./run_parallel.sh         # pick specific GPU ids

set -e

MODEL=${MODEL:-llama-7b-hf}
DATASET=${DATASET:-coqa}
NGEN=${NGEN:-16}
PROJECT_IND=${PROJECT_IND:-3}
LOGIT_TOP_K=${LOGIT_TOP_K:-64}
GRAD_SOURCE=${GRAD_SOURCE:-logit}   # ffn | logit | both | none
FRACTION=${1:-1.0}
# SAVE_GRAD=1 (default) stores raw gradient features in each pkl so new
# gradient-based metrics can be recomputed offline via recompute_grad_metrics.py.
SAVE_GRAD=${SAVE_GRAD:-0}
SAVE_GRAD_FLAG=""
[ "$SAVE_GRAD" = "1" ] && SAVE_GRAD_FLAG="--save_grad_features"

# Resolve the list of GPU ids to use.
if [ -n "$GPUS" ]; then
    IFS=',' read -ra GPU_IDS <<< "$GPUS"
else
    # priority: positional arg 2 > N_GPUS env > nvidia-smi auto-detect > 1
    if [ -n "$2" ]; then
        N_GPUS="$2"
    elif [ -z "$N_GPUS" ]; then
        N_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
        [ "$N_GPUS" -lt 1 ] && N_GPUS=1
    fi
    GPU_IDS=($(seq 0 $((N_GPUS - 1))))
fi

NUM_SHARDS=${#GPU_IDS[@]}

LOGDIR="./data/output/parallel_logs"
mkdir -p "$LOGDIR"

echo "Launching $NUM_SHARDS shards on GPUs: ${GPU_IDS[*]}"
echo "  model=$MODEL dataset=$DATASET ngen=$NGEN fraction=$FRACTION project_ind=$PROJECT_IND"

pids=()
for shard in $(seq 0 $((NUM_SHARDS - 1))); do
    gpu=${GPU_IDS[$shard]}
    CUDA_VISIBLE_DEVICES=$gpu python -m pipeline.generate \
        --model "$MODEL" \
        --dataset "$DATASET" \
        --device cuda:0 \
        --num_generations_per_prompt "$NGEN" \
        --project_ind "$PROJECT_IND" \
        --fraction_of_data_to_use "$FRACTION" \
        --num_shards "$NUM_SHARDS" \
        --shard_id "$shard" \
        --logit_top_k "$LOGIT_TOP_K" \
        --grad_source "$GRAD_SOURCE" \
        $SAVE_GRAD_FLAG \
        > "$LOGDIR/shard_${shard}.log" 2>&1 &
    pids+=($!)
    echo "  shard $shard -> GPU $gpu (pid ${pids[-1]}, log $LOGDIR/shard_${shard}.log)"
done

echo "Waiting for all shards to finish..."
fail=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        echo "shard pid $pid FAILED"
        fail=1
    fi
done

if [ "$fail" -eq 0 ]; then
    echo "All shards done. Run: cd func && python evalFunc.py"
else
    echo "Some shards failed — check $LOGDIR. Re-run this script to resume (done samples are skipped)."
fi
