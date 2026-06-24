#!/bin/bash
# Forward-only hidden-state extraction across the prompts already in features_layers/.
# Runs on N GPUs in parallel; resumable.
set -e

if [ -n "$GPUS" ]; then
    IFS=',' read -ra GPU_IDS <<< "$GPUS"
else
    if [ -z "$N_GPUS" ]; then
        N_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
        [ "$N_GPUS" -lt 1 ] && N_GPUS=1
    fi
    GPU_IDS=($(seq 0 $((N_GPUS - 1))))
fi
NUM_SHARDS=${#GPU_IDS[@]}
LOGDIR="analysis/extract_hidden_logs"
mkdir -p "$LOGDIR"
echo "Hidden extraction on $NUM_SHARDS GPUs (${GPU_IDS[*]})"

pids=()
for shard in $(seq 0 $((NUM_SHARDS - 1))); do
    gpu=${GPU_IDS[$shard]}
    CUDA_VISIBLE_DEVICES=$gpu python analysis/01c_extract_hidden.py \
        --device cuda:0 --num_shards "$NUM_SHARDS" --shard_id "$shard" \
        > "$LOGDIR/shard_${shard}.log" 2>&1 &
    pids+=($!)
    echo "  shard $shard -> GPU $gpu (log $LOGDIR/shard_${shard}.log)"
done
fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || { echo "shard pid $pid FAILED"; fail=1; }
done
[ "$fail" -eq 0 ] && echo "Hidden extraction done." || echo "Some shards failed."
