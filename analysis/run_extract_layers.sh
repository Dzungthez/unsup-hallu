#!/bin/bash
# Extract up/down gradient features across layers 16..31, N=64, 300 prompts, sharded.
#
# Usage:
#   ./analysis/run_extract_layers.sh
#   LIMIT=300 NGEN=64 GPUS="0,1,2,3" ./analysis/run_extract_layers.sh
set -e

MODEL=${MODEL:-llama-7b-hf}
DATASET=${DATASET:-coqa}
NGEN=${NGEN:-64}
LIMIT=${LIMIT:-300}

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

LOGDIR="analysis/extract_layers_logs"
mkdir -p "$LOGDIR"
echo "Extracting layers 16-31 on $NUM_SHARDS GPUs (${GPU_IDS[*]}): ngen=$NGEN limit=$LIMIT"

pids=()
for shard in $(seq 0 $((NUM_SHARDS - 1))); do
    gpu=${GPU_IDS[$shard]}
    CUDA_VISIBLE_DEVICES=$gpu python analysis/01b_extract_layers.py \
        --model "$MODEL" --dataset "$DATASET" --device cuda:0 \
        --n_gen "$NGEN" --limit "$LIMIT" \
        --num_shards "$NUM_SHARDS" --shard_id "$shard" \
        > "$LOGDIR/shard_${shard}.log" 2>&1 &
    pids+=($!)
    echo "  shard $shard -> GPU $gpu (log $LOGDIR/shard_${shard}.log)"
done

fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || { echo "shard pid $pid FAILED"; fail=1; }
done

if [ "$fail" -eq 0 ]; then
    echo "Done. Run: python analysis/02b_sweep_layers.py"
else
    echo "Some shards failed — check $LOGDIR. Re-run to resume."
fi
