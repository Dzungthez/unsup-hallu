#!/bin/bash
# Extract gradient features for the grid analysis across N GPUs (resumable, sharded).
#
# Usage:
#   ./analysis/run_extract.sh                 # 200 prompts, N=64, auto GPUs
#   LIMIT=200 NGEN=64 ./analysis/run_extract.sh
#   GPUS="0,1,2,3" ./analysis/run_extract.sh
set -e

MODEL=${MODEL:-llama-7b-hf}
DATASET=${DATASET:-coqa}
NGEN=${NGEN:-64}
LIMIT=${LIMIT:-200}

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

LOGDIR="analysis/extract_logs"
mkdir -p "$LOGDIR"
echo "Extracting on $NUM_SHARDS GPUs (${GPU_IDS[*]}): model=$MODEL dataset=$DATASET ngen=$NGEN limit=$LIMIT"

pids=()
for shard in $(seq 0 $((NUM_SHARDS - 1))); do
    gpu=${GPU_IDS[$shard]}
    CUDA_VISIBLE_DEVICES=$gpu python analysis/01_extract_features.py \
        --model "$MODEL" --dataset "$DATASET" --device cuda:0 \
        --n_gen "$NGEN" --limit "$LIMIT" \
        --num_shards "$NUM_SHARDS" --shard_id "$shard" \
        > "$LOGDIR/shard_${shard}.log" 2>&1 &
    pids+=($!)
    echo "  shard $shard -> GPU $gpu (pid ${pids[-1]}, log $LOGDIR/shard_${shard}.log)"
done

fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || { echo "shard pid $pid FAILED"; fail=1; }
done

if [ "$fail" -eq 0 ]; then
    echo "Extraction done. Now run:"
    echo "  python analysis/02_sweep.py && python analysis/03_grad_stats.py && python analysis/04_report.py"
else
    echo "Some shards failed — check $LOGDIR. Re-run to resume."
fi
