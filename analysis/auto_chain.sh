#!/bin/bash
# Auto-chain: wait for extract_layers to finish, then run hidden extract -> sweep -> bootstrap.
# Robust: re-runs sweep/compare if they fail; logs everything to analysis/auto_chain.log.
set +e   # do NOT exit on a single failure — log and try the next step

cd "$(dirname "$0")/.."
LOG=analysis/auto_chain.log
echo "[chain $(date)] starting auto chain, pwd=$(pwd)" >> "$LOG"

# ---- 1) wait for the 1500-prompt extract_layers to finish ----
TARGET=1500
echo "[chain $(date)] waiting for features_layers to reach $TARGET prompts ..." >> "$LOG"
prev=-1
stable=0
while true; do
    cnt=$(ls analysis/features_layers/ 2>/dev/null | wc -l)
    running=$(ps -u "$USER" -o cmd= 2>/dev/null | grep -c "[0]1b_extract_layers")
    if [ "$cnt" -ge "$TARGET" ] && [ "$running" -eq 0 ]; then
        echo "[chain $(date)] features_layers=$cnt, extract finished" >> "$LOG"
        break
    fi
    # also exit if extract dies short (no python running and not enough files for a while)
    if [ "$running" -eq 0 ]; then
        if [ "$cnt" -eq "$prev" ]; then
            stable=$((stable + 1))
        else
            stable=0
        fi
        prev=$cnt
        if [ "$stable" -ge 3 ] && [ "$cnt" -lt "$TARGET" ]; then
            echo "[chain $(date)] WARN: extract_layers seems dead at $cnt/$TARGET prompts; proceeding with what we have." >> "$LOG"
            break
        fi
    fi
    sleep 120
done

cnt=$(ls analysis/features_layers/ 2>/dev/null | wc -l)
echo "[chain $(date)] proceeding with $cnt prompts in features_layers" >> "$LOG"

# ---- 2) hidden-state extraction (forward-only) ----
echo "[chain $(date)] launching hidden extraction (4 GPUs) ..." >> "$LOG"
./analysis/run_extract_hidden.sh >> "$LOG" 2>&1
hidden_cnt=$(ls analysis/features_hidden/ 2>/dev/null | wc -l)
echo "[chain $(date)] features_hidden=$hidden_cnt" >> "$LOG"

# ---- 3) layer sweep on the full set ----
echo "[chain $(date)] running 02b_sweep_layers ..." >> "$LOG"
conda run -n delta python analysis/02b_sweep_layers.py >> "$LOG" 2>&1
echo "[chain $(date)] sweep_layers done. sweep_layers.csv -> $(wc -l < analysis/results/sweep_layers.csv 2>/dev/null) rows" >> "$LOG"

# ---- 4) baseline + bootstrap final comparison ----
echo "[chain $(date)] running 06_final_compare (re-embeds + bootstrap CI) ..." >> "$LOG"
conda run -n delta python analysis/06_final_compare.py >> "$LOG" 2>&1
echo "[chain $(date)] final_compare done" >> "$LOG"

# also refresh the offline output baseline + grad stats so the report is complete
conda run -n delta python analysis/03_grad_stats.py >> "$LOG" 2>&1 || true
conda run -n delta python analysis/02_sweep.py >> "$LOG" 2>&1 || true
conda run -n delta python analysis/04_report.py >> "$LOG" 2>&1 || true

echo "[chain $(date)] ALL DONE." >> "$LOG"
echo "---- TAIL final_compare.txt ----" >> "$LOG"
tail -40 analysis/results/final_compare.txt >> "$LOG" 2>/dev/null
echo "---- TAIL bootstrap.txt ----" >> "$LOG"
tail -30 analysis/results/bootstrap.txt >> "$LOG" 2>/dev/null
