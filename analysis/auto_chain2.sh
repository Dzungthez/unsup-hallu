#!/bin/bash
# Wait for hidden shard-3 retry to fill 1500, then rerun final_compare (now includes
# EigenScore-Hidden + Vendi-Hidden + L17_up + L26_up).
cd "$(dirname "$0")/.."
LOG=analysis/auto_chain2.log
echo "[chain2 $(date)] waiting for features_hidden to reach 1500 ..." >> "$LOG"
prev=-1; stable=0
while true; do
    cnt=$(ls analysis/features_hidden/ 2>/dev/null | wc -l)
    running=$(ps -u "$USER" -o cmd= 2>/dev/null | grep -c "[0]1c_extract_hidden")
    if [ "$cnt" -ge 1500 ] && [ "$running" -eq 0 ]; then
        echo "[chain2 $(date)] hidden=$cnt, done." >> "$LOG"; break
    fi
    if [ "$running" -eq 0 ]; then
        [ "$cnt" -eq "$prev" ] && stable=$((stable+1)) || stable=0
        prev=$cnt
        if [ "$stable" -ge 3 ] && [ "$cnt" -lt 1500 ]; then
            echo "[chain2 $(date)] WARN: hidden retry seems dead at $cnt; proceeding." >> "$LOG"
            break
        fi
    fi
    sleep 60
done
cnt=$(ls analysis/features_hidden/ 2>/dev/null | wc -l)
echo "[chain2 $(date)] running final_compare with hidden=$cnt" >> "$LOG"
conda run -n delta python analysis/06_final_compare.py >> "$LOG" 2>&1
echo "[chain2 $(date)] DONE" >> "$LOG"
echo "---- final_compare.txt ----" >> "$LOG"
cat analysis/results/final_compare.txt >> "$LOG" 2>/dev/null
