#!/usr/bin/env bash
# Retry scripts/erasure_all_subjects.sh until it succeeds (it resumes on its own), clearing
# partial Hugging Face downloads between attempts. Same env vars as that script, plus
# LOG (default results/erasure_retry.log) and TRIES (default 12).
# Run detached so it outlives the shell: nohup caffeinate -i bash scripts/retry_erasure.sh &
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOG=${LOG:-$ROOT/results/erasure_retry.log}
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
for i in $(seq 1 "${TRIES:-12}"); do
  echo "=== attempt $i $(date)" >> "$LOG"
  bash "$ROOT/scripts/erasure_all_subjects.sh" "$@" >> "$LOG" 2>&1 && { echo "=== DONE $(date)" >> "$LOG"; exit 0; }
  find "$ROOT/data/.cache/huggingface/download" -name "*.incomplete" -delete 2>/dev/null
  sleep 120
done
echo "=== GAVE UP $(date)" >> "$LOG"; exit 1
