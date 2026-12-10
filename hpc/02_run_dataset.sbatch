#!/usr/bin/env bash
#SBATCH --job-name=raghpo-run
#SBATCH --array=0-3                 # one task per data row of hpc/datasets.tsv (0 = first row)
#SBATCH --gres=gpu:4                # = TP_SIZE in config.env
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Add your account/partition lines, e.g.  #SBATCH --account=...  #SBATCH --partition=gpu
#
# Each array task: start a vLLM server on its own GPUs, run RAG-HPO on one dataset, stop
# the server. Re-submitting resumes: finished documents are skipped.
#   sbatch hpc/02_run_dataset.sbatch                 # all rows
#   sbatch --array=0 hpc/02_run_dataset.sbatch       # only the CSC validation run
#   sbatch --array=1-3 hpc/02_run_dataset.sbatch     # only your three datasets
# Using a hosted API instead of a local model (no GPU needed; mind data protection!):
#   EXTERNAL_API=1 RAGHPO_BASE_URL=https://api.groq.com/openai/v1 RAGHPO_MODEL=... \
#   RAGHPO_API_KEY=... QPM=30 sbatch hpc/02_run_dataset.sbatch   (after removing the --gres line)
set -euo pipefail
source "${REPO_DIR:-$HOME/RAG-HPO-2}/hpc/config.env"
cd "$REPO_DIR"
# module load cuda/12.x        # if your site needs it for vLLM

ROW=$(( ${SLURM_ARRAY_TASK_ID:-0} + 2 ))   # +1 header, +1 for 1-based sed
IFS=$'\t' read -r NAME INPUT ID_COL TEXT_COL GOLD < <(sed -n "${ROW}p" hpc/datasets.tsv)
[ -n "${NAME:-}" ] || { echo "no row $ROW in hpc/datasets.tsv"; exit 1; }
OUT="$RESULTS_DIR/$NAME"
mkdir -p "$OUT"
echo "== $NAME: $INPUT -> $OUT"

if [ -z "${EXTERNAL_API:-}" ]; then
  export RAGHPO_API_KEY="local-$RANDOM$RANDOM"
  # each array task on a shared node needs its own port
  PORT=$(( VLLM_PORT + ${SLURM_ARRAY_TASK_ID:-0} ))
  $VLLM_CMD serve "$LLM_MODEL_DIR" \
      --served-model-name "$SERVED_MODEL_NAME" \
      --tensor-parallel-size "$TP_SIZE" \
      --max-model-len "$MAX_MODEL_LEN" \
      --gpu-memory-utilization 0.90 \
      --host 127.0.0.1 --port "$PORT" \
      --api-key "$RAGHPO_API_KEY" \
      --seed "$SEED" > "$OUT/vllm.log" 2>&1 &
  VLLM_PID=$!
  trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
  echo "waiting for vLLM (log: $OUT/vllm.log) ..."
  for i in $(seq 1 180); do      # up to 30 min for a 70B model to load
    if curl -sf -H "Authorization: Bearer $RAGHPO_API_KEY" "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
      echo "vLLM up after $((i*10)) s"; break
    fi
    kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM died:"; tail -50 "$OUT/vllm.log"; exit 1; }
    sleep 10
  done
  export RAGHPO_BASE_URL="http://127.0.0.1:$PORT/v1"
  export RAGHPO_MODEL="$SERVED_MODEL_NAME"
fi

"$VENV_DIR/bin/python" run_rag_hpo.py \
  --input "$INPUT" --id-col "$ID_COL" --text-col "$TEXT_COL" \
  --out-dir "$OUT" --db-dir "$DB_DIR" --embed-model "$EMBED_MODEL_DIR" \
  --base-url "$RAGHPO_BASE_URL" --model "$RAGHPO_MODEL" \
  --temperature "$TEMPERATURE" --seed "$SEED" \
  --workers "${WORKERS:-16}" ${QPM:+--qpm $QPM}

if [ -n "${GOLD:-}" ] && [ "$GOLD" != "-" ]; then
  "$VENV_DIR/bin/python" evaluate.py --gold "$GOLD" --pred "$OUT/predictions_long.tsv" --out "$OUT/eval"
fi
echo "== done: $OUT/predictions_per_doc.tsv"
