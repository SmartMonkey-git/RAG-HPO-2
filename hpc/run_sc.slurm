#!/usr/bin/env bash
#SBATCH --job-name=rag-hpo2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=rag-hpo2-%j.out
# ---------------------------------------------------------------------------
# RAG-HPO (repo code, run_rag_hpo.py) on the sc cluster, all datasets in one job so the
# model loads once. Two back ends:
#
#  BACKEND=llamacpp (default)  your Llama-3.1-70B Q4_K_M GGUF on 1 x A100 80GB, 4 parallel slots
#      sbatch hpc/run_sc.slurm
#
#  BACKEND=vllm                the unquantised bf16 model (what Groq served for the paper)
#      sbatch --partition=pgpu --gres=gpu:nvidia_h200:2 --mem=256G \
#             --export=ALL,BACKEND=vllm,TP=2 hpc/run_sc.slurm
#      (or 1 x H200 with FP8: --gres=gpu:nvidia_h200:1 --export=ALL,BACKEND=vllm,TP=1,VLLM_QUANT=fp8)
#      needs the HF weights: hf download meta-llama/Llama-3.1-70B-Instruct --local-dir $MODELS/Llama-3.1-70B-Instruct
#
#  MODE=paper           the pipeline as it was for the paper (Dec 2024/Jan 2025, paper_mode.py):
#      fastembed bge-small, the paper's dictionary as the vector DB, the paper-era prompts.
#      PAPER_FORMAT=phrase_key (default) or info_hpid, see paper_mode.py. Example:
#      sbatch --partition=pgpu --gres=gpu:nvidia_h200:2 --mem=256G \
#             --export=ALL,BACKEND=vllm,TP=2,MODE=paper,DATASETS=hpo-rag hpc/run_sc.slurm
#
#  DATASETS="hpo-rag"  limits the run (default: hpo-rag GSC_2024 bio_gs). Re-submitting resumes.
# ---------------------------------------------------------------------------
set -euo pipefail
SC=/sc-projects/sc-proj-bih-jev-walk
REPO=$SC/projects/RAG-HPO-2                    # checkout of the fork with these scripts
MODELS=$SC/models
DATA_ROOT=$SC/projects/jev-ontology-walk/datasets                   # folder with GSC_2024/ bio_gs/ hpo-rag/
DATASETS=${DATASETS:-"hpo-rag GSC_2024 bio_gs"}
HPO_OBO=$SC/projects/RAG-HPO-2/resources/hp@2024-08-13.obo            # pin v2024-08-13 to match the paper
PAPER_DICT=$SC/rag_hpo_res/13073_2025_1521_MOESM1_ESM.csv  # the paper's 54k-phrase dictionary (Additional file 1)
DB_DIR=${DB_DIR:-$SC/rag_hpo_res/db_repo_plus_paperdict} # built on first run, reused afterwards
RESULTS=${RESULTS:-$REPO/results}
EMBED_MODEL=pritamdeka/SapBERT-mnli-snli-scinli-scitail-mednli-stsb   # from the HF cache
PIPE_ENV=jev-walk                           # needs: faiss-cpu rapidfuzz sentence-transformers pronto pandas openpyxl
BACKEND=${BACKEND:-llamacpp}
MODE=${MODE:-current}                                    # current | paper
PAPER_FORMAT=${PAPER_FORMAT:-phrase_key}                 # paper mode: phrase_key | info_hpid
PAPER_DB_DIR=${PAPER_DB_DIR:-$SC/rag_hpo_res/db_paper_bge_small}
export FASTEMBED_CACHE_PATH=${FASTEMBED_CACHE_PATH:-$MODELS/fastembed_cache}
TEMPERATURE=${TEMPERATURE:-0.2}                          # notebook default
SEED=${SEED:-42}

export HF_HOME=$MODELS HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source /opt/miniforge/etc/profile.d/conda.sh
PORT=$(( 30000 + SLURM_JOB_ID % 10000 ))
BASE="http://127.0.0.1:${PORT}"
export RAGHPO_API_KEY="local-${SLURM_JOB_ID}"
LOG="$RESULTS/server-${SLURM_JOB_ID}.log"
mkdir -p "$RESULTS"
echo "settings: DATASETS=$DATASETS"
echo "          HPO_OBO=$HPO_OBO ($(grep -m1 '^data-version' "$HPO_OBO" 2>/dev/null || echo 'FILE NOT FOUND'))"
echo "          PAPER_DICT=$PAPER_DICT"
echo "          DB_DIR=$DB_DIR"
[ -s "$HPO_OBO" ] || { echo "HPO_OBO not found" >&2; exit 1; }
[ -s "$PAPER_DICT" ] || { echo "PAPER_DICT not found" >&2; exit 1; }
echo "node $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tr '\n' ' ')"

# ---------------------------------------------------------------------------
# 1) LLM server
# ---------------------------------------------------------------------------
if [ "$BACKEND" = llamacpp ]; then
    QUANT=${QUANT:-Q4_K_M}
    MODEL_NAME=Meta-Llama-3.1-70B-Instruct-${QUANT}
    GGUF=$(find "$MODELS/Meta-Llama-3.1-70B-Instruct-GGUF" -name "*${QUANT}*.gguf" \
           \( -name "*-00001-of-*" -o ! -name "*-of-*" \) | sort | head -1)
    [ -n "$GGUF" ] || { echo "no ${QUANT} GGUF found" >&2; exit 1; }
    NP=${NP:-4}; CTX_PER_SLOT=${CTX_PER_SLOT:-16384}    # 4 x 16k KV ~ 21 GB + 42.5 GB weights
    WORKERS=$NP
    export CUDA_VISIBLE_DEVICES=$(cut -d, -f1 <<<"${CUDA_VISIBLE_DEVICES:-0}")
    set +u; conda activate llama-cpp; set -u
    setsid llama-server -m "$GGUF" --alias "$MODEL_NAME" -ngl 999 \
        -c $(( NP * CTX_PER_SLOT )) -np "$NP" --host 127.0.0.1 --port "$PORT" \
        --api-key "$RAGHPO_API_KEY" --seed "$SEED" \
        --jinja --chat-template-file "$SC/llama31_notools.jinja" > "$LOG" 2>&1 &
    HEALTH="$BASE/health"
else
    MODEL_DIR=${MODEL_DIR:-$MODELS/Llama-3.1-70B-Instruct}
    MODEL_NAME=llama-3.1-70b-instruct
    TP=${TP:-2}; WORKERS=${WORKERS:-16}
    set +u; conda activate "${VLLM_ENV:-vllm}"; set -u
    setsid vllm serve "$MODEL_DIR" --served-model-name "$MODEL_NAME" \
        --tensor-parallel-size "$TP" --max-model-len 16384 --gpu-memory-utilization 0.90 \
        ${VLLM_QUANT:+--quantization $VLLM_QUANT} \
        --host 127.0.0.1 --port "$PORT" --api-key "$RAGHPO_API_KEY" --seed "$SEED" > "$LOG" 2>&1 &
    HEALTH="$BASE/health"
fi
SERVER_PID=$!
trap 'kill -- -"$SERVER_PID" 2>/dev/null || true' EXIT

for i in $(seq 1 360); do                                 # up to 30 min
    if curl -sf "$HEALTH" >/dev/null; then echo "server ready after $((i*5)) s"; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "server died:" >&2; tail -30 "$LOG" >&2; exit 1; }
    [ "$i" -lt 360 ] || { echo "server not ready after 30 min" >&2; exit 1; }
    sleep 5
done

# Same request shape run_rag_hpo.py sends (no response_format, no tools): check the reply is JSON.
SMOKE=$(curl -sf "$BASE/v1/chat/completions" -H "Authorization: Bearer $RAGHPO_API_KEY" \
  -H 'content-type: application/json' -d '{"model":"'"$MODEL_NAME"'","temperature":0,
  "messages":[{"role":"system","content":"Return only JSON: {\"phenotypes\": [{\"phrase\": ..., \"category\": ...}]}"},
              {"role":"user","content":"Recurrent generalized seizures since infancy. Echocardiogram was normal."}]}')
echo "smoke test: $(cut -c1-400 <<<"$SMOKE")"

# ---------------------------------------------------------------------------
# 2) Pipeline env, data, vector DB (first run only)
# ---------------------------------------------------------------------------
set +u; conda deactivate; conda activate "$PIPE_ENV"; set -u
cd "$REPO"
python prepare_datasets.py --root "$DATA_ROOT" --out-dir "$RESULTS/inputs" $DATASETS
if [ "$MODE" = paper ]; then
    # the paper's own vector DB: its dictionary embedded with fastembed bge-small (CPU, minutes)
    if [ ! -s "$PAPER_DB_DIR/paper_emb.npy" ]; then
        python paper_mode.py --dict "$PAPER_DICT" --out-dir "$PAPER_DB_DIR"
    fi
    cat "$PAPER_DB_DIR/db_info.json"
    USE_DB=$PAPER_DB_DIR
    RUN_ARGS="--mode paper --paper-format $PAPER_FORMAT"
else
USE_DB=$DB_DIR
RUN_ARGS="--embed-model $EMBED_MODEL"
if [ ! -s "$DB_DIR/hpo_embedded.npz" ]; then
    # OBO labels/synonyms + HPO_addons.csv + the paper's dictionary (drop "$PAPER_DICT" for the repo-only DB)
    python build_vector_db.py --obo "$HPO_OBO" --out-dir "$DB_DIR" --embed-model "$EMBED_MODEL" \
        --device cuda --addons HPO_addons.csv "$PAPER_DICT"
fi

# A database built from another ontology file or without the dictionary is not reused.
python - "$DB_DIR/db_info.json" "$HPO_OBO" "$PAPER_DICT" <<'PYEOF'
import hashlib, json, sys
info = json.load(open(sys.argv[1]))
obo_ok = info.get("obo_sha256") == hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()
dict_ok = any(str(a).endswith(sys.argv[3].split("/")[-1]) for a in (info.get("addons") or []))
print(f"DB: HPO {info.get('hpo_data_version')}, {info.get('n_phrases')} phrases, built {info.get('built')}")
if not (obo_ok and dict_ok):
    sys.exit(f"DB in {sys.argv[1].rsplit('/', 1)[0]} was built from another ontology file (match: {obo_ok}) "
             f"or without the paper dictionary (match: {dict_ok}). Set a new DB_DIR or delete this one.")
PYEOF
fi

# ---------------------------------------------------------------------------
# 3) Run + score each dataset
# ---------------------------------------------------------------------------
DB_HASH=$(sha256sum "$USE_DB/hpo_meta.json" | cut -c1-8)
MODE_TAG=$MODE
if [ "$MODE" = paper ]; then MODE_TAG=paper-$PAPER_FORMAT; fi
TAG=${TAG:-${BACKEND}_${MODEL_NAME}_${MODE_TAG}_$(basename "$USE_DB")_${DB_HASH}_t${TEMPERATURE}}   # rebuilt DB -> new results folder
for ds in $DATASETS; do
    OUT="$RESULTS/$TAG/$ds"
    echo "=== $ds -> $OUT"
    python run_rag_hpo.py --input "$RESULTS/inputs/${ds}_input.csv" --id-col doc_id \
        --out-dir "$OUT" --db-dir "$USE_DB" $RUN_ARGS \
        --base-url "$BASE/v1" --model "$MODEL_NAME" \
        --temperature "$TEMPERATURE" --seed "$SEED" --workers "$WORKERS" || true
    if [ -f "$OUT/predictions_long.tsv" ]; then
        python evaluate.py --gold "$RESULTS/inputs/${ds}_gold.tsv" --pred "$OUT/predictions_long.tsv" \
            --obo "$HPO_OBO" --out "$OUT/eval"
    fi
done
echo "done: $RESULTS/$TAG"
