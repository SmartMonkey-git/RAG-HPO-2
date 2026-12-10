#!/usr/bin/env bash
# Run ONCE on a login node (needs internet): environments, HPO ontology, model weights.
#   bash hpc/00_setup.sh            # everything
#   SKIP_LLM=1 bash hpc/00_setup.sh # skip the 140 GB LLM download (e.g. if you use an API)
set -euo pipefail
source "$(dirname "$0")/config.env"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
mkdir -p "$WORK_DIR" "$HF_HOME" "$RESULTS_DIR" "$WORK_DIR/models" "$REPO_DIR/logs"

# Load a Python >= 3.10 first if the system one is older, e.g.:  module load python/3.11
PY=${PY:-python3}

echo "== pipeline env: $VENV_DIR"
if [ ! -x "$VENV_DIR/bin/python" ]; then "$PY" -m venv "$VENV_DIR"; fi
"$VENV_DIR/bin/pip" install -q --upgrade pip
"$VENV_DIR/bin/pip" install -q -r "$REPO_DIR/hpc/requirements-hpc.txt"

echo "== vLLM env: $WORK_DIR/vllm-venv (skip if you use a module or container)"
if [ -z "${SKIP_VLLM:-}" ] && [ ! -x "$WORK_DIR/vllm-venv/bin/vllm" ]; then
  "$PY" -m venv "$WORK_DIR/vllm-venv"
  "$WORK_DIR/vllm-venv/bin/pip" install -q --upgrade pip
  "$WORK_DIR/vllm-venv/bin/pip" install -q vllm
fi

echo "== HPO ontology $HPO_RELEASE"
if [ ! -s "$HPO_OBO" ]; then
  curl -fL -o "$HPO_OBO" \
    "https://github.com/obophenotype/human-phenotype-ontology/releases/download/${HPO_RELEASE}/hp.obo"
fi
grep -m1 '^data-version' "$HPO_OBO"

echo "== models"
"$VENV_DIR/bin/python" - <<EOF
import os
from huggingface_hub import snapshot_download
snapshot_download("$EMBED_MODEL_ID", local_dir="$EMBED_MODEL_DIR")
print("embedding model ->", "$EMBED_MODEL_DIR")
if not os.environ.get("SKIP_LLM"):
    snapshot_download("$LLM_MODEL_ID", local_dir="$LLM_MODEL_DIR",
                      allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"])
    print("LLM ->", "$LLM_MODEL_DIR")
EOF

echo "== benchmark files from the paper (CSC / GSC) -> $REPO_DIR/benchmarks"
"$VENV_DIR/bin/python" "$REPO_DIR/extract_benchmarks.py"
echo "Setup done. Next: sbatch hpc/01_build_db.sbatch"
