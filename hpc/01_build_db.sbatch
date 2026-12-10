#!/usr/bin/env bash
#SBATCH --job-name=raghpo-db
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Builds the HPO vector DB once (~60k phrases with SapBERT: minutes on a GPU, <1 h on 8 CPUs).
# To use a GPU add:  #SBATCH --gres=gpu:1   and  DEVICE=cuda
# Add your account/partition lines, e.g.  #SBATCH --account=...  #SBATCH --partition=...
set -euo pipefail
source "${REPO_DIR:-$HOME/RAG-HPO-2}/hpc/config.env"
cd "$REPO_DIR"

# Default: notebook DB + the curated HPO_addons.csv phrases described in the paper.
# EXTRA="--no-addons" reproduces the shipped notebook exactly.
"$VENV_DIR/bin/python" build_vector_db.py \
  --obo "$HPO_OBO" \
  --out-dir "$DB_DIR" \
  --embed-model "$EMBED_MODEL_DIR" \
  --device "${DEVICE:-cpu}" \
  ${EXTRA:-}

cat "$DB_DIR/db_info.json"
