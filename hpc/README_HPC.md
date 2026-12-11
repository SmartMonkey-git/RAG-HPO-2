# Running RAG-HPO in batch on a SLURM cluster

The notebooks in this repo are interactive (`input()` prompts, fixed temp files in the working
directory), so they cannot run as batch jobs. These files wrap the same algorithm in scripts:

| file | what it does |
|---|---|
| `build_vector_db.py` | `HPO_Vectorization.ipynb` as a script: hp.obo (+ `HPO_addons.csv`) to `hpo_meta.json` + `hpo_embedded.npz` |
| `run_rag_hpo.py` | `RAG-HPO.ipynb` as a script: one input table in, predicted HPO terms per document out |
| `evaluate.py` | per-document TP/FP/FN and mean precision/recall/F1, counted as in the paper |
| `extract_benchmarks.py` | writes the paper's CSC and GSC notes and gold annotations from the xlsx to `benchmarks/` |
| `hpc/config.env` | all paths and settings, edited once |
| `hpc/00_setup.sh` | login node: Python envs, hp.obo, model weights |
| `hpc/01_build_db.sbatch` | builds the vector DB once |
| `hpc/02_run_dataset.sbatch` | array job: one task per row of `hpc/datasets.tsv`; starts vLLM, runs, scores if gold exists |

## Steps

```bash
git clone <your fork> ~/RAG-HPO-2 && cd ~/RAG-HPO-2
nano hpc/config.env                  # WORK_DIR, GPU count (TP_SIZE), model, vLLM launch
huggingface-cli login                # after accepting the Llama 3.1 licence on its HF page
bash hpc/00_setup.sh                 # login node, needs internet; ~140 GB for the 70B model
sbatch hpc/01_build_db.sbatch        # once
nano hpc/datasets.tsv                # your three datasets (name, file, id column, text column, gold or -)
sbatch --array=0 hpc/02_run_dataset.sbatch     # 1) the paper's CSC: checks the set-up
sbatch --array=1-3 hpc/02_run_dataset.sbatch   # 2) your three datasets
```

Add your site's `#SBATCH --account/--partition` lines to the two `.sbatch` files and
`mkdir -p logs` in the repo before submitting (setup does this).

Input files can be csv, tsv, jsonl or xlsx; one row per document, with an ID column and a
text column. Re-submitting a job resumes: documents with a checkpoint in `docs/` are skipped,
and failed ones (listed in `errors.tsv`) are retried.

## Outputs (per dataset, in `$RESULTS_DIR/<name>/`)

* `predictions_per_doc.tsv`: `doc_id, status, n_hpo, hpo_ids, hpo_labels`. Every input document
  has a row, including those with no terms. IDs are unique per document and `;`-separated.
* `predictions_long.tsv`: one row per extracted abnormal phrase: `phrase, hpo_id, hpo_label,
  method` (`exact_local` = matched locally without the second LLM call, `llm`, `fallback_local`,
  `no_candidate_fit` = no ID assigned), plus the source sentence.
* `predictions.jsonl`: everything, including Normal/Family-history/Suspected phrases the LLM
  extracted and the raw LLM replies.
* `run_manifest.shard0.json`: model, temperature, seed, HPO version and hashes of the prompts,
  DB and input, so you can report the exact set-up.
* `eval_summary.tsv` / `eval_per_doc.tsv`: only if a gold file is given.

## Checking against the paper

On the CSC (112 scored case reports) the paper reports, for RAG-HPO + LLaMA-3.1 70B:
mean precision 0.81, recall 0.76, F1 0.78 (Table 4). `evaluate.py` counts per case the
same way the paper's spreadsheet does (checked: it reproduces the per-case TP/FP/FN of the
ChatGPT o1, 4o and Copilot rows in `Premium LLM Comparison` exactly).

Expect some gap even with a correct set-up, because the code in this repo is not the code
version used for the paper:

* embeddings: the current code uses SapBERT (sentence-transformers); the paper describes fastembed;
* 15 candidates per phrase in the code vs 20 in the paper;
* the vector DB: OBO labels + synonyms + `HPO_addons.csv` gives ~45k phrases, the paper
  describes >54k (its extra LLM-generated synonyms are not all in the repo);
* the paper used Groq's hosted LLaMA-3.1 70B; temperature is not stated (notebook default 0.2);
* HPO release (pin `HPO_RELEASE=v2024-08-13` in `config.env` to match the paper).

## Changes compared with the notebooks

The algorithm, prompts and retrieval parameters are unchanged. Differences:

* `"No Candidate Fit"` is no longer written as if it were an HPO ID; such phrases have an empty
  `hpo_id` and are left out of the per-document term lists (the paper's scoring script also
  dropped rows without an HPO ID).
* Documents with no abnormal findings appear in the output with 0 terms (the notebook dropped them).
* `<think>...</think>` blocks from reasoning models are stripped before JSON parsing.
* No daily token budget (needs `tiktoken` downloads); `--qpm` limits the request rate for hosted APIs.
* `build_vector_db.py` reads `HPO_addons.csv` by default (the notebook does not; `--no-addons`
  restores the notebook DB) and stores one row per (HPO ID, phrase) instead of one per lineage path.

## Sizing

Per document: one extraction call plus one mapping call per abnormal phrase that the local
matcher cannot resolve. The paper saw up to 45 s per note on Groq, run one at a time. With a local
vLLM server and `WORKERS=16`, a few hundred notes should take well under an hour on 4 x A100 80GB
once the model has loaded (loading a 70B model takes 5-15 min per job). For very large datasets,
split one dataset over several array tasks with `--shard-index i --num-shards n` and finish
with `--merge-only`.

**Data protection:** with the local vLLM server, no text leaves the cluster. If you switch to a
hosted API (`EXTERNAL_API=1`), the notes are sent to that provider.

## sc cluster (`hpc/run_sc.slurm`)

One job, model loaded once, datasets `hpo-rag GSC_2024 bio_gs` in turn, each scored with
`evaluate.py --obo` (exact/all and exact/most-specific, macro as in the paper plus micro).

* `BACKEND=llamacpp` (default): the existing Q4_K_M GGUF on 1 x A100 80GB, 4 parallel slots.
* `BACKEND=vllm`: unquantised bf16 on 2 x H200 (pgpu), or FP8 on 1 x H200.
* The vector DB is built on first run from hp.obo + `HPO_addons.csv` + the paper's
  dictionary (Additional file 1, `13073_2025_1521_MOESM1_ESM.csv`).
* `prepare_datasets.py` reads the `text/<id>` + `annotation/<id>` folders; documents with an
  empty annotation file are kept and their predictions count as false positives (micro scores).

`hpo-rag` is the paper's CSC: its 116 annotation files are identical to the paper's manual
annotations, so it is the replication check (paper: macro P 0.81 / R 0.76 / F1 0.78).
In `GSC_2024`, 449 of the 1823 gold IDs (25%) are ancestors of another gold ID in the same
document; RAG-HPO picks one most-specific term per phrase, so "exact / all" recall is capped
there, and "most specific" is the fairer number.

## Paper mode (`--mode paper`, `MODE=paper`)

The repo's pipeline was rewritten in July 2025 (SapBERT, categorised extraction, new prompts).
The paper's results come from the version of December 2024 / January 2025, which
`paper_mode.py` ports line by line: fastembed `BAAI/bge-small-en-v1.5`, FAISS L2 search
(k = 800, first 20 distinct entries), exact-match-only local assignment, the paper-era
prompts (`paper_prompts.json`, from upstream commit 6b00779) and every HP ID in the LLM's
reply kept. Its vector DB is the paper's Additional file 1, which is the table the paper-era
builder embeds. `PAPER_FORMAT` chooses between the two metadata layouts the published code
is inconsistent about (see the docstring of `paper_mode.py`).
