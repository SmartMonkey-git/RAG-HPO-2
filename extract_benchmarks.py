#!/usr/bin/env python3
"""
extract_benchmarks.py - pull the paper's two benchmark sets out of
'RAG-HPO Tests and Data Analysis copy.xlsx' into plain files:

    benchmarks/CSC_input.csv   doc_id, clinical_note   (case study cohort, 112 scored cases)
    benchmarks/CSC_gold.tsv    doc_id, hpo_id, hpo_description
    benchmarks/GSC_input.csv   doc_id, clinical_note   (gold standard corpora subset)
    benchmarks/GSC_gold.tsv    doc_id, hpo_id, hpo_description

Running the CSC through run_rag_hpo.py and evaluate.py is the check that your HPC set-up
reproduces the paper (LLaMA-3.1 70B: mean P 0.81, R 0.76, F1 0.78 on the CSC).
"""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=str(HERE / "RAG-HPO Tests and Data Analysis copy.xlsx"))
    ap.add_argument("--out-dir", default=str(HERE / "benchmarks"))
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sheets = pd.read_excel(a.xlsx, sheet_name=None, dtype=str)
    get = lambda name: next(v for k, v in sheets.items() if k.strip() == name)

    csc_in = get("CSC Input").rename(columns={"Case": "doc_id"})
    csc_gold = get("CSC Manual Annotations").rename(columns={"Patient ID": "doc_id", "hpo_term": "hpo_id"})
    gsc_in = get("GSC Input").rename(columns={"patient_id": "doc_id", "ID": "source_id"})
    gsc_gold = get("GSC Manual Annotations").rename(columns={"Patient ID": "doc_id", "hpo_term": "hpo_id",
                                                             "ID": "source_id"})
    for name, inp, gold in (("CSC", csc_in, csc_gold), ("GSC", gsc_in, gsc_gold)):
        inp = inp.dropna(subset=["doc_id", "clinical_note"])
        gold = gold.dropna(subset=["doc_id", "hpo_id"])
        gold = gold[gold["hpo_id"].str.contains("HP:", na=False)]
        inp["doc_id"] = inp["doc_id"].str.strip()
        gold["doc_id"] = gold["doc_id"].str.strip()
        inp.to_csv(out / f"{name}_input.csv", index=False)
        gold.to_csv(out / f"{name}_gold.tsv", sep="\t", index=False)
        scored = inp["doc_id"].isin(gold["doc_id"]).sum()
        print(f"{name}: {len(inp)} notes ({scored} with annotations), {len(gold)} gold rows")


if __name__ == "__main__":
    main()
