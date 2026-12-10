#!/usr/bin/env python3
"""
prepare_datasets.py - turn folder datasets (text/<doc_id> + annotation/<doc_id>) into the
two files run_rag_hpo.py and evaluate.py read:

    <out-dir>/<name>_input.csv   doc_id, clinical_note
    <out-dir>/<name>_gold.tsv    doc_id, hpo_id        (one row per unique ID per document)

Any HP:nnnnnnn in an annotation file counts as a gold ID, so all three layouts work:
    GSC_2024   "14:27<TAB>HP:0001156<TAB>brachydactyly"
    bio_gs     "[14<TAB>32]<TAB>[HP:0000218 | high arched palate]"
    hpo-rag    "HP:0001513"   (identical to the paper's CSC manual annotations)
Documents whose annotation file has no ID are kept in the input and listed in the gold file
as doc_id with an empty hpo_id, so evaluate.py can count false positives on them.

    python prepare_datasets.py --root /path/to/datasets --out-dir benchmarks \
        GSC_2024 bio_gs hpo-rag
"""
import argparse
import re
from pathlib import Path

import pandas as pd

HP = re.compile(r"HP:\d{7}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder that holds the dataset folders")
    ap.add_argument("--out-dir", default="benchmarks")
    ap.add_argument("names", nargs="+")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.names:
        d = Path(a.root) / name
        inp, gold = [], []
        for f in sorted((d / "text").iterdir()):
            if f.name.startswith("."):
                continue
            text = f.read_text(encoding="utf-8", errors="replace").strip()
            inp.append({"doc_id": f.name, "clinical_note": text})
            ann = d / "annotation" / f.name
            ids = list(dict.fromkeys(HP.findall(ann.read_text(errors="replace")))) if ann.exists() else []
            gold += [{"doc_id": f.name, "hpo_id": h} for h in ids] or [{"doc_id": f.name, "hpo_id": ""}]
        pd.DataFrame(inp).to_csv(out / f"{name}_input.csv", index=False)
        g = pd.DataFrame(gold)
        g.to_csv(out / f"{name}_gold.tsv", sep="\t", index=False)
        n_empty = (g.groupby("doc_id").hpo_id.apply(lambda s: (s != "").sum()) == 0).sum()
        print(f"{name}: {len(inp)} documents, {(g.hpo_id != '').sum()} gold IDs, {n_empty} documents without gold IDs")


if __name__ == "__main__":
    main()
