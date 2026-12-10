#!/usr/bin/env python3
"""
diagnose.py - where does RAG-HPO lose points on an annotated dataset?

    python diagnose.py --gold results/inputs/hpo-rag_gold.tsv \
        --run-dir results/<tag>/hpo-rag --obo hp@2024-08-13.obo

Every missed gold ID (FN) gets the first class that applies:
  near_miss_hierarchy      a predicted ID of the same document is its ancestor or descendant
  retrieved_not_chosen     it was among the retrieved candidates of an extracted phrase,
                           but the local matcher / LLM picked another ID
  extracted_as_non_abnormal  an extracted phrase whose text matches its label or a synonym
                           (fuzzy >= 90) was categorised Normal / Family History / Suspected / ...
  not_retrieved_or_not_extracted  none of the above: no extracted phrase led to it
Every wrong prediction (FP) is near_miss_hierarchy or other, split by how it was assigned
(exact_local / llm / fallback_local).
Writes <run-dir>/diag_fn.tsv and <run-dir>/diag_fp.tsv for reading the cases themselves.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from evaluate import ancestors_fn, load_sets, read_obo


def read_names(obo):
    names, cur = {}, None
    for line in open(obo, encoding="utf-8"):
        line = line.strip()
        if line.startswith("id: HP:"):
            cur = line[4:]
            names[cur] = []
        elif cur and line.startswith("name: "):
            names[cur].append(line[6:])
        elif cur and line.startswith("synonym: "):
            m = re.match(r'synonym: "(.*?)"', line)
            if m:
                names[cur].append(m.group(1))
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--obo", required=True)
    a = ap.parse_args()
    run = Path(a.run_dir)

    alt, parents = read_obo(a.obo)
    anc = ancestors_fn(parents)
    names = read_names(a.obo)
    canon = lambda h: alt.get(h, h)
    gold = {d: {canon(h) for h in s} for d, s in load_sets(a.gold).items()}
    recs = {r["doc_id"]: r for r in map(json.loads, open(run / "predictions.jsonl"))}

    fn_rows, fp_rows, stats = [], [], Counter()
    cat_counts = Counter()
    for did, g in gold.items():
        r = recs.get(did, {"terms": [], "findings": []})
        for f in r["findings"]:
            cat_counts[str(f.get("category"))] += 1
        pred = {}
        for t in r["terms"]:
            if t["hpo_id"]:
                pred.setdefault(canon(t["hpo_id"]), t)
        stats["docs"] += 1
        stats["gold"] += len(g)
        stats["abnormal_phrases"] += len(r["terms"])
        stats["no_candidate_fit"] += sum(t["method"] == "no_candidate_fit" for t in r["terms"])
        stats["pred_unique"] += len(pred)
        cands = {}
        for t in r["terms"]:
            for hp, _sim in t.get("candidates", []):
                cands.setdefault(canon(hp), t)
        non_abn = [f for f in r["findings"] if f.get("category") != "Abnormal"]

        for h in sorted(g - set(pred)):
            fam = anc(h) | {d for d in pred if h in anc(d)}
            hit = next((p for p in pred if p in fam), None)
            if hit:
                cls, detail = "near_miss_hierarchy", f"predicted {hit} {names.get(hit, [''])[0]}"
            elif h in cands:
                t = cands[h]
                cls, detail = "retrieved_not_chosen", f"phrase '{t['phrase']}' -> {t['hpo_id']} ({t['method']})"
            else:
                labels = [n.lower() for n in names.get(h, [])]
                m = next((f for f in non_abn if labels and max(
                    fuzz.token_set_ratio(str(f.get("phrase", "")).lower(), n) for n in labels) >= 90), None)
                if m:
                    cls, detail = "extracted_as_non_abnormal", f"'{m.get('phrase')}' as {m.get('category')}"
                else:
                    cls, detail = "not_retrieved_or_not_extracted", ""
            fn_rows.append({"doc_id": did, "gold_id": h, "gold_label": names.get(h, [""])[0],
                            "class": cls, "detail": detail})

        for p, t in pred.items():
            if p in g:
                stats[f"tp_{t['method']}"] += 1
                continue
            fam = anc(p) | {x for x in g if p in anc(x)}
            near = next((x for x in g if x in fam), None)
            fp_rows.append({"doc_id": did, "pred_id": p, "pred_label": names.get(p, [""])[0],
                            "phrase": t["phrase"], "method": t["method"],
                            "class": "near_miss_hierarchy" if near else "other",
                            "related_gold": near or ""})

    fn, fp = pd.DataFrame(fn_rows), pd.DataFrame(fp_rows)
    fn.to_csv(run / "diag_fn.tsv", sep="\t", index=False)
    fp.to_csv(run / "diag_fp.tsv", sep="\t", index=False)

    n = stats["docs"]
    print(f"Documents {n}: per document {stats['gold'] / n:.1f} gold IDs, "
          f"{stats['abnormal_phrases'] / n:.1f} abnormal phrases extracted, "
          f"{stats['pred_unique'] / n:.1f} unique predicted IDs, "
          f"{stats['no_candidate_fit']} phrases with no ID in total")
    print("Categories the LLM gave all extracted phrases:", dict(cat_counts.most_common()))
    print(f"\nMissed gold IDs (FN = {len(fn)}):")
    print(fn["class"].value_counts().to_frame("n").assign(share=lambda d: (d.n / d.n.sum()).round(3)).to_string())
    print(f"\nWrong predictions (FP = {len(fp)}):")
    if len(fp):
        print(pd.crosstab(fp["method"], fp["class"], margins=True).to_string())
    tp = {k[3:]: v for k, v in stats.items() if k.startswith("tp_")}
    fpm = fp["method"].value_counts().to_dict() if len(fp) else {}
    print("\nPrecision by how the ID was assigned:")
    for m in sorted(set(tp) | set(fpm)):
        t_, f_ = tp.get(m, 0), fpm.get(m, 0)
        print(f"  {m:15s} {t_:5d} right {f_:5d} wrong  precision {t_ / (t_ + f_):.3f}")
    print(f"\nCases: {run / 'diag_fn.tsv'}  {run / 'diag_fp.tsv'}")


if __name__ == "__main__":
    main()
