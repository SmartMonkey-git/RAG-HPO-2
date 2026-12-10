#!/usr/bin/env python3
"""
evaluate.py - score predictions against a manually annotated standard.

Counting as in the paper: per document TP / FP / FN on exact HPO IDs (unique per document),
precision, recall and F1 per document, then the mean over documents ("macro", the paper's
"average precision / recall / F1"). The macro mean is taken over documents that have at least
one gold ID; a gold document with no predictions scores 0. Also reported: micro scores over
all documents, which include false positives on documents without gold IDs (bio_gs has many).

With --obo, alternate IDs are mapped to their primary ID on both sides, and a second block is
reported for "most specific": in each document, IDs that are ancestors of another ID of the
same document are removed, on both sides (GSC annotations often list a term and its parent).

    python evaluate.py --gold benchmarks/hpo-rag_gold.tsv --pred results/hpo-rag/predictions_long.tsv \
        --obo hp.obo --out results/hpo-rag/eval

gold: columns doc_id, hpo_id (rows with an empty hpo_id declare a document without gold IDs)
pred: predictions_long.tsv / predictions_per_doc.tsv from run_rag_hpo.py, or any table with
      doc_id + hpo_id / hpo_ids. Only documents present in the gold file are scored.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

HP = re.compile(r"HP:\d{7}")


def load_sets(path, id_col="doc_id", hp_cols=("hpo_id", "hpo_ids", "hpo_term", "HPO ID")):
    sep = "\t" if str(path).endswith((".tsv", ".txt")) else ","
    df = pd.read_csv(path, sep=sep, dtype=str).fillna("")
    col = next((c for c in hp_cols if c in df.columns), None)
    if id_col not in df.columns or col is None:
        raise SystemExit(f"{path}: need columns {id_col} and one of {hp_cols}; have {list(df.columns)}")
    sets = {}
    for did, val in zip(df[id_col].str.strip(), df[col]):
        sets.setdefault(did, set()).update(HP.findall(val.replace("HP:HP:", "HP:")))
    return sets


def read_obo(path):
    """Return (alt->primary, child->parents) from an hp.obo, without extra dependencies."""
    alt, parents, cur = {}, {}, None
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line == "[Term]":
            cur = None
        elif line.startswith("id: HP:"):
            cur = line[4:]
            parents.setdefault(cur, set())
        elif cur and line.startswith("alt_id: HP:"):
            alt[line[8:].strip()] = cur
        elif cur and line.startswith("is_a: HP:"):
            parents[cur].add(line[6:16])
    return alt, parents


def ancestors_fn(parents):
    memo = {}

    def anc(t):
        if t not in memo:
            memo[t] = set()
            out = set()
            for p in parents.get(t, ()):
                out |= {p} | anc(p)
            memo[t] = out
        return memo[t]
    return anc


def most_specific(s, anc):
    drop = set()
    for t in s:
        drop |= anc(t) & s
    return s - drop


def score(gold, pred):
    rows = []
    for did, g in gold.items():
        p = pred.get(did, set())
        tp, fp, fn = len(g & p), len(p - g), len(g - p)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"doc_id": did, "n_gold": len(g), "n_pred": len(p), "TP": tp, "FP": fp, "FN": fn,
                     "precision": prec, "recall": rec, "F1": f1})
    return pd.DataFrame(rows)


def summarise(per, label):
    has = per[per.n_gold > 0]
    tp, fp, fn = per.TP.sum(), per.FP.sum(), per.FN.sum()
    mp = tp / (tp + fp) if tp + fp else 0.0
    mr = tp / (tp + fn) if tp + fn else 0.0
    return {"set": label, "n_docs": len(per), "docs_with_gold": len(has), "TP": tp, "FP": fp, "FN": fn,
            "macro_P": has.precision.mean(), "macro_R": has.recall.mean(), "macro_F1": has.F1.mean(),
            "micro_P": mp, "micro_R": mr, "micro_F1": 2 * mp * mr / (mp + mr) if mp + mr else 0.0,
            "FP_on_docs_without_gold": per[per.n_gold == 0].FP.sum()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--obo", default=None, help="hp.obo: map alt IDs and add 'most specific' scores")
    ap.add_argument("--out", default=None, help="prefix for <out>_per_doc.tsv and <out>_summary.tsv")
    a = ap.parse_args()
    gold, pred = load_sets(a.gold), load_sets(a.pred)

    blocks, per_all = [], None
    if a.obo:
        alt, parents = read_obo(a.obo)
        canon = lambda s: {alt.get(t, t) for t in s}
        gold = {k: canon(v) for k, v in gold.items()}
        pred = {k: canon(v) for k, v in pred.items()}
    per_all = score(gold, pred)
    blocks.append(summarise(per_all, "exact / all"))
    if a.obo:
        anc = ancestors_fn(parents)
        g2 = {k: most_specific(v, anc) for k, v in gold.items()}
        p2 = {k: most_specific(v, anc) for k, v in pred.items()}
        blocks.append(summarise(score(g2, p2), "exact / most specific"))
    summ = pd.DataFrame(blocks)
    with pd.option_context("display.width", 200):
        print(summ.round(3).to_string(index=False))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        per_all.to_csv(f"{a.out}_per_doc.tsv", sep="\t", index=False)
        summ.to_csv(f"{a.out}_summary.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
