#!/usr/bin/env python3
"""
build_vector_db.py - non-interactive version of HPO_Vectorization.ipynb (cell 0).

Builds the two files RAG-HPO needs at run time:
    <out-dir>/hpo_meta.json      constants per HPO ID + one entry per embedded phrase
    <out-dir>/hpo_embedded.npz   float16 embedding matrix (key 'emb'), row-aligned with entries

Differences from the notebook (all optional / output-neutral unless stated):
  * No network access: pass --obo with a local hp.obo (download it on a login node).
  * --embed-model may be a local directory (pre-downloaded SentenceTransformer).
  * Phrases are encoded in batches instead of one by one (same model, same text).
  * Rows are de-duplicated on (hp_id, cleaned phrase). The notebook wrote one row per
    lineage path, i.e. identical vectors several times; retrieval de-duplicates by HPO ID
    anyway, so this only shrinks the index.
  * The term label is stored in the constants so outputs can carry hpo_label.
  * --addons (default: HPO_addons.csv next to this script) adds the curated extra phrases
    described in the paper. The notebook as shipped does NOT read this file; pass
    --no-addons to reproduce the notebook exactly.
  * --drop-obsolete removes obsolete terms (the notebook keeps them).
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pronto
from tqdm import tqdm

ROOT_ID = "HP:0000001"   # All
PHENO_ID = "HP:0000118"  # Phenotypic abnormality
CLEAN_ABNORMALITY = re.compile(r"(?i)^Abnormality of(?: the)?\s*")
DEFAULT_SBERT = "pritamdeka/SapBERT-mnli-snli-scinli-scitail-mednli-stsb"

NEG_PATTERN = re.compile(r"\b(?:decreas(?:e|ed|ing)?|loss(?:es)?|hypo[-]?\w+)\b", re.I)
POS_PATTERN = re.compile(r"\b(?:increas(?:e|ed|ing)?|gain(?:s|ed)?|hyper[-]?\w+)\b", re.I)


# ---------------------------------------------------------------- text cleaning (as notebook)
_PAREN = re.compile(r"\s*\([^)]*\)\s*")


def clean_text(txt: str) -> str:
    txt = _PAREN.sub(" ", txt)
    txt = re.sub(r"\s+", " ", txt).strip().lower()
    txt = re.sub(r"[^\w\s]+$", "", txt)
    return txt


def _sort_by_numeric(entries):
    def key_fn(e):
        digs = "".join(filter(str.isdigit, e))
        return int(digs) if digs else float("inf")
    return sorted(entries, key=key_fn)


# ---------------------------------------------------------------- lineage (as notebook)
def make_lineage_builder(parent_map):
    memo = {}

    def paths_for(hp_id, seen=frozenset()):
        if hp_id in seen:
            return []
        if hp_id in memo:
            return memo[hp_id]
        seen = seen | {hp_id}
        if hp_id == ROOT_ID:
            paths = [[ROOT_ID]]
        else:
            parents = parent_map.get(hp_id, [])
            if not parents:
                paths = [[ROOT_ID, hp_id]]
            else:
                paths = [pp + [hp_id] for p in parents for pp in paths_for(p, seen)]
        memo[hp_id] = paths
        return paths

    return paths_for


def build_hpo_dataframe(obo_path, drop_obsolete=False, limit=None):
    ont = pronto.Ontology(str(obo_path))
    terms = [t for t in ont.terms() if t.id.startswith("HP:")]
    if drop_obsolete:
        terms = [t for t in terms if not t.obsolete]
    if limit:
        terms = terms[:limit]
    parent_map = {t.id: [p.id for p in t.superclasses(distance=1, with_self=False)]
                  for t in ont.terms()}
    label_map = {t.id: t.name for t in ont.terms()}
    lineage_paths = make_lineage_builder(parent_map)

    records = []
    for term in tqdm(terms, desc="Reading HPO terms", unit="term"):
        alt_ids = _sort_by_numeric(list(term.alternate_ids))
        snomedct, umls = [], []
        for xr in term.xrefs:
            ent = xr.id if hasattr(xr, "id") else str(xr)
            pre = ent.partition(":")[0].upper()
            if pre == "UMLS":
                umls.append(ent)
            elif pre.startswith("SNOMED"):
                snomedct.append(ent)

        # The notebook emitted one row per lineage path but its constants kept the
        # first one; we keep the first path only.
        paths = lineage_paths(term.id) or [[ROOT_ID, term.id]]
        path_ids = paths[0]
        lineage_str = " -> ".join(f"{label_map.get(i, i)} ({i})" for i in path_ids)
        if PHENO_ID in path_ids and path_ids.index(PHENO_ID) + 1 < len(path_ids):
            organ = label_map.get(path_ids[path_ids.index(PHENO_ID) + 1], "Other")
        else:
            organ = "Other"
        organ_system = CLEAN_ABNORMALITY.sub("", organ or "Other").title()

        for phrase in [term.name] + [s.description for s in term.synonyms]:
            if not phrase:
                continue
            records.append({
                "hp_id": term.id,
                "label": term.name,
                "phrase": phrase.title(),
                "organ_system": organ_system,
                "lineage": lineage_str,
                "definition": str(term.definition or ""),
                "alt_ids": ";".join(alt_ids),
                "snomedct": ";".join(_sort_by_numeric(snomedct)),
                "umls": ";".join(_sort_by_numeric(umls)),
                "source": "obo",
            })
    return pd.DataFrame(records)


PHRASE_COL_NAMES = ("info", "phrase", "term", "synonym", "text", "label", "name", "key")


def _read_phrase_table(path):
    """Read a phrase -> HPO ID table: HPO_addons.csv (HP_ID, info), the paper's Additional
    file 1 (13073_2025_1521_MOESM1_ESM.csv) or any table with one HP-ID column and one text column.
    The phrase column is picked by name first (info, phrase, term, ...), otherwise the text
    column with the most distinct values; long descriptive columns (lineage, definition) are
    never picked."""
    sep = "\t" if str(path).endswith((".tsv", ".txt")) else ","
    t = pd.read_csv(path, dtype=str, sep=sep).dropna(how="all").dropna(axis=1, how="all")
    hp_col = max(t.columns, key=lambda c: t[c].astype(str).str.fullmatch(r"\s*HP:\d{7}\s*").mean())
    others = [c for c in t.columns if c != hp_col]
    lower = {c.lower().strip(): c for c in others}
    txt_col = next((lower[n] for n in PHRASE_COL_NAMES if n in lower), None)
    if txt_col is None:
        skip = ("lineage", "definition", "def", "organ", "comment", "umls", "snomed", "alt")
        cand = [c for c in others if not any(k in c.lower() for k in skip)] or others
        txt_col = max(cand, key=lambda c: t[c].nunique())
    print(f"{path}: columns {list(t.columns)} -> phrase '{txt_col}', HPO '{hp_col}', {len(t)} rows")
    out = t.rename(columns={hp_col: "HP_ID", txt_col: "info"}).dropna(subset=["HP_ID", "info"])
    if len(out) < 0.5 * len(t):
        print(f"[WARN] only {len(out)} of {len(t)} rows have both a phrase and an HPO ID")
    return out


def add_addons(df, addons_csv):
    add = _read_phrase_table(addons_csv)
    const_cols = ["label", "organ_system", "lineage", "definition", "alt_ids", "snomedct", "umls"]
    consts = df.drop_duplicates("hp_id").set_index("hp_id")[const_cols]
    # map alternate IDs onto their primary term
    alt2primary = {}
    for hp, alts in consts["alt_ids"].items():
        for a in filter(None, (alts or "").split(";")):
            alt2primary[a] = hp
    rows, skipped = [], 0
    for hp, info in zip(add["HP_ID"].str.strip(), add["info"]):
        hp = alt2primary.get(hp, hp)
        if hp not in consts.index:
            skipped += 1
            continue
        r = consts.loc[hp].to_dict()
        r.update(hp_id=hp, phrase=str(info), source="addons")
        rows.append(r)
    print(f"{Path(addons_csv).name}: {len(rows)} phrases added, {skipped} skipped (HPO ID not in this ontology)")
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    ap.add_argument("--obo", required=True, help="local hp.obo")
    ap.add_argument("--out-dir", default=".", help="where hpo_meta.json / hpo_embedded.npz go")
    ap.add_argument("--embed-model", default=DEFAULT_SBERT,
                    help="SentenceTransformer name or local path (must match the one used at run time)")
    ap.add_argument("--device", default=None, help="cpu / cuda (default: auto)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--addons", nargs="+", default=[str(here / "HPO_addons.csv")],
                    help="phrase tables to add (e.g. HPO_addons.csv and the paper's MOESM1 dictionary)")
    ap.add_argument("--no-addons", action="store_true", help="reproduce the notebook exactly")
    ap.add_argument("--drop-obsolete", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="first N terms only (testing)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = build_hpo_dataframe(args.obo, drop_obsolete=args.drop_obsolete, limit=args.limit)
    if not args.no_addons:
        for extra in args.addons:
            df = add_addons(df, extra)
    df.to_csv(out / "hpo_terms_full.csv", index=False)

    df["info"] = df["phrase"].map(clean_text)
    df = df[df["info"] != ""].drop_duplicates(["hp_id", "info"]).reset_index(drop=True)
    print(f"{df.hp_id.nunique()} HPO IDs, {len(df)} unique phrases to embed")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.embed_model, device=args.device)
    emb = model.encode(df["info"].tolist(), batch_size=args.batch_size,
                       convert_to_numpy=True, show_progress_bar=True).astype(np.float16)

    def direction(info):
        return -1 if NEG_PATTERN.search(info) else (1 if POS_PATTERN.search(info) else 0)

    constants = {}
    for r in df.drop_duplicates("hp_id").itertuples(index=False):
        constants[r.hp_id] = {k: getattr(r, k) for k in
                              ("label", "organ_system", "lineage", "definition",
                               "alt_ids", "snomedct", "umls")}
    entries = [{"hp_id": h, "info": i, "direction": direction(i)}
               for h, i in zip(df["hp_id"], df["info"])]

    with open(out / "hpo_meta.json", "w") as f:
        json.dump({"constants": constants, "entries": entries}, f, separators=(",", ":"))
    np.savez_compressed(out / "hpo_embedded.npz", emb=emb)

    obo_sha = hashlib.sha256(Path(args.obo).read_bytes()).hexdigest()
    data_version = next((l.split(":", 1)[1].strip() for l in open(args.obo, encoding="utf-8")
                         if l.startswith("data-version:")), "unknown")
    info = {"obo": str(args.obo), "obo_sha256": obo_sha, "hpo_data_version": data_version,
            "embed_model": args.embed_model, "n_hpo_ids": len(constants), "n_phrases": len(entries),
            "addons": None if args.no_addons else args.addons, "drop_obsolete": args.drop_obsolete,
            "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "db_info.json").write_text(json.dumps(info, indent=2))
    print(f"Saved {len(entries)} embeddings to {out} in {time.time() - t0:.0f}s ({data_version})")


if __name__ == "__main__":
    sys.exit(main())
