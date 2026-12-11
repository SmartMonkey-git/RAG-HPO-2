#!/usr/bin/env python3
"""
paper_mode.py - the RAG-HPO pipeline as it stood when the paper's results were made.

Source: RAG-HPO.ipynb and system_prompts.json at upstream commit 6062c96 (2024-12-18,
uploaded with "test cases used in paper"), with the more forgiving JSON parsing of
4f24f5d (2025-01-03). The algorithm is identical in both. From July 2025 the repo uses a
different pipeline (SapBERT, categories, new prompts), which is what run_rag_hpo.py runs.

Pipeline, ported line by line:
  1. LLM + paper_prompts.json system_message_I -> {"findings": [str, ...]} (abnormal only).
  2. Each finding is embedded with fastembed BAAI/bge-small-en-v1.5, searched in a FAISS
     IndexFlatL2 (k=800); the first 20 distinct metadata entries are kept.
  3. Finding lower-cased; local match: fuzzy (ratio > 80) and substring hits are appended to
     the entry list (and so shown twice to the LLM); only an exact match assigns an ID.
  4. Otherwise LLM + system_message_II gets "Query / Original Sentence / Context: - x (y)"
     and every HP:nnn in its reply is kept (one phrase can give several IDs).

The vector database is the paper's own Additional file 1 (13073_2025_1521_MOESM1_ESM.csv,
columns HP_ID, info, lineage): it is the HP_DB csv the paper-era HPO_Vectorization.ipynb
writes next to the embeddings, one row per embedded text.

Metadata format (--paper-format). The published builder stores {"info": text, "hp_id": id}
but the matching code was written for {text: id}:
  phrase_key  {text: id}: exact matching works, the LLM sees "- short stature (HP:0004322)"
  info_hpid   {"info": text, "hp_id": id}, exactly as published: no local exact matches,
              the LLM sees "- info (short stature)" and "- hp_id (HP:0004322)" lines
Which one the authors ran is not recorded; run both and compare with the paper.
"""
import json
import re
import string
import threading
from pathlib import Path

import faiss
import numpy as np
from rapidfuzz import fuzz

PAPER_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
SEARCH_K = 800
KEEP_UNIQUE = 20


# ------------------------------------------------------------------ database
def build_paper_db(dict_csv, out_dir, embed_model=PAPER_EMBED_MODEL, batch_size=256):
    """Embed every row of the paper's dictionary (column 'info') with fastembed."""
    import pandas as pd
    from fastembed import TextEmbedding
    t = pd.read_csv(dict_csv, dtype=str, usecols=["HP_ID", "info"])
    t = t.dropna(subset=["HP_ID", "info"])
    entries = [{"hp_id": h.strip(), "info": i} for h, i in zip(t["HP_ID"], t["info"])]
    model = TextEmbedding(model_name=embed_model)
    emb = np.vstack([np.asarray(v, dtype=np.float32)
                     for v in model.embed([e["info"] for e in entries], batch_size=batch_size)])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "hpo_meta.json").write_text(json.dumps({"entries": entries}))
    np.save(out / "paper_emb.npy", emb)
    (out / "db_info.json").write_text(json.dumps({"source": str(dict_csv), "embed_model": embed_model,
                                                  "n_entries": len(entries), "dim": int(emb.shape[1])}, indent=2))
    return len(entries)


# ------------------------------------------------------------------ helpers (as notebook)
def extract_findings(response_content):
    sanitized = (response_content or "").replace("```", "").strip()
    start, end = sanitized.find("{"), sanitized.rfind("}")
    if start == -1 or end == -1 or start > end:
        return []
    try:
        data = json.loads(sanitized[start:end + 1])
        findings = data.get("findings", []) if isinstance(data, dict) else []
        return findings if isinstance(findings, list) else []
    except json.JSONDecodeError:
        return []


def clean_and_parse(json_str):
    try:
        json_str = json_str.replace("'", '"')
        json_str = re.sub(r"\s+", " ", json_str)
        return json.loads(json_str)
    except json.JSONDecodeError:
        return None


def process_unique_metadata(metadata):
    out = []
    for item in metadata:
        try:
            d = json.loads(item)
            out.append(json.dumps({k.lower(): v for k, v in d.items()}))
        except (json.JSONDecodeError, TypeError, AttributeError):
            continue
    return out


def clean_text(text):
    return text.lower().translate(str.maketrans("", "", string.punctuation)).strip()


def _ratio(a, b):  # fuzzywuzzy's fuzz.ratio returns a rounded int
    return int(round(fuzz.ratio(a, b)))


def extract_hpo_term(phrase, metadata_list):
    """As in the notebook, including appending to metadata_list in place."""
    cleaned_phrase = clean_text(phrase)
    fuzzy_matches = []
    for metadata in metadata_list:
        try:
            md = json.loads(metadata) if isinstance(metadata, str) else metadata
            for term, hp_id in md.items():
                if _ratio(cleaned_phrase, clean_text(term)) > 80:
                    fuzzy_matches.append({term: hp_id})
        except (json.JSONDecodeError, TypeError, AttributeError):
            continue
    if fuzzy_matches:
        metadata_list.extend(json.dumps(m) for m in fuzzy_matches)
    exact_matches = []
    for metadata in metadata_list:
        try:
            md = json.loads(metadata) if isinstance(metadata, str) else metadata
            for term, hp_id in md.items():
                if clean_text(term) in cleaned_phrase:
                    exact_matches.append({term: hp_id})
        except (json.JSONDecodeError, TypeError, AttributeError):
            continue
    if exact_matches:
        metadata_list.extend(json.dumps(m) for m in exact_matches)
    for metadata in metadata_list:
        if not metadata.strip():
            continue
        try:
            md = json.loads(metadata) if isinstance(metadata, str) else metadata
            for term, hp_id in md.items():
                if cleaned_phrase == clean_text(term):
                    return hp_id
        except (json.JSONDecodeError, TypeError, AttributeError):
            continue
    return None


# ------------------------------------------------------------------ pipeline
class PaperPipeline:
    def __init__(self, llm, prompts, db_dir, fmt="phrase_key", embed_model=PAPER_EMBED_MODEL, embedder=None):
        if fmt not in ("phrase_key", "info_hpid"):
            raise ValueError(f"unknown paper format {fmt}")
        self.llm, self.sys_I, self.sys_II = llm, prompts["system_message_I"], prompts["system_message_II"]
        db = Path(db_dir)
        self.entries = json.loads((db / "hpo_meta.json").read_text())["entries"]
        emb = np.load(db / "paper_emb.npy").astype(np.float32)
        self.index = faiss.IndexFlatL2(emb.shape[1])
        self.index.add(emb)
        if fmt == "phrase_key":
            self.meta = [json.dumps({e["info"]: e["hp_id"]}) for e in self.entries]
        else:
            self.meta = [json.dumps({"info": e["info"], "hp_id": e["hp_id"]}) for e in self.entries]
        self.labels = {}
        for e in self.entries:
            self.labels.setdefault(e["hp_id"], e["info"])
        if embedder is None:
            from fastembed import TextEmbedding
            embedder = TextEmbedding(model_name=embed_model)
        self.embedder = embedder
        self._lock = threading.Lock()

    def _search(self, finding):
        with self._lock:
            q = np.array(list(self.embedder.embed([finding]))[0]).astype(np.float32).reshape(1, -1)
            dist, idx = self.index.search(q, SEARCH_K)
        seen, unique, cands = set(), [], []
        for d, i in zip(dist[0], idx[0]):
            if i < 0:
                continue
            s = self.meta[i]
            if s not in seen:
                seen.add(s)
                unique.append(s)
                cands.append([self.entries[i]["hp_id"], round(float(d), 4)])
                if len(unique) == KEEP_UNIQUE:
                    break
        return unique, cands

    def _map_with_llm(self, phrase, sentence, metadata_list):
        items = []
        for item in metadata_list:
            parsed = clean_and_parse(item)
            if parsed:
                for description, hp_id in parsed.items():
                    items.append(f"- {description} ({hp_id})")
        human = (f"Query: {phrase}\n"
                 f"Original Sentence: {sentence}\n"
                 f"Context: The following related information is available to assist in determining the appropriate HPO terms:\n"
                 + "\n".join(items))
        resp = self.llm.query(human, self.sys_II)
        return re.findall(r"HP:\d+", resp or ""), resp

    def process(self, doc_id, note):
        note = str(note)
        raw1 = self.llm.query(note, self.sys_I)
        findings = [f if isinstance(f, str) else json.dumps(f) for f in extract_findings(raw1)]
        sentences = note.split(".")
        terms = []
        for finding in findings:
            if not finding.strip():
                continue
            unique, cands = self._search(finding)
            fw = set(re.findall(r"\b\w+\b", finding.lower()))
            best, best_n = None, 0
            for s in sentences:
                n = len(fw & set(re.findall(r"\b\w+\b", s.lower())))
                if n > best_n:
                    best_n, best = n, s.strip()
            phrase = finding.lower()
            metadata_list = process_unique_metadata(unique)
            hp = extract_hpo_term(phrase, metadata_list)
            base = {"phrase": phrase, "category": "Abnormal", "original_sentence": best, "candidates": cands}
            if hp:
                hp = str(hp).replace("HP:HP:", "HP:")
                terms.append({**base, "hpo_id": hp, "hpo_label": self.labels.get(hp, ""), "method": "exact_local",
                              "llm_parse_reason": "", "raw_llm_resp": ""})
                continue
            ids, resp = self._map_with_llm(phrase, best, metadata_list)
            if not ids:
                terms.append({**base, "hpo_id": None, "hpo_label": "", "method": "no_candidate_fit",
                              "llm_parse_reason": "no_hpo_found", "raw_llm_resp": resp})
            for k, h in enumerate(ids):
                terms.append({**base, "hpo_id": h, "hpo_label": self.labels.get(h, ""), "method": "llm",
                              "llm_parse_reason": "ok" if k == 0 else f"extra_id_{k}", "raw_llm_resp": resp})
        return {"doc_id": doc_id, "status": "ok", "n_findings": len(findings),
                "findings": [{"phrase": f, "category": "Abnormal"} for f in findings],
                "terms": terms, "raw_extraction": raw1}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Build the paper-mode vector DB from the paper's dictionary")
    ap.add_argument("--dict", required=True, help="13073_2025_1521_MOESM1_ESM.csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--embed-model", default=PAPER_EMBED_MODEL)
    a = ap.parse_args()
    n = build_paper_db(a.dict, a.out_dir, a.embed_model)
    print(f"Paper DB: {n} entries embedded with {a.embed_model} -> {a.out_dir}")
