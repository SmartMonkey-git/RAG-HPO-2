#!/usr/bin/env python3
"""
run_rag_hpo.py - non-interactive batch runner for RAG-HPO (from RAG-HPO.ipynb, cell 0).

    python run_rag_hpo.py --input notes.csv --id-col doc_id --text-col text \
        --out-dir results/mydataset --db-dir hpo_db \
        --base-url http://localhost:8000/v1 --model llama-3.1-70b-instruct

Algorithm (unchanged from the notebook):
  1. LLM + system_message_I extracts phrases with a category; only 'Abnormal' go on.
  2. Each phrase is embedded (SapBERT by default) and the 15 best unique HPO IDs are
     retrieved from FAISS (top_k=500, similarity threshold 0.35, token-overlap rule).
  3. Local exact / bag-of-words / fuzzy (>=80) matching assigns an HPO ID if it can.
  4. Otherwise the LLM + system_message_II picks one ID from the candidates;
     if that fails, the local matcher is tried again on the normalised phrase.

What is new: CLI instead of input(), one checkpoint file per document (safe to kill and
re-run, safe to shard across array tasks), concurrent requests for local servers,
retries on HTTP errors, and per-document output tables.

Outputs in --out-dir:
  predictions_long.tsv     one row per extracted Abnormal phrase (hpo_id may be empty)
  predictions_per_doc.tsv  one row per input document: unique HPO IDs and labels
  predictions.jsonl        full record per document (all categories, raw LLM replies)
  errors.tsv               documents that failed (re-run the same command to retry them)
  run_manifest.json        model, prompts, DB and parameter fingerprint of the run
  docs/                    per-document checkpoints
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import traceback
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
import pandas as pd
import requests
from rapidfuzz import fuzz as rfuzz
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
DEFAULT_SBERT = "pritamdeka/SapBERT-mnli-snli-scinli-scitail-mednli-stsb"

# Retrieval parameters exactly as in the notebook
TOP_K = 500
SIM_THRESHOLD = 0.35
KEEP_TOP = 15
FUZZY_MIN = 80


# =========================================================== LLM client
class LLMClient:
    """OpenAI-compatible /chat/completions client, thread-safe, with rate limit and retries."""

    def __init__(self, base_url, model, api_key="EMPTY", temperature=0.2, qpm=0,
                 timeout=300, max_retries=6, seed=None, max_tokens=None):
        url = base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        self.url = url
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.seed = seed
        self.max_tokens = max_tokens
        self.min_interval = 60.0 / qpm if qpm and qpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_slot = 0.0
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {api_key}",
                                     "Content-Type": "application/json"})
        self.tokens = 0

    def _wait_turn(self):
        if not self.min_interval:
            return
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.min_interval
        if slot > now:
            time.sleep(slot - now)

    def query(self, user_input, system_message):
        payload = {"model": self.model,
                   "messages": [{"role": "system", "content": system_message},
                                {"role": "user", "content": user_input}],
                   "temperature": self.temperature}
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens
        last = None
        for attempt in range(self.max_retries + 1):
            self._wait_turn()
            try:
                r = self.session.post(self.url, json=payload, timeout=self.timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"{r.status_code}: {r.text[:200]}", response=r)
                r.raise_for_status()
                js = r.json()
                self.tokens += (js.get("usage") or {}).get("total_tokens", 0) or 0
                choices = js.get("choices") or []
                content = choices[0].get("message", {}).get("content", "") if choices else ""
                return strip_reasoning(content or "")
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
                last = e
                resp = getattr(e, "response", None)
                if resp is not None and resp.status_code not in (429, 500, 502, 503, 504):
                    raise  # 4xx other than 429: a configuration error, do not retry
                wait = min(120, 2 ** attempt)
                if resp is not None and resp.headers.get("retry-after"):
                    try:
                        wait = max(wait, float(resp.headers["retry-after"]))
                    except ValueError:
                        pass
                time.sleep(wait)
        raise RuntimeError(f"LLM request failed after {self.max_retries} retries: {last}")


def strip_reasoning(text):
    """Remove <think>...</think> blocks emitted by reasoning models (e.g. DeepSeek-R1)."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


# =========================================================== text helpers (as notebook)
PAT = re.compile(r"\(.*?\)")


def clean_text(txt):
    return PAT.sub("", txt or "").replace("_", " ").lower().strip()


def clean_note(text):
    text = text.encode("latin1", errors="ignore").decode("utf-8", errors="ignore")
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_and_parse(s):
    try:
        m = re.search(r"\{.*\}", s, flags=re.S)
        return json.loads(m.group(0) if m else s.strip())
    except Exception:
        return None


def extract_findings(raw):
    """Same three-stage parsing as process_row() in the notebook."""
    findings = []
    parsed = clean_and_parse(raw) if raw else None
    if isinstance(parsed, dict):
        findings = parsed.get("phenotypes", []) or []
    if not findings:
        try:
            p = json.loads(raw)
            if isinstance(p, list):
                findings = p
        except Exception:
            pass
    if not findings:
        for m in re.findall(r"\{[^\}]*\}", raw or ""):
            try:
                d = json.loads(m)
                if "phrase" in d and "category" in d:
                    findings.append(d)
            except Exception:
                continue
    return [f for f in findings if isinstance(f, dict)]


# =========================================================== vector DB
def load_vector_db(db_dir):
    meta_path, vec_path = Path(db_dir) / "hpo_meta.json", Path(db_dir) / "hpo_embedded.npz"
    if not meta_path.exists() or not vec_path.exists():
        sys.exit(f"[FATAL] vector DB not found in {db_dir} (run build_vector_db.py first)")
    combined = json.loads(meta_path.read_text(encoding="utf-8"))
    constants, entries = combined.get("constants", {}), combined.get("entries", [])
    emb = np.load(vec_path)["emb"].astype(np.float32)
    if len(entries) != emb.shape[0]:
        print(f"[WARN] metadata/embedding row mismatch ({len(entries)} vs {emb.shape[0]})")
    docs = []
    for e in entries:
        c = constants.get(e.get("hp_id"), {})
        docs.append({"hp_id": e.get("hp_id"), "info": e.get("info"),
                     "definition": c.get("definition"), "organ_system": c.get("organ_system"),
                     "lineage": c.get("lineage"), "direction": e.get("direction")})
    labels = {hp: c.get("label") for hp, c in constants.items() if c.get("label")}
    for d in docs:  # fall back to the first phrase if the DB has no labels (notebook-built DB)
        labels.setdefault(d["hp_id"], d["info"])
    faiss.normalize_L2(emb)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return docs, index, labels


def load_embedder(name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


def embed_query(text, model):
    if hasattr(model, "encode"):
        vec = model.encode(text, convert_to_numpy=True)
    else:
        vec = np.array(list(model.embed([text]))[0], dtype=np.float32)
    vec = np.asarray(vec, dtype=np.float32).reshape(1, -1)
    faiss.normalize_L2(vec)
    return vec


def collect_metadata_best(phrase, query_vec, index, docs, top_k=TOP_K,
                          similarity_threshold=SIM_THRESHOLD, min_unique=KEEP_TOP, max_unique=KEEP_TOP):
    clean_tokens = set(re.findall(r"\w+", phrase.lower()))
    dists, idxs = index.search(query_vec, top_k)
    seen, results = set(), []
    for sim, idx in sorted(zip(dists[0], idxs[0]), key=lambda x: x[0], reverse=True):
        if len(results) >= max_unique:
            break
        if idx < 0:
            continue
        doc = docs[idx]
        hp = doc.get("hp_id")
        if not hp or hp in seen:
            continue
        info = doc.get("info", "") or ""
        overlap = bool(clean_tokens & set(re.findall(r"\w+", info.lower())))
        if overlap or sim >= similarity_threshold or len(results) < min_unique:
            seen.add(hp)
            results.append({"hp_id": hp, "phrase": info, "definition": doc.get("definition"),
                            "organ_system": doc.get("organ_system"), "similarity": float(sim)})
    return results


# =========================================================== local matcher (as notebook)
def _iter_term_hp(item):
    if isinstance(item, str):
        try:
            item = json.loads(item)
        except Exception:
            return
    if not isinstance(item, dict):
        return
    if "hp_id" in item:
        term_text = item.get("info") or item.get("label") or item.get("phrase")
        if item["hp_id"] and term_text:
            yield term_text, item["hp_id"]
        return
    for k, v in item.items():
        if isinstance(v, str) and v.startswith("HP:"):
            yield k, v


def build_cluster_index(metadata_list):
    idx = defaultdict(lambda: defaultdict(list))
    for entry in metadata_list:
        for term, hp in _iter_term_hp(entry):
            ct = clean_text(term)
            if ct:
                toks = ct.split()
                idx[" ".join(sorted(toks))][len(toks)].append(hp)
    return idx


def extract_hpo_term(phrase, metadata_list, cluster_index):
    if not metadata_list:
        return None
    cp = clean_text(phrase)
    if not cp:
        return None
    toks = cp.split()
    sig = " ".join(sorted(toks))
    if sig in cluster_index and len(toks) in cluster_index[sig]:
        return cluster_index[sig][len(toks)][0]
    pairs = [(clean_text(t), hp) for e in metadata_list for t, hp in _iter_term_hp(e)]
    pairs = [(ct, hp) for ct, hp in pairs if ct]
    pset = set(toks)
    for ct, hp in pairs:
        if set(ct.split()) == pset:
            return hp
    for ct, hp in pairs:
        if ct == cp:
            return hp
    if len(pset) > 1:
        for ct, hp in pairs:
            if re.search(rf"\b{re.escape(ct)}\b", cp):
                return hp
    best_hp, best = None, 0
    for ct, hp in pairs:
        s = rfuzz.token_sort_ratio(cp, ct)
        if s > best:
            best_hp, best = hp, s
    return best_hp if best >= FUZZY_MIN else None


def parse_llm_mapping(resp_text, candidate_ids):
    try:
        js = json.loads(resp_text)
    except (json.JSONDecodeError, TypeError):
        js = None
    if isinstance(js, dict):
        cand = next((js[k].strip().strip('"') for k in ("hpo_id", "HPO_ID", "hp_id", "id")
                     if isinstance(js.get(k), str)), None)
        if cand:
            if cand.lower() in ("null", "no candidate fit"):
                return None, "null_label"
            return cand, ("ok" if cand in candidate_ids else "hp_not_in_candidates")
    for m in re.findall(r"(HP:\d{6,7})", resp_text or ""):
        if m in candidate_ids:
            return m, "regex_fallback"
    return None, "no_hpo_found"


# =========================================================== per-document pipeline
class Pipeline:
    def __init__(self, llm, prompts, embedder, index, docs, labels):
        self.llm, self.embedder, self.index, self.docs, self.labels = llm, embedder, index, docs, labels
        self.sys_I = prompts["system_message_I"]
        self.sys_II = prompts["system_message_II"]
        self.global_cluster = build_cluster_index(docs)
        self._embed_lock = threading.Lock()

    def retrieve(self, phrase):
        with self._embed_lock:  # encoder is not guaranteed thread-safe; it is cheap anyway
            qv = embed_query(phrase, self.embedder)
            return collect_metadata_best(phrase, qv, self.index, self.docs)

    def map_with_llm(self, phrase, category, sentence, metadata):
        normalized = phrase.lower().replace("-", " ").strip()
        candidates, seen = [], set()
        for m in metadata:
            term, hp = m.get("phrase") or m.get("info"), m.get("hp_id")
            if term and hp and hp not in seen:
                candidates.append({"term": term, "id": hp})
                seen.add(hp)
        payload = json.dumps({"phrase": normalized, "category": category,
                              "original_sentence": sentence, "candidates": candidates})
        resp = self.llm.query(payload, self.sys_II)
        hp, reason = parse_llm_mapping(resp, seen)
        method = "llm"
        if not hp:
            local = extract_hpo_term(normalized, metadata, build_cluster_index(metadata))
            if local:
                hp, reason, method = local, "fallback_local", "fallback_local"
        return hp, method, reason, resp

    def process(self, doc_id, note):
        note = clean_note(str(note))
        raw1 = self.llm.query(note, self.sys_I)
        findings = extract_findings(raw1)
        sentences = [s.strip() for s in note.split(".") if s.strip()]
        terms = []
        for f in findings:
            phrase = str(f.get("phrase", "")).strip()
            if f.get("category") != "Abnormal" or not phrase:
                continue
            metadata = self.retrieve(phrase)
            fw = set(re.findall(r"\b\w+\b", phrase.lower()))
            best_sent, best_score = None, 0
            for s in sentences:
                score = len(fw & set(re.findall(r"\b\w+\b", s.lower())))
                if score > best_score:
                    best_score, best_sent = score, s
            rec = {"phrase": phrase, "category": "Abnormal", "original_sentence": best_sent,
                   "candidates": [[m["hp_id"], round(m["similarity"], 4)] for m in metadata]}
            hp = extract_hpo_term(phrase, metadata, self.global_cluster)
            if hp:
                rec.update(hpo_id=hp, method="exact_local", llm_parse_reason="", raw_llm_resp="")
            else:
                hp, method, reason, resp = self.map_with_llm(phrase, "Abnormal", best_sent, metadata)
                rec.update(hpo_id=hp or None, method=method if hp else "no_candidate_fit",
                           llm_parse_reason=reason, raw_llm_resp=resp)
            if rec["hpo_id"]:
                rec["hpo_id"] = rec["hpo_id"].replace("HP:HP:", "HP:")
            rec["hpo_label"] = self.labels.get(rec["hpo_id"], "") if rec["hpo_id"] else ""
            terms.append(rec)
        return {"doc_id": doc_id, "status": "ok", "n_findings": len(findings),
                "findings": findings, "terms": terms, "raw_extraction": raw1}


# =========================================================== I/O
def read_table(path, sheet=None):
    p = str(path).lower()
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path, sheet_name=sheet or 0, dtype=str)
    if p.endswith((".jsonl", ".ndjson")):
        return pd.read_json(path, lines=True, dtype=str)
    if p.endswith((".tsv", ".txt")):
        return pd.read_csv(path, sep="\t", dtype=str)
    return pd.read_csv(path, dtype=str, encoding_errors="replace")


def safe_name(doc_id):
    base = re.sub(r"[^A-Za-z0-9._-]", "_", str(doc_id))[:80]
    return f"{base}__{hashlib.md5(str(doc_id).encode()).hexdigest()[:8]}.json"


def atomic_write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    os.replace(tmp, path)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_outputs(out_dir, doc_ids):
    long_rows, per_doc, errors, jl = [], [], [], []
    for did in doc_ids:
        p = out_dir / "docs" / safe_name(did)
        if not p.exists():
            per_doc.append({"doc_id": did, "status": "missing", "n_hpo": "", "hpo_ids": "", "hpo_labels": ""})
            continue
        rec = json.loads(p.read_text())
        jl.append(rec)
        uniq = {}
        for t in rec["terms"]:
            long_rows.append({"doc_id": did, "phrase": t["phrase"], "category": t["category"],
                              "hpo_id": t["hpo_id"] or "", "hpo_label": t["hpo_label"],
                              "method": t["method"], "llm_parse_reason": t["llm_parse_reason"],
                              "original_sentence": t["original_sentence"] or ""})
            if t["hpo_id"]:
                uniq.setdefault(t["hpo_id"], t["hpo_label"])
        per_doc.append({"doc_id": did, "status": "ok", "n_hpo": len(uniq),
                        "hpo_ids": ";".join(uniq), "hpo_labels": ";".join(uniq.values())})
    for p in (out_dir / "docs").glob("*.error.json"):
        e = json.loads(p.read_text())
        if not (out_dir / "docs" / safe_name(e["doc_id"])).exists():
            errors.append(e)
    cols = ["doc_id", "phrase", "category", "hpo_id", "hpo_label", "method", "llm_parse_reason", "original_sentence"]
    pd.DataFrame(long_rows, columns=cols).to_csv(out_dir / "predictions_long.tsv", sep="\t", index=False)
    pd.DataFrame(per_doc).to_csv(out_dir / "predictions_per_doc.tsv", sep="\t", index=False)
    pd.DataFrame(errors, columns=["doc_id", "error"]).to_csv(out_dir / "errors.tsv", sep="\t", index=False)
    with open(out_dir / "predictions.jsonl", "w") as f:
        for r in jl:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_missing = sum(r["status"] == "missing" for r in per_doc)
    return len(jl), n_missing, len(errors)


# =========================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("input / output")
    g.add_argument("--input", required=True, help="csv / tsv / jsonl / xlsx")
    g.add_argument("--sheet", default=None, help="sheet name for xlsx input")
    g.add_argument("--id-col", default=None, help="document ID column (default: row number from 1)")
    g.add_argument("--text-col", default="clinical_note")
    g.add_argument("--out-dir", required=True)
    g.add_argument("--db-dir", default=".", help="folder with hpo_meta.json + hpo_embedded.npz")
    g.add_argument("--mode", choices=["current", "paper"], default="current",
                   help="current = repo pipeline since July 2025; paper = Dec 2024/Jan 2025 pipeline (paper_mode.py)")
    g.add_argument("--paper-format", choices=["phrase_key", "info_hpid"], default="phrase_key",
                   help="paper mode: metadata layout, see paper_mode.py")
    g.add_argument("--prompts", default=None, help="default: system_prompts.json, or paper_prompts.json in paper mode")
    g.add_argument("--embed-model", default=None,
                   help="default: SapBERT (current) or BAAI/bge-small-en-v1.5 via fastembed (paper)")
    g.add_argument("--shard-index", type=int, default=0)
    g.add_argument("--num-shards", type=int, default=1)
    g.add_argument("--merge-only", action="store_true", help="only rebuild output tables from docs/")
    g.add_argument("--limit", type=int, default=None, help="first N documents only (smoke test)")
    g.add_argument("--force-resume", action="store_true",
                   help="reuse finished documents even if model, DB, prompts or temperature changed")
    l = ap.add_argument_group("LLM (any OpenAI-compatible server)")
    l.add_argument("--base-url", default=os.environ.get("RAGHPO_BASE_URL", "http://localhost:8000/v1"))
    l.add_argument("--model", default=os.environ.get("RAGHPO_MODEL"))
    l.add_argument("--api-key-env", default="RAGHPO_API_KEY", help="name of the env var holding the key")
    l.add_argument("--temperature", type=float, default=0.2, help="notebook default 0.2")
    l.add_argument("--seed", type=int, default=None, help="sent to the server if set (vLLM honours it)")
    l.add_argument("--max-tokens", type=int, default=None)
    l.add_argument("--qpm", type=float, default=0, help="max requests/minute (0 = unlimited; Groq free tier ~30)")
    l.add_argument("--workers", type=int, default=8, help="documents processed concurrently")
    l.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()
    if args.prompts is None:
        args.prompts = str(HERE / ("paper_prompts.json" if args.mode == "paper" else "system_prompts.json"))
    if args.embed_model is None:
        args.embed_model = "BAAI/bge-small-en-v1.5" if args.mode == "paper" else DEFAULT_SBERT

    out_dir = Path(args.out_dir)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    df = read_table(args.input, args.sheet)
    if args.text_col not in df.columns:
        sys.exit(f"[FATAL] text column '{args.text_col}' not in {list(df.columns)}")
    df = df.dropna(subset=[args.text_col])
    if args.id_col:
        if args.id_col not in df.columns:
            sys.exit(f"[FATAL] id column '{args.id_col}' not in {list(df.columns)}")
        df["_doc_id"] = df[args.id_col].astype(str).str.strip()
    else:
        df["_doc_id"] = [str(i + 1) for i in range(len(df))]
    dups = df["_doc_id"][df["_doc_id"].duplicated()].unique()
    if len(dups):
        sys.exit(f"[FATAL] duplicate document IDs, e.g. {list(dups[:5])}")
    if args.limit:
        df = df.head(args.limit)
    all_ids = df["_doc_id"].tolist()

    if args.merge_only:
        n_ok, n_missing, n_err = write_outputs(out_dir, all_ids)
        print(f"Merged: {n_ok} done, {n_missing} missing, {n_err} errors -> {out_dir}")
        return 0 if n_missing == 0 else 2

    if not args.model:
        sys.exit("[FATAL] --model (or RAGHPO_MODEL) is required")
    prompts = json.loads(Path(args.prompts).read_text())

    shard = df.iloc[args.shard_index::args.num_shards]
    todo = [(d, t) for d, t in zip(shard["_doc_id"], shard[args.text_col])
            if not (out_dir / "docs" / safe_name(d)).exists()]
    print(f"{len(df)} documents, shard {args.shard_index}/{args.num_shards}: "
          f"{len(shard)} in shard, {len(shard) - len(todo)} already done, {len(todo)} to do")

    manifest = {"input": str(Path(args.input).resolve()), "input_sha256": sha256_file(args.input),
                "n_documents": len(df), "model": args.model, "base_url": args.base_url,
                "temperature": args.temperature, "seed": args.seed, "embed_model": args.embed_model,
                "db_dir": str(Path(args.db_dir).resolve()),
                "db_meta_sha256": sha256_file(Path(args.db_dir) / "hpo_meta.json"),
                "prompts_sha256": sha256_file(args.prompts),
                "retrieval": {"top_k": TOP_K, "similarity_threshold": SIM_THRESHOLD,
                              "keep_top": KEEP_TOP, "fuzzy_min": FUZZY_MIN},
                "mode": args.mode, "paper_format": args.paper_format if args.mode == "paper" else None,
                "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if args.mode == "paper":
        manifest["retrieval"] = {"search_k": 800, "keep_unique": 20, "index": "IndexFlatL2", "fuzzy_min": 80}
    db_info = Path(args.db_dir) / "db_info.json"
    if db_info.exists():
        manifest["db_info"] = json.loads(db_info.read_text())
    # Resuming is only safe if the finished documents came from the same set-up.
    same_keys = ("model", "temperature", "seed", "embed_model", "db_meta_sha256", "prompts_sha256",
                 "mode", "paper_format")
    n_done = len(shard) - len(todo)
    for old_path in sorted(out_dir.glob("run_manifest.shard*.json")):
        old = json.loads(old_path.read_text())
        diff = [k for k in same_keys if old.get(k) != manifest.get(k)]
        if diff and n_done and not args.force_resume:
            sys.exit(f"[FATAL] {out_dir} holds {n_done} documents from a run with a different "
                     f"{', '.join(diff)} ({old_path.name}). Use a new --out-dir, delete that folder, "
                     f"or pass --force-resume to keep them anyway.")
    (out_dir / f"run_manifest.shard{args.shard_index}.json").write_text(json.dumps(manifest, indent=2))

    if todo:
        llm = LLMClient(args.base_url, args.model, os.environ.get(args.api_key_env, "EMPTY"),
                        temperature=args.temperature, qpm=args.qpm, timeout=args.timeout,
                        seed=args.seed, max_tokens=args.max_tokens)
        if args.mode == "paper":
            from paper_mode import PaperPipeline
            pipe = PaperPipeline(llm, prompts, args.db_dir, fmt=args.paper_format, embed_model=args.embed_model)
        else:
            docs, index, labels = load_vector_db(args.db_dir)
            embedder = load_embedder(args.embed_model)
            pipe = Pipeline(llm, prompts, embedder, index, docs, labels)

        def work(item):
            did, text = item
            err_path = out_dir / "docs" / safe_name(did).replace(".json", ".error.json")
            try:
                rec = pipe.process(did, text)
                atomic_write_json(out_dir / "docs" / safe_name(did), rec)
                if err_path.exists():
                    err_path.unlink()
                return True
            except Exception as e:
                atomic_write_json(err_path, {"doc_id": did, "error": f"{type(e).__name__}: {e}",
                                             "traceback": traceback.format_exc()})
                return False

        t0 = time.time()
        n_fail = 0
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(work, it) for it in todo]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Documents", unit="doc"):
                n_fail += not fut.result()
        print(f"Processed {len(todo)} documents in {time.time() - t0:.0f}s "
              f"({n_fail} failed, ~{llm.tokens} tokens)")

    if args.num_shards > 1:
        # several shards write into the same folder; build the tables once, afterwards
        print("Sharded run: build the output tables with the same command plus --merge-only")
        return 0 if not todo or n_fail == 0 else 1
    n_ok, n_missing, n_err = write_outputs(out_dir, all_ids)
    print(f"Outputs written to {out_dir}: {n_ok} documents done, {n_missing} not yet done, {n_err} errors")
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
