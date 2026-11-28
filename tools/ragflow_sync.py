# /// script
# requires-python = ">=3.10"
# dependencies = ["requests>=2.31"]
# ///
"""Sync Papers/*.pdf into the RAGFlow dataset `Research-Papers`.

Identity of a paper = SHA-256 of the PDF bytes, stored in the RAGFlow document's
meta_fields. Originals are only opened read-only; RAGFlow keeps its own copy.

  new file              -> upload, tag metadata, parse
  same path, new sha256 -> upload new version, parse, delete the old RAGFlow copy
  same sha256 elsewhere -> skipped as duplicate (logged)
  removed locally       -> logged only; pass --prune to delete the RAGFlow copy

Every action is appended to research/sync_log.jsonl; research/papers_registry.csv
is rewritten from RAGFlow's state, keeping the hand-curated bibliographic columns.

Usage:  set -a; . ~/.config/ragflow-research/secrets.env; set +a
        uv run tools/ragflow_sync.py [--dry-run] [--wait] [--prune]
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
PAPERS = ROOT / "Papers"
REGISTRY = ROOT / "research" / "papers_registry.csv"
LOG = ROOT / "research" / "sync_log.jsonl"
DATASET_NAME = "Research-Papers"
CURATED = ["title", "authors", "year", "doi", "topics"]
FIELDS = ["file", "sha256", "bytes", *CURATED, "doc_id", "status", "chunks", "last_sync"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class RAGFlow:
    def __init__(self, base: str, key: str):
        self.base = base.rstrip("/") + "/api/v1"
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Bearer {key}"

    def call(self, method, path, **kw):
        r = self.s.request(method, self.base + path, timeout=300, **kw)
        r.raise_for_status()
        body = r.json()
        if body.get("code") != 0:
            raise RuntimeError(f"{method} {path}: {body.get('code')} {body.get('message')}")
        return body.get("data")

    def dataset_id(self, name):
        data = self.call("GET", "/datasets", params={"name": name, "page_size": 100})
        items = data if isinstance(data, list) else (data or {}).get("datasets", data)
        ids = [d["id"] for d in items if d.get("name") == name]
        if len(ids) != 1:
            raise RuntimeError(f"expected exactly one dataset named {name!r}, found {len(ids)}")
        return ids[0]

    def documents(self, ds):
        docs, page = [], 1
        while True:
            data = self.call("GET", f"/datasets/{ds}/documents", params={"page": page, "page_size": 100})
            batch = data.get("docs", []) if isinstance(data, dict) else data
            docs += batch
            if len(batch) < 100:
                return docs
            page += 1

    def upload(self, ds, path: Path):
        with path.open("rb") as f:  # read-only: the original is never modified
            data = self.call("POST", f"/datasets/{ds}/documents",
                             files=[("file", (path.name, f, "application/pdf"))])
        return data[0]["id"]

    def set_meta(self, ds, doc_id, meta):
        self.call("PATCH", f"/datasets/{ds}/documents/{doc_id}", json={"meta_fields": meta})

    def parse(self, ds, ids):
        self.call("POST", f"/datasets/{ds}/chunks", json={"document_ids": ids})

    def delete(self, ds, ids):
        self.call("DELETE", f"/datasets/{ds}/documents", json={"ids": ids})


def log(entry, dry):
    entry = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "dry_run": dry, **entry}
    print(json.dumps(entry, ensure_ascii=False))
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_registry():
    if not REGISTRY.exists():
        return {}
    with REGISTRY.open(encoding="utf-8", newline="") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def meta_for(rel, digest, size, curated):
    meta = {"sha256": digest, "source_path": rel, "bytes": size}
    meta.update({k: curated[k] for k in CURATED if curated.get(k)})
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="report actions without changing RAGFlow")
    ap.add_argument("--wait", action="store_true", help="poll until parsing finishes")
    ap.add_argument("--prune", action="store_true", help="delete RAGFlow copies of PDFs removed locally")
    ap.add_argument("--refresh-meta", action="store_true", help="re-push curated registry fields to RAGFlow")
    args = ap.parse_args()

    key = os.environ.get("RAGFLOW_API_KEY")
    if not key:
        sys.exit("RAGFLOW_API_KEY is not set (source ~/.config/ragflow-research/secrets.env)")
    rf = RAGFlow(os.environ.get("RAGFLOW_BASE_URL", "http://127.0.0.1:9380"), key)
    ds = os.environ.get("RAGFLOW_DATASET_ID") or rf.dataset_id(DATASET_NAME)

    registry = load_registry()
    local = {}
    for p in sorted(PAPERS.rglob("*.pdf")):
        rel = p.relative_to(ROOT).as_posix()
        local[rel] = (p, sha256(p), p.stat().st_size)

    remote = rf.documents(ds)
    by_sha = {(d.get("meta_fields") or {}).get("sha256"): d for d in remote}
    by_path = {(d.get("meta_fields") or {}).get("source_path"): d for d in remote}
    run_id = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    log({"run": run_id, "action": "start", "dataset_id": ds, "local_pdfs": len(local), "remote_docs": len(remote)}, args.dry_run)

    to_parse, seen_sha = [], set()
    for rel, (path, digest, size) in local.items():
        curated = registry.get(rel, {})
        base = {"run": run_id, "file": rel, "sha256": digest}
        if digest in seen_sha:
            log({**base, "action": "skip_duplicate_local"}, args.dry_run)
            continue
        seen_sha.add(digest)
        if digest in by_sha:
            doc = by_sha[digest]
            same_path = (doc.get("meta_fields") or {}).get("source_path") == rel
            log({**base, "action": "unchanged" if same_path else "skip_duplicate_content",
                 "doc_id": doc["id"]}, args.dry_run)
            if args.refresh_meta and same_path and not args.dry_run:
                rf.set_meta(ds, doc["id"], meta_for(rel, digest, size, curated))
            continue
        old = by_path.get(rel)
        action = "update" if old else "new"
        if args.dry_run:
            log({**base, "action": action, "replaces": old and old["id"]}, True)
            continue
        doc_id = rf.upload(ds, path)
        rf.set_meta(ds, doc_id, meta_for(rel, digest, size, curated))
        to_parse.append(doc_id)
        if old:
            rf.delete(ds, [old["id"]])  # removes RAGFlow's stored copy only
        log({**base, "action": action, "doc_id": doc_id, "replaces": old and old["id"]}, False)

    for rel, doc in by_path.items():
        if rel and rel not in local:
            act = "pruned" if args.prune and not args.dry_run else "missing_locally"
            if act == "pruned":
                rf.delete(ds, [doc["id"]])
            log({"run": run_id, "file": rel, "action": act, "doc_id": doc["id"]}, args.dry_run)

    if to_parse:
        rf.parse(ds, to_parse)
        log({"run": run_id, "action": "parse_started", "doc_ids": to_parse}, False)
    if args.wait and not args.dry_run:
        while True:
            pending = [d for d in rf.documents(ds) if d["id"] in to_parse
                       and d.get("ingestion_status") in ("SCHEDULED", "RUNNING")]
            if not pending:
                break
            time.sleep(15)

    # Registry reflects RAGFlow's current state plus curated columns.
    rows = []
    for d in rf.documents(ds):
        m = d.get("meta_fields") or {}
        rel = m.get("source_path", d.get("name"))
        cur = registry.get(rel, {})
        rows.append({"file": rel, "sha256": m.get("sha256", ""), "bytes": m.get("bytes", d.get("size", "")),
                     **{k: cur.get(k, m.get(k, "")) for k in CURATED},
                     "doc_id": d["id"], "status": d.get("ingestion_status", ""), "chunks": d.get("chunk_count", ""),
                     "last_sync": run_id})
    if not args.dry_run:
        REGISTRY.parent.mkdir(exist_ok=True)
        with REGISTRY.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["file"]))
    log({"run": run_id, "action": "end", "parsed": len(to_parse)}, args.dry_run)


if __name__ == "__main__":
    main()
