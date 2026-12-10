"""Check per-page text coverage for each unique primary PDF in the frozen inventory."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess

import pymupdf


def examine(job):
    oid, mirror = job
    raw = subprocess.check_output(["git", "--git-dir", str(mirror), "cat-file", "blob", oid])
    with pymupdf.open(stream=raw, filetype="pdf") as pdf:
        counts = [len(page.get_text().strip()) for page in pdf]
    return oid, counts


def summarize(root):
    inventory = json.loads((root / "results/collision_inventory.json").read_bytes())
    docs = {}
    for row in inventory["manuscripts"]:
        for pdf in row["primary_pdfs"]:
            doc = docs.setdefault(pdf["blob"], {"locations": []})
            doc["locations"].append([row["source"], row["directory"], pdf["file"]])
    rows = []
    total = 0
    jobs = [(oid, root / inventory["sources"][doc["locations"][0][0]]["mirror"])
            for oid, doc in docs.items()]
    with ProcessPoolExecutor(max_workers=4) as workers:
        for oid, counts in workers.map(examine, jobs, chunksize=4):
            total += len(counts)
            short = [i+1 for i,k in enumerate(counts) if k < 40]
            empty = [i+1 for i,k in enumerate(counts) if k == 0]
            if short:
                rows.append({"git_blob":oid, **docs[oid], "pages":len(counts),
                             "under_40_chars":short, "without_text":empty})
    return {"unique_primary_pdfs": len(docs), "primary_pages": total,
            "pages_under_40_chars": sum(len(r["under_40_chars"]) for r in rows),
            "pages_without_text": sum(len(r["without_text"]) for r in rows),
            "short_page_locations": rows}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    summary = summarize(root)
    (root / "results/catalog_page_coverage.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print({k:v for k,v in summary.items() if k != "short_page_locations"})
