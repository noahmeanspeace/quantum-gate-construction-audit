"""Check physical pages, enumerate withdrawal mentions and cross-check local mirrors."""
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from collision_scan import CAT, RESULTS, git_read, json_write


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    inventory = json.loads((output / "collision_inventory.json").read_bytes())
    sources = inventory["sources"]
    pattern = r"\bwithdraw(al|n)|\bretract(ed|ion)"
    physical, pdf_mentions = {}, {}
    for p in (CAT / "pdftext-v2").glob("*.json.gz"):
        r = json.loads(gzip.decompress(p.read_bytes()))
        pg = r["pages"]
        assert len(pg) == r["page_count"] and r["blob"] == p.name.split(".")[0]
        physical[r["blob"]] = [len(s.strip()) for s in pg]
        mentions = [i for i, s in enumerate(pg, 1) if re.search(pattern, s, re.I)]
        if mentions:
            pdf_mentions[r["blob"]] = mentions
    primary = {p["blob"]: p for row in inventory["manuscripts"] for p in row["primary_pdfs"]}
    pages = [n for oid in primary for n in physical[oid]]
    page_check = {"unique_primary_pdfs": len(primary), "primary_pages": len(pages),
                  "pages_without_text": pages.count(0), "pages_under_40_chars": sum(n < 40 for n in pages)}
    independent = RESULTS / "catalog_page_coverage.json"
    if independent.exists():
        ref = json.loads(independent.read_bytes())
        if any(v != ref[k] for k, v in page_check.items()):
            raise ValueError("Independent physical-page counts disagree")
    notices, text_mentions, research_sources = {}, {}, {}
    for name, src in sources.items():
        pin = src["commit"]
        tree = json.loads((CAT / f"{name}-preprints.json").read_bytes())["tree"]
        args = ["git", "--git-dir", src["mirror"], "grep", "-iIlE", "withdraw(al|n)|retract(ed|ion)",
                pin, "--", *["preprints/**/*." + ext for ext in ("tex", "bib", "bbl", "md", "txt")]]
        proc = subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE)
        if proc.returncode not in (0, 1):
            raise RuntimeError("Withdrawal-language scan failed")
        text_mentions[name] = [s.split(":", 1)[1] for s in proc.stdout.decode().splitlines()]
        def tex_paths(expr, flag):
            found = git_read(src["mirror"], "grep", "-Il" + flag, expr, pin, "--", "preprints/**/*.tex")
            grouped = {}
            for line in found.decode().splitlines():
                path = line.split(":", 1)[1]
                grouped.setdefault(path.split("/")[1], []).append(path)
            return grouped
        roots = tex_paths(r"\begin{document}", "F")
        bodies = tex_paths(r"\\begin\{(theorem|thm|lemma|lem|proposition|prop|corollary|claim)", "E")
        actual = {r["directory"] for r in inventory["manuscripts"] if r["source"] == name and r["fulltext"]}
        if roots.keys() & bodies.keys() != actual:
            raise ValueError(f"TeX and PDF research-text inventories disagree for {name}")
        research_sources[name] = {slug: {"tex_root": roots[slug][0], "statement_file": bodies[slug][0]}
                                  for slug in sorted(actual)}
        notices[name] = []
        for row in inventory["manuscripts"]:
            if row["source"] != name or not row["withdrawal_only"]:
                continue
            prefix = row["directory"] + "/"
            files = {e["path"]: e["sha"] for e in tree if e["type"] == "blob" and e["path"].startswith(prefix)}
            notices[name].append({"directory": row["directory"], "files_in_pin": files,
                                 "main_pdf": row["primary_pdfs"], "tex_files": [p for p in files if p.endswith(".tex")]})
    local = []
    manifest = ROOT / "inputs/family272/manifest.json"
    if manifest.exists():
        lookup = {urlsplit(src["url"]).path.strip("/"): src for src in sources.values()}
        for name, meta in json.loads(manifest.read_bytes())["files"].items():
            path = manifest.parent / name
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != meta["sha256"]:
                raise ValueError(f"Local family source changed: {name}")
            if meta.get("git_blob"):
                owner, repo, commit, tracked = urlsplit(meta["url"]).path.strip("/").split("/", 3)
                src = lookup[owner + "/" + repo]
                actual = git_read(src["mirror"], "rev-parse", f"{commit}:{unquote(tracked)}").decode().strip()
                if actual != meta["git_blob"] or commit != src["commit"]:
                    raise ValueError(name)
                oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                if oid != actual:
                    raise ValueError("Family mirror content mismatch")
            local.append({"path": path.relative_to(ROOT).as_posix(), **meta})
    npt = ROOT / "inputs/npt_v1_manifest.json"
    if npt.exists():
        for name, meta in json.loads(npt.read_bytes())["files"].items():
            f = npt.parent / name
            if hashlib.sha256(f.read_bytes()).hexdigest() != meta["sha256"]:
                raise ValueError(name)
            local.append({"path": f.relative_to(ROOT).as_posix(), **meta})
        data = json.loads((CAT / "freeze.json").read_bytes())["related"]
        source = next(s for s in data if s["version"] == "2611.34921v1")
        assert hashlib.sha256((npt.parent / "npt_v1_paper.tex").read_bytes()).hexdigest() == source["tex_sha256"]
    json_write(output / "collision_coverage.json", {
        "physical_pages": page_check, "pdf_cache": "inputs/catalog/pdftext-v2",
        "independent_page_check": independent.relative_to(ROOT).as_posix() if independent.exists() else None,
        "notice_only": notices, "withdrawal_or_retraction_mentions_in_pdf_by_blob_and_page": pdf_mentions,
        "research_tex_root_and_statement_file_by_directory": research_sources,
        "withdrawal_or_retraction_mentions_in_source_by_path": text_mentions,
        "local_mirror_crosschecks": local})


if __name__ == "__main__":
    main()
