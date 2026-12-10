"""Offline screen of two pinned preprint trees and versioned related sources."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "inputs/catalog"
RESULTS = ROOT / "results"
TEXT_FORMATS = frozenset({".pdf", ".tex", ".md", ".bib", ".bbl", ".txt"})

# Each rule is an OR of conjunctions. Terms can span sections in one paper.
TERMS = {
    "qutrit": r"qutrits?|three level systems?",
    "steer": r"(?:un)?steer(?:ing|ability|able)|assemblages?|local hidden states?|lhs (?:models?|ensembles?)",
    "povm": r"povms?|positive operator valued measur\w*",
    "isotropic": r"isotropic states?|isotropic noise",
    "werner": r"werner states?|werner famil\w*",
    "visibility": r"5\s*(?:/|over| )\s*12|8\s*(?:/|over| )\s*27",
    "poiseuille": r"poiseuille|orr ?sommerfeld|tollmien ?schlichting|5772(?:\.\d+)?",
    "parabola": r"1\s*[-−]\s*y\s*\^?\s*2",
    "reynolds": r"reynolds numbers?|neutral curve",
    "gagatsos": r"gagatsos|husimi|wehrl",
    "wigner": r"wigner (?:logarithmic |function |quasiprobability )?(?:negativ\w*|functions?)|wigner (?:l1 |l 1 )?norm",
    "renyi": r"renyi|heterodyne|8\s*(?:pi|π)",
    "wielandt": r"wielandt",
    "kraus": r"kraus|primitive (?:quantum |completely positive |cp )?(?:channel|map)s?",
    "words": r"fixed length|exact length|products? of length|words? of length|injectivity length|primitivity index",
    "gks": r"gks (?:ii|2|inequalit\w*)|griffiths (?:kelly sherman|second|inequalit\w*)|second griffiths|ginibre inequalit\w*",
    "heisenberg": r"heisenberg ferromagnet\w*|(?:classical |isotropic )?heisenberg (?:spin )?model",
    "orthogonal": r"o\s*3|o\s*[nm]\s*(?:spin |rotator |sigma )?(?:models?|ferromagnets?)|three component (?:spins?|rotators?)|vector spin model",
    "covariance": r"truncated correlation\w*|correlation inequalit\w*|ferromagnet\w*|spin covariance",
    "marcus": r"marcus (?:and |de )?oliveira|marcus de oliveira|determinantal conjecture",
    "normal": r"normal matrices|normal matrix",
    "det": r"det\s*a\s*[+\-−]\s*b|determinant of (?:a |the )?(?:sum|difference)",
    "hull": r"convex hull|conv\s*prod",
    "npt": r"npt|nppt|negative partial transpos\w*|non ?positive partial transpos\w*",
    "bound": r"bound entangl\w*|undistillab\w*|nondistillab\w*|non distillab\w*",
    "distill": r"distillab\w*|distillation",
    "ppt2": r"ppt\s*(?:\^\s*)?(?:2|squared?|composition)|ppt maps? compos\w*|ppt channels? compos\w*|composition of (?:two )?ppt (?:maps?|channels?)",
    "ppt": r"ppt|positive partial transpos\w*|completely copositive",
    "eb": r"entanglement breaking|entanglement annihilat\w*",
    "compose": r"compos(?:e|ite|ition)\w*|channel square|square of",
    "key": r"zero distillable (?:secret )?key|without distillable (?:secret )?key",
    "schmidt": r"schmidt rank (?:two|2)",
    "tensor": r"tensor powers?|tensor stable|arbitrary number of copies|all copies",
    "assemblage_formula": r"(?:sigma|σ)\s*a\s*(?:\||mid|vert|given|\s)\s*x\s*(?:=|propto|∝)",
    "husimi_root": r"sqrt\s*q\b|square root of the husimi",
    "kraus_words": r"a\s*i\s*1\s*(?:cdots|dots|ldots|…|\.\.\.)\s*a\s*i\s*[nk]",
    "spin_dot": r"[sq]\s*[aix]\s*(?:cdot|·)\s*[sq]\s*[bjy]",
    "perm_product": r"(?:prod|∏)\s*i\s*(?:=\s*1\s*)?(?:\^?\s*n\s*)?(?:alpha|α|a)\s*i\s*\+\s*(?:beta|β|b)\s*(?:sigma|pi|σ|π)",
    "transpose_power": r"(?:rho|ρ)\s*\^\s*(?:gamma|γ|t\s*b)\s*\^?\s*(?:otimes|⊗)\s*n",
}
RULES = {
    "N1": [("qutrit", "steer"), ("isotropic", "steer"), ("visibility", "steer"), ("qutrit", "povm"), ("qutrit","assemblage_formula")],
    "N10": [("werner",), ("qutrit", "steer"), ("qutrit", "povm"), ("qutrit","assemblage_formula")],
    "N3": [("poiseuille",), ("parabola", "reynolds")],
    "#2": [("gagatsos",), ("wigner", "renyi"), ("husimi_root","wigner")],
    "N5": [("wielandt",), ("kraus", "words"), ("kraus","kraus_words")],
    "N6": [("gks",), ("heisenberg",), ("orthogonal", "covariance"), ("spin_dot","covariance")],
    "#4": [("marcus",), ("normal", "det", "hull"), ("normal","perm_product")],
    "#1": [("bound",), ("npt", "distill"), ("schmidt", "tensor"), ("transpose_power","schmidt")],
    "#3": [("ppt2",), ("ppt", "eb", "compose"), ("key",)],
}
PATTERN = re.compile(r"(?<![a-z0-9])(?:" + "|".join(
    f"(?P<{k}>{v})" for k, v in TERMS.items()) + r")(?![a-z0-9])")


def normalize(text):
    text = unicodedata.normalize("NFKD", text.casefold()).replace("\u00ad", "")
    text = re.sub(r"[\u0300-\u036f]", "", text)
    text = re.sub(r"\\(?:left|right|bigg?|mathrm|mathbf|mathsf|operatorname|text|dfrac|tfrac|frac)(?![a-z])\s*", " ", text)
    text = re.sub(r"[{}()\\$~_\x60'’]", " ", text)
    text = re.sub(r"(?<=[a-z])[‐‑–—-]+(?=[a-z0-9])", " ", text)
    text = re.sub(r"[-‐‑]\s*\n\s*(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text)


def markers(text):
    return {m.lastgroup for m in PATTERN.finditer(normalize(text))}


def candidates(tokens):
    return {c: [list(rule) for rule in rules if set(rule) <= tokens]
            for c, rules in RULES.items() if any(set(rule) <= tokens for rule in rules)}


def catalog_map(text):
    mapped, family = {}, None
    for line in text.splitlines():
        header = re.match(r"\*\*(\d+)\.", line)
        if header:
            family = header[1]
        if line.startswith("&emsp;") and "](preprints/" in line:
            directory = line.split("](preprints/", 1)[1].split("/", 1)[0]
            mapped[directory] = family
    return mapped


def git_read(mirror, *args):
    return subprocess.check_output(["git", "--git-dir", str(ROOT / mirror), *args],
                                  env={**os.environ, "GIT_NO_LAZY_FETCH": "1"})


def extract_pages(data):
    from pymupdf import open as open_pdf
    with open_pdf(stream=data, filetype="pdf") as doc:
        return {"page_count": len(doc), "pages": [page.get_text() for page in doc]}


def pdf_text(job):
    oid, mirror, refresh = job
    path = CAT / "pdftext-v2" / (oid + ".json.gz")
    if refresh or not path.exists():
        data = git_read(mirror, "cat-file", "blob", oid)
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != oid:
            raise ValueError(f"PDF blob differs from the pin: {oid}")
        record = {"blob": oid, **extract_pages(data)}
        temp = path.with_suffix(f".{os.getpid()}.part")
        temp.write_bytes(gzip.compress(json.dumps(record, ensure_ascii=False).encode(),
                                       compresslevel=2, mtime=0))
        temp.replace(path)
    else:
        record = json.loads(gzip.decompress(path.read_bytes()))
    pages = record["pages"]
    if record["blob"] != oid or not pages or len(pages) != record["page_count"]:
        raise ValueError(f"Corrupt page cache for {oid}")
    body = "\n".join(pages)
    notice = bool(re.search(r"^\s*Withdrawal notice\b", pages[0], re.I))
    return oid, markers(body), {"pages": len(pages), "text_chars": len(body.strip()),
                                "withdrawal_notice": notice}


def json_write(path, obj):
    write_text_atomic(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def write_text_atomic(path, text):
    temp = path.with_suffix(f".{os.getpid()}.part")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def related_screen(sources):
    """Screen every text attachment, retaining file-level triggers and bundle identity."""
    hits, inventory = [], []
    for source in sources:
        path = ROOT / source["file"]
        single = source["member"] is None
        bundle = path.with_suffix(".tex.gz" if single else ".tar.gz")
        if hashlib.sha256(bundle.read_bytes()).hexdigest() != source["archive_sha256"]:
            raise ValueError(f"Archive digest differs: {bundle}")
        main = path.read_bytes()
        if hashlib.sha256(main).hexdigest() != source["tex_sha256"]:
            raise ValueError(f"TeX digest differs: {path}")
        members = {}
        if single:
            members[path.name] = gzip.decompress(bundle.read_bytes())
        else:
            with tarfile.open(bundle) as archive:
                for item in archive:
                    if item.isfile():
                        if item.name in members:
                            raise ValueError(f"Ambiguous archive member: {item.name}")
                        members[item.name] = archive.extractfile(item).read()
        if members[source["member"] or path.name] != main:
            raise ValueError("Frozen manuscript and archive differ")
        files, union = [], set()
        for name, data in members.items():
            ext = Path(name).suffix.lower()
            file = {"member": name, "sha256": hashlib.sha256(data).hexdigest(), "screened": ext in TEXT_FORMATS}
            if file["screened"]:
                if ext == ".pdf":
                    body = "\n".join(extract_pages(data)["pages"])
                else:
                    body = data.decode("utf8", "replace")
                flags = markers(body)
                file["terms"] = sorted(flags)
                union.update(flags)
            files.append(file)
        for candidate, rules in candidates(union).items():
            used = set().union(*rules)
            signals = [f for f in files if used.intersection(f.get("terms", []))]
            hits.append({"source": "arXiv", "directory": source["version"], "family": None,
                         "candidate": candidate, "rules": rules, "signals": [source], "member_signals": signals})
        inventory.append({**source, "archive": bundle.relative_to(ROOT).as_posix(), "members": files})
    return hits, inventory


def read_trees(freeze):
    groups, objects = {}, {}
    for name, source in freeze["sources"].items():
        tree = json.loads((CAT / f"{name}-preprints.json").read_bytes())
        if tree["truncated"] or tree["sha"] != source["preprints_tree"]:
            raise ValueError("Incomplete or stale tree")
        mirror, commit = source["mirror"], source["commit"]
        if git_read(mirror, "rev-parse", f"{commit}:preprints").decode().strip() != tree["sha"]:
            raise ValueError(f"Subtree does not belong to {commit}")
        listing = git_read(mirror, "ls-tree", "-rz", tree["sha"]).split(b"\0")
        pinned = {}
        for line in filter(None, listing):
            meta, path = line.split(b"\t", 1)
            _, kind, oid = meta.split()
            if kind == b"blob":
                pinned[path.decode()] = oid.decode()
        if pinned != {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob"}:
            raise ValueError(f"Listing differs from pinned paths in {name}")
        if git_read(mirror, "show", f"{commit}:CONTENTS.md") != (CAT / f"{name}-CONTENTS.md").read_bytes():
            raise ValueError(f"Index does not belong to {commit}")
        grouped = defaultdict(list)
        for e in tree["tree"]:
            if e["type"] == "blob":
                slug, rel = e["path"].split("/", 1)
                grouped[slug].append((rel, e["sha"]))
                if Path(rel).suffix.lower() in TEXT_FORMATS:
                    objects.setdefault(e["sha"], (source["mirror"], Path(rel).suffix.lower()))
        groups[name] = grouped
    return groups, objects


def scan(workers=3, refresh_pdf=False, output=RESULTS):
    freeze = json.loads((CAT / "freeze.json").read_bytes())
    groups, objects = read_trees(freeze)
    (CAT / "pdftext-v2").mkdir(exist_ok=True)
    tokens, evidence = {}, {}
    pdfs = [(oid, mirror, refresh_pdf) for oid, (mirror, ext) in objects.items() if ext == ".pdf"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for oid, flags, stats in pool.map(pdf_text, pdfs, chunksize=2):
            tokens[oid] = flags
            evidence[oid] = stats
    for source in freeze["sources"].values():
        mirror = source["mirror"]
        ids = [k for k, v in objects.items() if v[0] == mirror and v[1] != ".pdf"]
        proc = subprocess.Popen(["git", "--git-dir", str(ROOT / mirror), "cat-file", "--batch"],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                env={**os.environ, "GIT_NO_LAZY_FETCH": "1"})
        try:
            for oid in ids:
                proc.stdin.write(oid.encode() + b"\n")
                proc.stdin.flush()
                actual, kind, size = proc.stdout.readline().split()
                if actual.decode() != oid or kind != b"blob":
                    raise ValueError(oid)
                body = proc.stdout.read(int(size))
                if len(body) != int(size) or proc.stdout.read(1) != b"\n":
                    raise ValueError("Incomplete blob")
                tokens[oid] = markers(body.decode("utf-8", "replace"))
        finally:
            proc.stdin.close()
            proc.stdout.close()
            if proc.wait() != 0:
                raise RuntimeError("Local Git read failed")
    rows, hits, summary = [], [], {}
    for name, grouped in groups.items():
        mapped = catalog_map((CAT / f"{name}-CONTENTS.md").read_text("utf-8"))
        if set(mapped) - grouped.keys():
            raise ValueError("Missing indexed manuscript")
        for slug, files in sorted(grouped.items()):
            scanned = [(rel, oid) for rel, oid in files if Path(rel).suffix.lower() in TEXT_FORMATS]
            flags = set().union(*(tokens[oid] for _, oid in scanned))
            top = [{"file": rel, "blob": oid, **evidence[oid]} for rel, oid in files
                   if "/" not in rel and oid in evidence]
            ok = any(p["text_chars"] >= 1000 and not p["withdrawal_notice"] for p in top)
            rows.append({"source": name, "directory": slug, "family": mapped.get(slug),
                         "tracked_files": len(files), "screened_files": len(scanned),
                         "fulltext": ok, "withdrawal_only": bool(top) and all(p["withdrawal_notice"] for p in top),
                         "primary_pdfs": top})
            for candidate, matched in candidates(flags).items():
                used = set().union(*matched)
                signals = [{"file": rel, "blob": oid, "terms": sorted(tokens[oid] & used)}
                           for rel, oid in scanned if tokens[oid] & used]
                hits.append({"source": name, "directory": slug, "family": mapped.get(slug),
                             "candidate": candidate, "rules": matched, "signals": signals})
        current = [r for r in rows if r["source"] == name]
        summary[name] = {**freeze["sources"][name], "directories": len(current),
                         "mapped": len(mapped), "families": len(set(mapped.values())),
                         "effective_fulltext": sum(r["fulltext"] for r in current),
                         "screened_file_paths": sum(r["screened_files"] for r in current)}
    extra, bundles = related_screen(freeze["related"])
    hits.extend(extra)
    inventory = {"sources": summary, "related": freeze["related"], "manuscripts": rows,
                 "related_bundles": bundles, "unique_screened_blobs": len(tokens), "unique_pdf_blobs": len(pdfs)}
    json_write(output / "collision_inventory.json", inventory)
    json_write(output / "collision_screen.json", hits)
    sealed = [CAT / "freeze.json", Path(__file__), output / "collision_inventory.json", output / "collision_screen.json"]
    json_write(output / "collision_scan_hashes.json",
               {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sealed})
    return inventory, hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--refresh-pdf", action="store_true", help="Re-extract every PDF from verified Git blob bytes.")
    parser.add_argument("--report-only", action="store_true", help="Use the saved screen for the same freeze.")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    from render_catalog_audit import publish
    with tempfile.TemporaryDirectory(prefix="collision_stage_", dir=RESULTS) as tmp:
        stage = Path(tmp)
        source = RESULTS if args.report_only else stage
        if not args.report_only:
            inventory, hits = scan(args.workers, args.refresh_pdf, stage)
            print({k: v["effective_fulltext"] for k, v in inventory["sources"].items()}, flush=True)
            for script in ("sync_catalog_review_sources.py", "sync_catalog_coverage.py"):
                subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / script), str(stage)], check=True)
        publish(source, stage)
        # Until review succeeds, the previously published screen and decisions stay together.
        for path in sorted(stage.iterdir(), key=lambda p: p.name == "collision_release.json"):
            path.replace(RESULTS / path.name)


if __name__ == "__main__":
    main()
