"""Attach checked statements and assumptions to the exhaustive screen, failing on new hits."""
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import quote

from collision_scan import CAT, ROOT, RESULTS, RULES, TERMS, PATTERN, candidates, extract_pages, git_read, json_write, markers, normalize, write_text_atomic

TARGETS = {
    "N1": "Finite-POVM steering below 5/12 for two-qutrit isotropic states",
    "N10": "POVM steering for two-qutrit Werner states",
    "N3": "First modal instability of clamped plane Poiseuille flow, all wavenumbers and both parities",
    "#2": "Sharp single-mode Wigner L¹ versus squared integral of √Husimi-Q, coefficient 1/(8π)",
    "N5": "Extremal fixed-length Kraus-word spanning index of a primitive CP map",
    "N6": "Finite zero-field classical O(3) ferromagnet, same-component and dot-product covariance signs",
    "#4": "Marcus–de Oliveira determinant of a sum of normal matrices in the permutation-product convex hull",
    "#1": "Existence of an NPT state undistillable for every number of copies",
    "#3": "PPT-composition and PPT-channel-square entanglement-breaking conjectures",
}
ENVIRONMENT = re.compile(r"\\begin\{(theorem|thm|lemma|proposition|corollary|conjecture)\}(.*?)\\end\{\1\}", re.S)


def read(path):
    return json.loads(path.read_bytes())


def summarize(rows):
    rank = ["SAFE", "PARTIAL", "COLLISION"]
    out = {}
    for key, title in TARGETS.items():
        grades = [h["status"] for h in rows if h["candidate"] == key]
        out[key] = {"target": title, "hits": len(grades), "grade": max(grades, key=rank.index, default="SAFE"),
                    "counts": {s: grades.count(s) for s in rank}}
    return out


def load_background():
    """Preserve the independent reviewer's schema and qualifications verbatim."""
    path = RESULTS / "background_gate.json"
    if not path.exists():
        return None
    data = path.read_bytes()
    md = ROOT / "docs/background_gate.md"
    comparisons = json.loads(data)
    manifest = ROOT / comparisons["source_manifest"]
    source_bytes = manifest.read_bytes()
    return {"source": "independent-background", "json": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(data).hexdigest(), "comparisons": comparisons,
            "source_manifest": json.loads(source_bytes), "source_manifest_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "markdown": md.relative_to(ROOT).as_posix() if md.exists() else None,
            "markdown_sha256": hashlib.sha256(md.read_bytes()).hexdigest() if md.exists() else None}


def background_hits(background):
    if not background:
        return []
    data = background["comparisons"]
    root = (ROOT / data["source_manifest"]).parent
    sources = {entry["id"]: entry for entry in background["source_manifest"]["sources"]}
    for source in sources.values():
        if source.get("file") and hashlib.sha256((root / source["file"]).read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Background source changed: {source['id']}")
    rows = []
    for r in data["rows"]:
        source = sources[r["source_id"]]
        target = r["target"]
        candidate = target.split(".")[0]
        grade = r["target_verdict"]
        if target.startswith("N6.") and grade == "COLLISION":
            grade = "PARTIAL"  # One of the two N6 observables is fully covered.
        ref = {**source, "url": source["landing_url"], "locator": r["locator"], "pdf_pages": r["pdf_pages"],
               "local": (root / source["file"]).relative_to(ROOT).as_posix() if source.get("file") else None}
        if r["pdf_pages"] and max(r["pdf_pages"]) > source["pages"]:
            raise ValueError(f"Page outside source: {r['id']}")
        rows.append({"source": "independent-background", "directory": r["id"], "family": None,
                     "candidate": candidate, "reviewed_target": target, "source_id": r["source_id"],
                     "status": grade, "target_verdict": r["target_verdict"], "subclaim": r["subclaim"],
                     "subclaim_verdict": r["subclaim_verdict"], "source_status": r["source_status"],
                     "theorem_and_assumptions": r["assumptions"] + " " + r["conclusion"],
                     "comparison": r["reason"], "provenance": ref, "evidence": [ref]})
    return rows


def compare_map(raw, sources):
    by_id = {(r["source"], r["directory"], r["candidate"]): r for r in raw}
    counts = {}
    for name, src in sources.items():
        text = (CAT / f"{name}-CONTENTS.md").read_text("utf8")
        count = 0
        for family in re.split(r"(?=^\*\*\d+\.)", text, flags=re.M)[1:]:
            header, *papers = re.split(r"(?=^&emsp;)", family, flags=re.M)
            for paper in papers:
                slug = paper.split("](preprints/", 1)[1].split("/", 1)[0]
                for k, rules in candidates(markers(header + "\n" + paper)).items():
                    row = by_id.get((name, slug, k))
                    if row is None:
                        raise ValueError(f"Map-only hit requires theorem review: {name}/{slug}/{k}")
                    row["map_match"] = {"rules": rules, "path": "CONTENTS.md", "commit": src["commit"]}
                    count += 1
        counts[name] = count
    return counts


def block(path, body, start, end, **meta):
    lines = body.splitlines()
    if not (1 <= start <= end <= len(lines)):
        raise ValueError((path, start, end))
    return {"file": path, "line_start": start, "line_end": end,
            "statement": "\n".join(lines[start-1:end]), **meta}


def evidence(hit, review, src, index):
    directory = hit["directory"]
    if hit["source"] == "arXiv":
        info = hit["signals"][0]
        body = (ROOT / info["file"]).read_text("utf8")
        out = []
        for span in review["select"]:
            a, b = map(int, span.removeprefix("lines:").split("-"))
            out.append(block(info["file"], body, a, b, sha256=info["tex_sha256"], url=info["url"]))
        return out
    wanted = set(review["select"])
    found = {}
    for path, oid in index[hit["source"]][directory].items():
        local = CAT / "review_text" / (oid + ".tex")
        data = local.read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != oid:
            raise ValueError(f"Changed TeX: {local}")
        body = data.decode("utf-8", "replace")
        for match in ENVIRONMENT.finditer(body):
            for label in wanted.intersection(re.findall(r"\\label\{([^}]+)\}", match[0])):
                full = f"preprints/{directory}/{path}"
                found[label] = block(full, body, body.count("\n", 0, match.start())+1,
                                     body.count("\n", 0, match.end())+1,
                                     blob=oid, label=label, local=local.relative_to(ROOT).as_posix(),
                                     url=f"{src['url']}/blob/{src['commit']}/{quote(full)}")
    if found.keys() != wanted:
        raise ValueError((directory, wanted - found.keys()))
    return [found[label] for label in review["select"]]


def harvest_local():
    records = read(ROOT / "docs/collision_local_reviews.json")
    directory = ROOT / "inputs/n3_gate"
    dest = ROOT / "inputs/catalog_related"
    hits = []
    for r in records:
        file = r["file"]
        target = dest / file
        data = (directory / file).read_bytes() if (directory / file).exists() else target.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != r["sha256"] or (target.exists() and target.read_bytes() != data):
            raise ValueError(f"Local mirror mismatch: {file}")
        if not target.exists():
            target.write_bytes(data)
        doc = extract_pages(data)
        matched = candidates(markers("\n".join(doc["pages"])))
        if matched.keys() != {"N3"}:
            raise ValueError(f"Local contribution needs review: {file}: {matched}")
        ref = {"local": target.relative_to(ROOT).as_posix(), "origin_local": "inputs/n3_gate/" + file,
               "url": r["url"], "sha256": digest, "physical_pages": doc["page_count"], "locator": r["locator"]}
        hits.append({"source": "local-related", "directory": file, "family": None, "candidate": "N3",
                     "rules": matched["N3"], "signals": [ref], "provenance": ref, "evidence": [ref],
                     "status": r["grade"], "theorem_and_assumptions": r["claim"], "comparison": r["reason"]})
    return hits


def locate_terms(oid, file, src):
    """First source occurrence of each trigger, with physical page or TeX line."""
    if file.lower().endswith(".pdf"):
        chunks = json.loads(gzip.decompress((CAT / "pdftext-v2" / (oid + ".json.gz")).read_bytes()))["pages"]
        unit = "page"
    else:
        chunks = git_read(src["mirror"], "cat-file", "blob", oid).decode("utf8", "replace").splitlines()
        unit = "line"
    found = {}
    for n, chunk in enumerate(chunks, 1):
        s = normalize(chunk)
        for m in PATTERN.finditer(s):
            if m.lastgroup not in found:
                found[m.lastgroup] = {unit: n, "matched": m[0], "context_normalized": s[max(0,m.start()-55):m.end()+65]}
    return found


def publish():
    freeze = read(CAT / "freeze.json")
    inv = read(RESULTS / "collision_inventory.json")
    raw = read(RESULTS / "collision_screen.json")
    map_checks = compare_map(raw, freeze["sources"])
    decisions = read(ROOT / "docs/collision_reviews.json")
    index = read(CAT / "review_index.json")
    coverage = read(RESULTS / "collision_coverage.json")
    hits, positions = [], {}
    for hit in raw:
        matching = [r for r in decisions if hit["directory"].startswith(r["prefix"])]
        if len(matching) != 1:
            raise ValueError(f"Review missing or ambiguous: {hit['directory']}")
        r = matching[0]
        decision = r["decisions"][hit["candidate"]]
        src = freeze["sources"].get(hit["source"])
        prov = ({"url": src["url"], "commit": src["commit"], "commit_date": src["commit_date"],
                 "mirror": src["mirror"], "directory": "preprints/" + hit["directory"]}
                if src else hit["signals"][0])
        if src:
            for signal in hit["signals"]:
                oid = signal["blob"]
                if oid not in positions:
                    positions[oid] = locate_terms(oid, signal["file"], src)
                signal["locations"] = {term: positions[oid].get(term, {"scope": "cross-line or cross-page match in complete blob"})
                                       for term in signal["terms"]}
        hits.append({**hit, "provenance": prov, "evidence": evidence(hit, r, src, index),
                     "status": decision["grade"], "theorem_and_assumptions": r["claim"],
                     "comparison": decision["reason"]})
    hits.extend(harvest_local())
    core = [h for h in hits if h["source"] in freeze["sources"]]
    background = load_background()
    hits.extend(background_hits(background))
    summary = summarize(hits)
    json_write(RESULTS / "collision_hits.json", {
        "freeze_utc": freeze["first_verified_utc"], "catalog": inv["sources"], "candidate_summary": summary,
        "frozen_catalog_only": summarize(core),
        "independent_index_hits_also_in_fulltext_screen": map_checks,
        "independent_background": background,
        "screen_lexicon": TERMS, "screen_rules": RULES, "hits": hits})
    write_markdown(freeze, inv, hits, summary, coverage, background)


def write_markdown(freeze, inv, hits, summary, coverage, background):
    md = ["# Workflow A · manuscript collision report", "",
          f"Frozen {freeze['first_verified_utc'][:10]} UTC. A COLLISION denotes an existing claim with the target quantifiers. "
          "PARTIAL denotes a matching subclaim, a restricted result, or a numerical precursor. SAFE is scoped to the screened corpus and recorded terms. Proof validity is a separate question.",
          "", "## Decisions", "", "| Candidate | Target | Catalog only | Combined | Catalog rows | Related rows | Background rows |",
          "|---|---|---|---|---:|---:|---:|"]
    catalog_grades = summarize([h for h in hits if h["source"] in inv["sources"]])
    for k, r in summary.items():
        cat = catalog_grades[k]
        bg = sum(h["source"] == "independent-background" and h["candidate"] == k for h in hits)
        md.append(f"| {k} | {r['target']} | {cat['grade']} | **{r['grade']}** | {cat['hits']} | {r['hits']-cat['hits']-bg} | {bg} |")
    md += ["", "The scope collisions are the arbitrary-copy NPT claim and the family 272 PPT-square claim. "
           "For N6, family 215's finite-graph single-component sign lemma covers the entire C_z subclaim. "
           "The sign of the dot-product covariance remains outside that lemma. See the exact statements below.",
           "", "## Frozen inventory", "", "| Snapshot | Commit | Tracked files | Preprint files | Screened paths | Map | Directories | Research full texts |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k,s in inv["sources"].items():
        md.append(f"| {k} | [{s['commit'][:12]}]({s['url']}/tree/{s['commit']}) | {s['git_blob_paths']:,} | {s['preprint_blob_paths']:,} | {s['screened_file_paths']:,} | {s['mapped']} | {s['directories']} | {s['effective_fulltext']} |")
    p = coverage["physical_pages"]
    s = inv["sources"]["revised"]
    mapped_full = sum(row["fulltext"] for row in inv["manuscripts"] if row["source"]=="revised" and row["family"])
    notices = len(coverage["notice_only"]["revised"])
    md += ["", f"Each pin contains {s['mapped']} indexed manuscripts, {mapped_full} with research full text, plus "
           f"{s['directories']-s['mapped']} other preprint directories. Of the latter, {s['effective_fulltext']-mapped_full} "
           f"contain research full text and {notices} contain one-page withdrawal notices. A primary PDF exists in all "
           f"{s['directories']} directories. Research coverage is {s['effective_fulltext']}/{s['directories']} "
           f"({s['effective_fulltext']/s['directories']:.2%}) per pin. The map advertises 375 families and its individually "
           f"numbered headings map to {s['families']} distinct family IDs. The snapshots share manuscript directories and many blobs.",
           "", f"The scan read {inv['unique_screened_blobs']:,} distinct blobs, including {inv['unique_pdf_blobs']} PDFs. "
           f"The {p['unique_primary_pdfs']} distinct primary PDFs contain {p['primary_pages']:,} physical pages. "
           "Every primary page has extractable text. One Smith–Toda contents tail has fewer than 40 characters. "
           "The September 30 Quasi-Riemann paper has 199 physical pages. Each cached JSON record stores a page array and the parser's page count. "
           "[Corrected cache](../inputs/catalog/pdftext-v2/) · [Page cross-check](catalog_page_coverage.json) · [Coverage evidence](collision_coverage.json)",
           "", "An independent Git source scan located a TeX document root and a theorem, proposition, corollary, claim or lemma environment in every directory counted as research full text. The coverage ledger names a root and a statement file for each. The three notice directories each contain a README and a notice PDF. No TeX or original theorem text was found for those three titles in either pinned tree. Related Kuga–Satake reductions are separate manuscripts. The source-language inventory includes incidental references to retracted work and mathematical retractions.",
           ""]
    for row in coverage["notice_only"]["revised"]:
        paths = ", ".join(row["files_in_pin"])
        md.append(f"- {paths}")
    md += ["", "The lexical screen covers every preprint PDF, TeX file, bibliography, Markdown note and plain-text attachment. Terms can co-occur across files within a single manuscript directory. Binary data, code, Lean files and CI logs count in the source inventory. Their textual content is outside the manuscript screen. The family 272 provenance check includes the separate local formalization mirror. Four versioned arXiv bundles and eight additional local Poiseuille documents were compared separately. The 2009 Kyushu download returned empty content or HTTP 403 on alternate routes; the separately identified RIMS precursor is frozen.",
           "", f"All {len(hits)} source–candidate rows have an adjudication. Rows shared between editions retain separate blob/commit provenance in [the hit ledger](collision_hits.json). "
           "The following entries group equal decisions for reading. The ledger retains complete selected theorem environments or PDF-page locators, original notation and assumptions. "
           "[Source inventories](collision_inventory.json) · [Freeze and source digests](../inputs/catalog/freeze.json) · [Family 272 handoff](../docs/collision_family272_handoff.md)",
           "", "## Statement comparisons", ""]
    grouped = {}
    for h in hits:
        if h["source"] != "independent-background":
            grouped.setdefault((h["candidate"], h["directory"]), []).append(h)
    for c in TARGETS:
        md += [f"### {c}", ""]
        rows = [group for (key,_),group in grouped.items() if key == c]
        if not rows:
            md += ["The catalog and related-text screen returned zero candidate rows. Independent background comparisons appear below.", ""]
        for group in rows:
            h = group[0]
            names = ", ".join(x["source"] for x in group)
            e = h["evidence"][0]
            loc = e.get("label") or e.get("locator") or f"lines {e['line_start']}–{e['line_end']}"
            url = e.get("url")
            md += [f"**{h['status']} · {h['directory']}** ({names})", "",
                   h["theorem_and_assumptions"] + " " + h["comparison"] + f" [{loc}]({url})", ""]
    md += ["## Independent background literature", ""]
    if background:
        md += [f"These independently reviewed sources are outside the two catalog-tree denominators. "
               f"The original comparison data are embedded with SHA-256 {background['sha256']} in the hit ledger. "
               "[Source data](background_gate.json)", ""]
        bg_rows = [h for h in hits if h["source"] == "independent-background"]
        md += [f"The merge contains {len(bg_rows)} background comparisons. Each row retains the source author's hypotheses, "
               "publication or correction status, subclaim verdict and verdict for the named target. "
               "A collision for N6.z counts as partial coverage of the two-observable N6 project. "
               "[Background analysis](../docs/background_gate.md)", ""]
        for target, decision in background["comparisons"]["targets"].items():
            md += [f"### {target} · {decision['target_verdict']}", "", decision["finding"], ""]
            for r in (h for h in bg_rows if h["reviewed_target"] == target):
                ref = r["provenance"]
                md += [f"**{r['directory']} · {ref['title']}** ({r['source_status']}). "
                       f"{r['theorem_and_assumptions']} {r['comparison']} "
                       f"Subclaim {r['subclaim_verdict']}, target {r['target_verdict']}. "
                       f"[{ref['locator']}]({ref['url']})", ""]
        if background["comparisons"]["coverage_gaps"]:
            md += ["### Background access limits", ""]
            for gap in background["comparisons"]["coverage_gaps"]:
                md += [f"- {gap['subject']}. {gap['limitation']} [Source record]({gap['url']})"]
    else:
        md.append("The independent background ledger was absent at report generation.")
    write_text_atomic(RESULTS / "collision_report.md", "\n".join(md) + "\n")


if __name__ == "__main__":
    publish()
