"""Build both ledgers from the same screen, frozen statements and reviewed comparisons."""
from collections import Counter, defaultdict
import hashlib
import re
from urllib.parse import quote

from collision_scan import CAT, RESULTS, ROOT, RULES, TERMS, candidates, extract_pages, json_write, markers, write_text_atomic
from collision_report import (TARGETS, background_hits, block, compare_map, evidence, harvest_local,
                              load_background, locate_terms, read, summarize)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(row):
    return row["source"], row["directory"], row["candidate"]


def review_core(raw, sources):
    index = read(CAT / "review_index.json")
    decisions = read(ROOT / "docs/collision_reviews.json")
    positions, checked = {}, []
    for hit in raw:
        name, slug, candidate = identity(hit)
        reviews = [r for r in decisions if slug.startswith(r["prefix"])]
        if len(reviews) != 1 or candidate not in reviews[0]["decisions"]:
            raise ValueError(f"Missing or ambiguous adjudication for {identity(hit)}")
        review = reviews[0]
        decision = review["decisions"][candidate]
        src = sources.get(name)
        quotes = evidence(hit, review, src, index)
        prov = hit["signals"][0]
        if src:
            prov = {k: src[k] for k in ("url", "commit", "commit_date", "mirror")}
            prov["directory"] = "preprints/" + slug
            for path, start, end in review.get("contexts", []):
                oid = index[name][slug][path]
                local = CAT / "review_text" / (oid + ".tex")
                tracked = f"preprints/{slug}/{path}"
                quotes.append(block(tracked, local.read_text("utf8"), start, end, role="hypotheses or auxiliary comparison",
                                    blob=oid, local=local.relative_to(ROOT).as_posix(),
                                    url=f"{src['url']}/blob/{src['commit']}/{quote(tracked)}"))
            for sig in hit["signals"]:
                oid = sig["blob"]
                if oid not in positions:
                    positions[oid] = locate_terms(oid, sig["file"], src)
                sig["locations"] = {t: positions[oid].get(t, {"scope": "match across lines or pages of this blob"})
                                    for t in sig["terms"]}
        checked.append({**hit, "provenance": prov, "evidence": quotes, "status": decision["grade"],
                        "theorem_and_assumptions": review["claim"], "comparison": decision["reason"]})
    return checked


def pdf_rows(background, page_store, pdf_inventory):
    rows = harvest_local()
    local = {r["file"]: r for r in read(ROOT / "docs/collision_local_reviews.json")}
    for row in rows:
        row["provenance"]["pdf_pages"] = local[row["directory"]]["pages"]
    bg = background_hits(background)
    rows.extend(bg)
    steering = read(ROOT / "docs/collision_steering_reviews.json")
    for source in steering:
        path = ROOT / "inputs/catalog_related" / (source["id"] + ".pdf")
        if digest(path) != source["sha256"]:
            raise ValueError(f"Steering PDF changed: {path.name}")
        for target, decision in source["reviews"].items():
            ref = {"local": path.relative_to(ROOT).as_posix(), "version": source["version"], "url": source["url"],
                   "sha256": source["sha256"], "pdf_pages": decision["pages"], "locator": decision["locator"]}
            rows.append({"source": "related-steering", "directory": source["version"], "family": None,
                         "candidate": target, "status": decision["status"], "evidence": [ref], "provenance": ref,
                         "theorem_and_assumptions": decision["claim"], "comparison": decision["comparison"]})
    if background:
        ref = dict(next(r["provenance"] for r in bg if r["source_id"] == "fiedler"))
        ref.update(pdf_pages=[1, 4, 5], locator="PDF p. 1, main theorem; pp. 4–5, Lidskiĭ–Wielandt discussion")
        rows.append({"source": "background-screen", "source_id": "fiedler", "directory": "fiedler", "family": None,
                     "candidate": "N5", "status": "SAFE", "evidence": [ref], "provenance": ref,
                     "theorem_and_assumptions": "For two Hermitian matrices with specified eigenvalues, det(A+B) lies between the minimum and maximum permutation products. The bounds are sharp for the supplied spectra.",
                     "comparison": "Wielandt appears in a spectral comparison for sums of Hermitian matrices. The result gives no index for products of Kraus operators."})
    by_path = defaultdict(list)
    for row in rows:
        ref = row["provenance"]
        if ref.get("pdf_pages"):
            by_path[ref["local"]].append(row)
        else:
            row["review_basis"] = "publication metadata only"
    for path, reviews in by_path.items():
        data = (ROOT / path).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        pages = extract_pages(data)["pages"]
        screened = candidates(markers("\n".join(pages)))
        covered = {r["candidate"] for r in reviews}
        if screened.keys() - covered:
            raise ValueError(f"Unreviewed local PDF triggers in {path}: {screened.keys() - covered}")
        pdf_inventory[path] = {"sha256": sha, "pages": len(pages), "pages_with_text": sum(bool(s.strip()) for s in pages),
                               "screened_candidates": sorted(screened), "reviewed_candidates": sorted(covered),
                               "local_paths": [path]}
        for row in reviews:
            ref = row["provenance"]
            if ref["sha256"] != sha:
                raise ValueError(path)
            keys = []
            for n in ref["pdf_pages"]:
                if not 1 <= n <= len(pages):
                    raise ValueError(f"Missing source page {n} in {path}")
                k = f"{sha}#page={n}"
                page_store[k] = {"file": path, "sha256": sha, "physical_page": n, "text": pages[n-1]}
                keys.append(k)
            row["statement_pages"] = keys
            row["review_basis"] = "frozen PDF at indicated physical pages"
            row["fulltext_screen_rules"] = screened.get(row["candidate"], [])
    by_hash = {r["sha256"]: r for r in pdf_inventory.values()}
    for directory in ["catalog_related", "n3_gate", "steering_gate", "background_gate"]:
        for path in sorted((ROOT / "inputs" / directory).glob("*.pdf")):
            sha = digest(path)
            if sha not in by_hash:
                raise ValueError(f"Unaccounted local related PDF: {path.name}")
            local_paths = by_hash[sha]["local_paths"]
            alias = path.relative_to(ROOT).as_posix()
            if alias not in local_paths:
                local_paths.append(alias)
    return rows


def render_markdown(report, inventory, coverage):
    hits, catalog = report["hits"], report["catalog"]
    md = ["# Workflow A · manuscript collision report", "",
          "A COLLISION records an extant theorem claim with the target quantifiers. PARTIAL records a restricted result, a bound or a numerical precursor. SAFE is relative to the stated corpus and search rules. Proof audits for #1 and #3 belong to workflows B and C.",
          "", "| Candidate | Catalog only | Including related literature | Catalog rows | Other rows |",
          "|---|---|---|---:|---:|"]
    for k, v in report["candidate_summary"].items():
        c = report["frozen_catalog_only"][k]
        md.append(f"| {k} · {v['target']} | {c['grade']} | **{v['grade']}** | {c['hits']} | {v['hits']-c['hits']} |")
    md.extend(["", "N10 is a topic description. Here its unresolved target is the sharp arbitrary-POVM threshold or a strict advantage over projective measurements. The broad question of obtaining a qutrit Werner bound already has exact analytical results. In the normalized antisymmetric-projector visibility convention the reviewed bounds are 43/108 ≤ R_POVM ≤ 2/3. For isotropic qutrits a finite witness below the projective threshold would require 8/27 < v < 5/12. [Steering comparisons](../docs/steering_gate.md)",
               "", "For #1 the all-copy claim is in the related arXiv source. For #3 family 272 states a dimension-10 result for two PPT maps without a trace-preservation hypothesis and a dimension-21 trace-preserving channel-square result. The stronger dimension-10 CPTP-pair requirement is outside the first theorem. For N6, the finite-graph same-component sign has direct prior coverage. The unrestricted interacting dot-product sign requires a separate argument.",
               "", "## Frozen editions and effective coverage", "",
               "| Source | Pin and date | HEAD check (UTC) | Repository files | Preprint files | Screened files | Indexed full texts | All research texts |",
               "|---|---|---|---:|---:|---:|---:|---:|"])
    for name, src in catalog.items():
        rr = [r for r in inventory["manuscripts"] if r["source"] == name]
        head = report["public_head_observations"].get(name, {})
        md.append(f"| {name} | [{src['commit']}]({src['url']}/tree/{src['commit']}) · {src['commit_date']} | "
                  f"{head.get('status','unavailable')} {head.get('checked_utc','')} | {src['git_blob_paths']:,} | "
                  f"{src['preprint_blob_paths']:,} | {src['screened_file_paths']:,} | "
                  f"{sum(r['fulltext'] for r in rr if r['family'])}/{src['mapped']} | "
                  f"{src['effective_fulltext']}/{src['directories']} ({src['effective_fulltext']/src['directories']:.2%}) |")
    p = coverage["physical_pages"]
    md.extend(["", f"Across the two trees, {inventory['unique_screened_blobs']:,} distinct source blobs were screened, including {inventory['unique_pdf_blobs']} PDFs. "
               f"The {p['unique_primary_pdfs']} distinct primary PDFs contain {p['primary_pages']:,} physical pages, of which {p['pages_without_text']} had empty extracted text. "
               "Coverage also requires a research PDF and is independently reconciled with TeX roots and statement environments. Shared manuscripts appear in both edition counts. "
               "[Directory inventory](collision_inventory.json) · [Page checks and local mirror comparisons](collision_coverage.json)",
               "", "All PDF, TeX, bibliography, Markdown and plain-text paths under preprints were screened. The catalog index was checked independently. Code, data, Lean modules and root-level overview material are outside the exhaustive manuscript-text denominator. The lexicon can miss alternate notation or language. A zero-hit cell gives no global novelty guarantee.",
               "", "Each edition has three one-page withdrawal notices with no research source in the directory. The advertised family count and the number of distinct family headings associated with indexed manuscripts are different fields."])
    for name in catalog:
        md.append(f"- {name} · {catalog[name]['families']} mapped family IDs. Notice directories: " +
                  ", ".join(r["directory"] for r in coverage["notice_only"][name]) + ".")
    md.extend(["", "## Review reconciliation", "",
               f"The raw ledger has {report['reconciliation']['raw_screen_rows']} catalog and arXiv bundle triggers. All were matched one-to-one to a statement review. After adding selected PDF comparisons the ledger contains {len(hits)} rows.",
               "", "| Source | Source–candidate or subclaim rows |", "|---|---:|"])
    for name, n in Counter(h["source"] for h in hits).items():
        md.append(f"| {name} | {n} |")
    md.extend(["", "The PDF comparisons include theorem-directed reading as well as full-text triggers. Two background publication records have metadata evidence only. Some retrieved documents contain only a talk abstract, project objective or auxiliary lemma. The cited version of the Kyushu ZAMM preprint was unavailable for local freezing in the N3 register. The RIMS precursor is identified separately. Extraction can damage mathematical notation in PDFs. Use the pinned physical page for the typeset formula.",
               "", "[Machine-readable reviews](collision_hits.json) · [Selected PDF pages](collision_statement_pages.json) · [Search rules and screened sources](../docs/collision_workflow.md) · [Status counts by source](collision_decisions.pdf)",
               "", "## Statements, hypotheses and comparisons"])
    for k in TARGETS:
        md += ["", f"### {k}", ""]
        groups = defaultdict(list)
        for h in hits:
            if h["candidate"] == k:
                groups[(h["directory"], h["status"], h["theorem_and_assumptions"], h["comparison"])].append(h)
        for (slug, grade, claim, comparison), group in groups.items():
            md += [f"**{grade} · {slug}** · " + ", ".join(h["source"] for h in group), "", claim + " " + comparison, ""]
            first = group[0]
            if "subclaim_verdict" in first:
                md += [f"Source status · {first['source_status']}. Subclaim · {first['subclaim']} ({first['subclaim_verdict']}). "
                       f"Named target · {first['reviewed_target']} ({first['target_verdict']}).", ""]
            refs = []
            for e in first["evidence"]:
                if "line_start" in e:
                    where = e.get("label", e["file"].split("/")[-1]) + f" L{e['line_start']}–{e['line_end']}"
                    url = e["url"] + (f"#L{e['line_start']}-L{e['line_end']}" if e.get("blob") else "")
                    refs.append(f"[{where}]({url})")
                elif e.get("pdf_pages"):
                    refs.append(f"[{e['locator']}](../{e['local']}#page={e['pdf_pages'][0]})")
                else:
                    refs.append(f"[{e['locator']}]({e['url']})")
            md += [" · ".join(refs), ""]
    bg = report["independent_background"]
    if bg:
        md += ["## Background access limits", "", f"The embedded background register has SHA-256 {bg['sha256']}. [Original register](background_gate.json)", ""]
        for gap in bg["comparisons"]["coverage_gaps"]:
            md += [f"- {gap['subject']}. {gap['limitation']} [Source]({gap['url']})"]
    return "\n".join(md) + "\n"


def plot_decisions(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharex=True, sharey=True, layout="constrained")
    for ax, title, cols in zip(axes, ["Pinned catalogs", "Related literature"],
                               [report["frozen_catalog_only"], summarize([h for h in report["hits"] if h["source"] not in report["catalog"]])]):
        starts = [0]*len(cols)
        for grade, color in [("SAFE", "#9da9b3"), ("PARTIAL", "#d89124"), ("COLLISION", "#923649")]:
            sizes = [v["counts"][grade] for v in cols.values()]
            ax.barh(list(cols), sizes, left=starts, label=grade, color=color)
            starts = [a+b for a,b in zip(starts,sizes)]
        ax.set_title(title)
        ax.set_xlabel("Comparison rows")
        ax.spines[["top","right"]].set_visible(False)
        for target, count in zip(cols, starts):
            ax.annotate(str(count), (count, target), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8)
    axes[0].set_xlim(0, axes[0].get_xlim()[1]*1.09)
    for fmt in ["pdf", "png"]:
        metadata = {"CreationDate": None, "ModDate": None} if fmt == "pdf" else {}
        fig.savefig(output / ("collision_decisions." + fmt), dpi=160, metadata=metadata)
    plt.close(fig)


def publish(source, output):
    hashes = read(source / "collision_scan_hashes.json")
    for path in (CAT / "freeze.json", ROOT / "src/collision_scan.py", source / "collision_inventory.json", source / "collision_screen.json"):
        if digest(path) != hashes[path.name]:
            raise ValueError(f"Screen inputs changed; run the full scanner: {path.name}")
    freeze = read(CAT / "freeze.json")
    inv = read(source / "collision_inventory.json")
    raw = read(source / "collision_screen.json")
    coverage = read(source / "collision_coverage.json")
    map_counts = compare_map(raw, freeze["sources"])
    hits = review_core(raw, freeze["sources"])
    if Counter(map(identity, hits)) != Counter(map(identity, raw)) or len({identity(r) for r in raw}) != len(raw):
        raise ValueError("Raw and adjudicated identities differ")
    background = load_background()
    pages, pdf_inventory = {}, {}
    hits.extend(pdf_rows(background, pages, pdf_inventory))
    if len(hits) != len({identity(h) for h in hits}):
        raise ValueError("Duplicate adjudication")
    heads_file = CAT / "head_check.json"
    heads = read(heads_file) if heads_file.exists() else {}
    if any(v["pin"] != freeze["sources"][k]["commit"] for k,v in heads.items()):
        raise ValueError("HEAD observations refer to different pins")
    report = {"freeze_utc": freeze["first_verified_utc"], "catalog": inv["sources"], "public_head_observations": heads,
              "candidate_summary": summarize(hits),
              "frozen_catalog_only": summarize([h for h in hits if h["source"] in inv["sources"]]),
              "independent_index_hits_also_in_fulltext_screen": map_counts, "independent_background": background,
              "reconciliation": {"raw_screen_rows": len(raw), "reviewed_raw_rows": len(raw),
                                 "additional_rows": len(hits)-len(raw), "unreviewed_raw_rows": 0, "total": len(hits)},
              "related_pdf_screen": pdf_inventory, "screen_lexicon": TERMS, "screen_rules": RULES, "hits": hits}
    json_write(output / "collision_statement_pages.json", pages)
    json_write(output / "collision_hits.json", report)
    write_text_atomic(output / "collision_report.md", render_markdown(report, inv, coverage))
    plot_decisions(report, output)
    release = {p.name: digest(p) for p in output.glob("collision_*") if p.is_file()}
    for name in ["collision_inventory.json", "collision_screen.json", "collision_coverage.json", "collision_scan_hashes.json"]:
        release[name] = digest(source / name)
    json_write(output / "collision_release.json", release)
    print(report["reconciliation"], flush=True)
