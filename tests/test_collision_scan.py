import importlib.util
import gzip
import io
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("collision_scan", ROOT / "src/collision_scan.py")
scan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scan)


@pytest.mark.parametrize(("candidate", "phrase"), [
    ("N1", r"local hidden-state model at \frac{5}{12}"),
    ("N10", "Two-qutrit Werner states"),
    ("N3", "Orr--Sommerfeld equation"), ("N3", r"Reynolds number and 1-y^2"),
    ("#2", "Husimi Rényi entropy"), ("N5", "products of length n of Kraus operators"),
    ("N6", r"$O(3)$ correlation inequalities"), ("#4", "Marcus–de Oliveira"),
    ("#4", r"normal matrices and det(A+B) in a convex hull"),
    ("#1", "negative partial transpose and distillation"),
    ("#3", r"\mathrm{PPT}^{2}"), ("#3", "PPT-square conjecture"),
])
def test_expected_candidates(candidate, phrase):
    assert candidate in scan.candidates(scan.markers(phrase))


def test_no_classification_from_isolated_generic_terms():
    assert not scan.candidates(scan.markers("Wigner semicircle theorem, positive matrix, convex hull."))


@pytest.mark.parametrize(("term", "fragment"), [
    ("assemblage_formula", r"\sigma_{a\mid x} = \operatorname{Tr}_A"),
    ("kraus_words", r"A_{i_1}\cdots A_{i_n}"),
    ("perm_product", r"\prod_{i=1}^n\left(\alpha_i+\beta_{\sigma(i)}\right)"),
    ("transpose_power", r"\left(\rho^{T_B}\right)^{\otimes n}"),
    ("spin_dot", r"q_i \cdot q_j"), ("ppt2", "PPT²"),
])
def test_formula_markers_do_not_depend_on_title_keywords(term, fragment):
    assert term in scan.markers(fragment)


def test_index_handles_parentheses_in_manuscript_directory():
    text = "**004. A result.**\n&emsp;[A paper](preprints/CAT(0)-spaces/paper.pdf)"
    assert scan.catalog_map(text) == {"CAT(0)-spaces": "004"}


def read_json(rel):
    return json.loads((ROOT / rel).read_bytes())


def test_physical_page_count_survives_embedded_formfeed():
    from pypdf import PdfReader
    inv = read_json("results/collision_inventory.json")
    row = next(x for x in inv["manuscripts"] if x["source"] == "revised" and
               x["directory"] == "The-Quasi-Riemann-Hypothesis-September-30-2026")
    pdf = next(p for p in row["primary_pdfs"] if p["file"] == "paper.pdf")
    data = scan.git_read(inv["sources"]["revised"]["mirror"], "cat-file", "blob", pdf["blob"])
    record = json.loads(gzip.decompress((scan.CAT / "pdftext-v2" / (pdf["blob"] + ".json.gz")).read_bytes()))
    assert any("\f" in page for page in record["pages"])
    assert len(PdfReader(io.BytesIO(data)).pages) == len(record["pages"]) == pdf["pages"] == 199


def test_coverage_denominators_and_source_inventory():
    inv = read_json("results/collision_inventory.json")
    coverage = read_json("results/collision_coverage.json")
    primary = {}
    for name, src in inv["sources"].items():
        rows = [row for row in inv["manuscripts"] if row["source"] == name]
        assert len(rows) == len({row["directory"] for row in rows}) == src["directories"]
        mapped = [r for r in rows if r["family"]]
        assert all(r["fulltext"] for r in mapped)
        assert len(mapped) == src["mapped"] == 730
        assert sum(r["fulltext"] for r in rows) == src["effective_fulltext"] == 758
        assert sum(r["tracked_files"] for r in rows) == src["preprint_blob_paths"]
        notices = coverage["notice_only"][name]
        assert len(notices) == len(rows) - src["effective_fulltext"] == 3
        assert all(not n["tex_files"] and len(n["files_in_pin"]) == 2 for n in notices)
        weil = next(n for n in notices if "Weil-classes" in n["directory"])["main_pdf"][0]
        assert weil["withdrawal_notice"] and weil["pages"] == 1 and weil["text_chars"] > 1000
        for row in rows:
            for p in row["primary_pdfs"]:
                primary[p["blob"]] = p["pages"]
    assert len(primary) == coverage["physical_pages"]["unique_primary_pdfs"] == 769
    assert sum(primary.values()) == coverage["physical_pages"]["primary_pages"] == 37599
    assert coverage["physical_pages"]["pages_without_text"] == 0


def test_every_screened_hit_has_pinned_statement_and_decision():
    raw = read_json("results/collision_screen.json")
    result = read_json("results/collision_hits.json")
    ident = lambda r: (r["source"], r["directory"], r["candidate"])
    core = [r for r in result["hits"] if r["source"] in {"arXiv", "revised", "upstream"}]
    assert len(core) == len(raw) == len({ident(r) for r in core})
    assert {ident(r) for r in core} == {ident(r) for r in raw}
    assert set(result["candidate_summary"]) == set(scan.RULES)
    for r in core:
        assert r["status"] in {"SAFE", "PARTIAL", "COLLISION"}
        assert r["comparison"] and r["theorem_and_assumptions"] and r["evidence"]
        for e in r["evidence"]:
            assert e["line_start"] <= e["line_end"]
            lines = (ROOT / e.get("local", e["file"])).read_text("utf8").splitlines()
            assert "\n".join(lines[e["line_start"]-1:e["line_end"]]) == e["statement"]
            if r["source"] != "arXiv":
                assert r["provenance"]["commit"] in e["url"]
    o3 = next(r for r in core if r["directory"].startswith("An-Isolated-Particle"))
    assert o3["status"] == "PARTIAL" and any(e.get("label") == "par:association" for e in o3["evidence"])
