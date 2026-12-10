from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_background_provenance_and_frozen_denominator():
    report = json.loads((ROOT / "results/collision_hits.json").read_bytes())
    rows = [row for row in report["hits"] if row["source"] in report["catalog"]]
    expected = Counter(row["candidate"] for row in rows)
    assert {k: v["hits"] for k, v in report["frozen_catalog_only"].items()} == {
        k: expected[k] for k in report["candidate_summary"]}
    register = ROOT / "results/background_gate.json"
    imported = report["independent_background"]
    if register.exists():
        assert imported["comparisons"] == json.loads(register.read_bytes())
        assert imported["sha256"] == hashlib.sha256(register.read_bytes()).hexdigest()
        assert imported["sha256"] in (ROOT / "results/collision_report.md").read_text("utf8")
        normalized = {r["directory"]: r for r in report["hits"] if r["source"] == "independent-background"}
        assert len(normalized) == len(imported["comparisons"]["rows"])
        for row in imported["comparisons"]["rows"]:
            out = normalized[row["id"]]
            assert out["target_verdict"] == row["target_verdict"]
            assert out["subclaim_verdict"] == row["subclaim_verdict"]
            assert out["source_status"] == row["source_status"]
            assert out["reviewed_target"] == row["target"]
            assert out["provenance"]["pdf_pages"] == row["pdf_pages"]
    else:
        assert imported is None


def test_local_supplements_have_checked_pdf_and_review_locator():
    report = json.loads((ROOT / "results/collision_hits.json").read_bytes())
    rows = [r for r in report["hits"] if r["source"] == "local-related"]
    expected = json.loads((ROOT / "docs/collision_local_reviews.json").read_bytes())
    assert {row["directory"] for row in rows} == {s["file"] for s in expected}
    for row in rows:
        ref = row["provenance"]
        assert ref["locator"] and ref["physical_pages"] > 0
        assert hashlib.sha256((ROOT / ref["local"]).read_bytes()).hexdigest() == ref["sha256"]


def test_release_hashes_and_fulltext_reconciliation():
    results = ROOT / "results"
    release = json.loads((results / "collision_release.json").read_bytes())
    for name, digest in release.items():
        assert hashlib.sha256((results / name).read_bytes()).hexdigest() == digest
    report = json.loads((results / "collision_hits.json").read_bytes())
    raw = json.loads((results / "collision_screen.json").read_bytes())
    reviewed = [r for r in report["hits"] if r["source"] in {*report["catalog"], "arXiv"}]
    assert report["reconciliation"]["raw_screen_rows"] == len(raw) == len(reviewed)
    assert report["reconciliation"]["total"] == len(report["hits"])
    pages = json.loads((results / "collision_statement_pages.json").read_bytes())
    for row in report["hits"]:
        if row.get("statement_pages"):
            ref = row["provenance"]
            assert [pages[k]["physical_page"] for k in row["statement_pages"]] == ref["pdf_pages"]
            assert all(pages[k]["sha256"] == ref["sha256"] for k in row["statement_pages"])
    steering = {(r["directory"], r["candidate"]): r for r in report["hits"] if r["source"]=="related-steering"}
    assert steering["1501.03332v3", "N10"]["provenance"]["pdf_pages"] == [3, 5]
    assert steering["quant-ph/0612147v3", "N1"]["status"] == steering["quant-ph/0612147v3", "N10"]["status"] == "PARTIAL"
    assert report["frozen_catalog_only"]["N10"]["grade"] == "SAFE"
    assert report["candidate_summary"]["N10"]["grade"] == "PARTIAL"


def test_bibliography_trigger_is_reviewed_against_manuscript_theorem():
    report = json.loads((ROOT / "results/collision_hits.json").read_bytes())
    row = next(r for r in report["hits"] if r["directory"] == "2611.34921v1" and r["candidate"] == "#3")
    assert row["status"] == "SAFE"
    assert [m["member"] for m in row["member_signals"] if "key" in m["terms"]] == ["paper.bbl"]
    assert r"\label{thm:main}" in row["evidence"][0]["statement"]


def test_qutrit_povm_response_moments_from_haar_simplex():
    import sympy as sp
    from mpmath import mp
    t = sp.Symbol("t", real=True)
    # For a rank-one effect the Haar marginal is Beta(1,2). Subtracting
    # the orthogonal diagonal entry cancels the common POVM normalization.
    q = sp.Rational(1, 3)
    ctx = mp.clone()
    ctx.dps = 60
    for name, lo, hi, weight, coefficient, expected in (
        ("isotropic", q, 1, t, 3, sp.Rational(8, 27)),
        ("Werner", 0, q, (1-t)/2, -6, sp.Rational(43, 108)),
    ):
        b = sp.integrate((3*t-1)*(1-t)*weight, (t, lo, hi))
        assert coefficient*b == expected
        # Independently integrate both populations of a uniformly random
        # complex qutrit on the two-dimensional probability simplex.
        endpoints = [ctx.mpf(str(sp.N(v, 65))) for v in (lo, hi)]
        def diagonal_difference(x):
            response = x if name == "isotropic" else (1-x)/2
            return ctx.quad(lambda y: 2*(x-y)*response, [0, 1-x])
        actual = coefficient*ctx.quad(diagonal_difference, endpoints)
        assert abs(actual-ctx.mpf(int(expected.p))/int(expected.q)) < ctx.mpf("1e-55")
