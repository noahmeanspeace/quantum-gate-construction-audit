"""Compare independent saved certificates at their physical interfaces."""
import json
import hashlib
from pathlib import Path


def result(name):
    return json.loads((Path(__file__).resolve().parents[1] / "results" / name).read_bytes())


def test_both_npt_certificates_refer_to_same_q_and_inertias():
    blocks = result("npt_finite_certificate.json")
    diagrams = result("npt_diagram.json")
    assert blocks["tex_sha256"] == diagrams["source_tex_sha256"]
    assert blocks["m_pi_lexicographic"] == diagrams["m"]
    assert blocks["integer_scale"] == diagrams["integer_scale"] == 40
    for key, op in [("plus","J_plus_Q"), ("minus","J_minus_Q"), ("gamma","Q_Gamma_in")]:
        b = blocks["psd"][key]
        d = diagrams["operators"][op]["inertia"]
        assert (b["rank"], b["nullity"], b["negative"]) == (d["positive"], d["zero"], d["negative"])
        assert sum(d.values()) == 4096
    assert blocks["eq_2d"]["nonzeros"] == 0 and diagrams["eq_2d"]["residual_zero"]


def test_both_quotient_constructions_give_same_polynomial():
    pair = result("ppt2_family272.json")
    independent = result("ppt2_pencil.json")
    data = pair["d10_geometry_exact"]
    assert data["monic_f_descending"] == independent["characteristic_polynomial_monic_descending"]
    for key, prime in data["prime_data"].items():
        assert prime["factor_degrees"] == independent["specializations"][key]["factor_degrees"]
    assert data["all_100_kernel_components_zero_in_field"]
    assert pair["d10_pair"]["phi1_trace_on_E00"] == "7776"
    assert pair["d10_pair"]["phi2_trace_on_E99"] == "0"
    assert pair["key_rate"]["uniform_bit_unhalved_norm_gap"] == "1/5"


def test_catalog_pdf_page_counts_against_independent_traversal():
    catalog = result("collision_inventory.json")
    coverage = result("catalog_page_coverage.json")
    page_counts = {}
    for row in catalog["manuscripts"]:
        for pdf in row["primary_pdfs"]:
            assert page_counts.setdefault(pdf["blob"],pdf["pages"]) == pdf["pages"]
        if row["withdrawal_only"]:
            assert not row["fulltext"]
    assert sum(page_counts.values()) == coverage["primary_pages"]
    assert len(page_counts) == coverage["unique_primary_pdfs"]
    assert coverage["pages_without_text"] == 0


def test_historical_status_is_tied_to_same_frozen_target_blobs():
    root = Path(__file__).resolve().parents[1]
    historical = result("historical_comparator.json")
    assert historical["unread"] == 0
    for r in historical["entries"]:
        contents = (root/"inputs/family272/lean"/r["path"]).read_bytes()
        prefix = b"blob " + str(len(contents)).encode()+b"\0"
        assert hashlib.sha1(prefix+contents).hexdigest() == r["november_blob"]
        if not r["same"]:
            assert r["path"] in {"lake-manifest.json","lakefile.lean"}
            old = (root/"inputs/historical_comparator/october"/r["path"]).read_bytes()
            assert hashlib.sha1(b"blob "+str(len(old)).encode()+b"\0"+old).hexdigest() == r["october_blob"]
    for target, record in historical["logs"].items():
        log = (root/"inputs/historical_comparator"/("DimensionTen"+target+".log")).read_bytes()
        assert hashlib.sha256(log).hexdigest() == record["sha256"]
        assert b"Lean default kernel accepts the solution" in log
