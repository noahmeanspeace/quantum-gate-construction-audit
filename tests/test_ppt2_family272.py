import ast
import json
from math import comb
import re

import numpy as np
import pytest
import sympy as sp

from scripts.sync_ppt2_audit import BASE, ROOT, audit
from src.audit_ppt2_fam272 import direct_maps, embeddings, paper_blocks


@pytest.fixture(scope="module")
def report():
    return audit()


def test_independent_exact_certificate_and_rational_parametrization(report):
    geometry = report["d10_geometry_exact"]
    assert geometry["low_monomials_basis"] and geometry["all_minors_zero_in_field"]
    assert geometry["all_100_kernel_components_zero_in_field"]
    recorded = (BASE / "preprint/verification/certificate-output.txt").read_text().splitlines()
    for i, (p, expected) in enumerate([(41, [20]), (131, [1, 2, 17]), (139, [1, 19])]):
        data = geometry["prime_data"][p]
        assert [p, data["det_H"]] == [int(x) for x in recorded[3*i].split()]
        assert data["squarefree"] and data["factor_degrees"] == expected
        assert data["coefficients"] == ast.literal_eval(recorded[3*i+1])
        assert [sum(d for d in expected if k % d == 0) for k in range(1, 21)] == ast.literal_eval(recorded[3*i+2])
    assert len(geometry["monic_f_descending"]) == 21
    assert len(geometry["t2_t3_in_t1_descending"]) == 2
    assert all(r["match_after_crlf_to_lf"] for r in report["attachment_replay"].values())
    assert len(report["attachment_replay"]) == 3


def test_numerical_geometry_independent_of_group_deduction(report):
    geometry = report["d10_geometry_numeric"]
    assert len(geometry["points_x0_one_re_im"]) == 20
    assert geometry["n_ten_subsets"] == comb(20, 10)
    assert 0 < geometry["min_abs_row_normalized_det_float64"] < 1e-8
    assert float(geometry["max_relative_pencil_minor"]) < 1e-60


def test_d10_tensor_maps_and_counterexamples_to_trace_preservation(report):
    p = report["d10_pair"]
    assert p["all_gram_blocks_symmetric"] and p["raw_S_in_out_symmetric"]
    assert p["full_rank_input_gram"] == (36*np.eye(4, dtype=int)).tolist()
    assert int(p["choi_entry_00"]) == 6*36**4
    assert int(p["choi_trace"]) == 130208350782
    assert p["independent_choi_relative_frobenius"] < 1e-13
    blocks = paper_blocks((BASE / "preprint/build/source/sections/certificate.tex").read_text(encoding="utf8"))
    lean = (BASE / "lean/ComparatorChallenges/DimensionTenPair.lean").read_text(encoding="utf8")
    literal = lean.split("ℤ :=", 1)[1].split("def blocks ", 1)[0].replace("!", "").strip()
    assert np.array_equal(np.array(ast.literal_eval(literal)), blocks)
    a, b = direct_maps(blocks)
    assert a[0, 0].trace() == pytest.approx(7776)
    assert np.count_nonzero(b[9, 9]) == 0
    for units in (a, b):
        assert np.max(np.abs(units-units.swapaxes(2, 3))) < 1e-9
    sym, wedge, hodge = embeddings()
    assert not np.any(wedge.T @ sym)
    assert np.array_equal(hodge @ hodge.T, np.eye(6))


def test_d21_channel_and_absorbing_flag(report):
    c = report["d21_channel"]
    assert report["d10_pair"]["effect_traces"] == ["1485979"]*2
    assert report["d10_pair"]["coefficient"] == "1/1485980"
    assert c["coefficients"] == pytest.approx([1/1485980]*2, rel=1e-13, abs=0)
    assert min(c["min_defect_eigenvalues"]) > 0.4
    assert c["trace_preservation_max_abs"] < 1e-14
    assert min(c["choi_min_eigenvalue"], c["partial_transpose_min_eigenvalue"]) > -1e-13
    assert c["scaled_corner_relative_frobenius"] < 1e-13
    assert (c["square_flag_entry"], c["square_flag_off_diagonal_norm"]) == (1, 0)


def test_bit_gap_endpoint_and_formal_model_distinction(report):
    tenth = sp.Rational(1, 10)
    assert sp.sqrt(tenth*(1-tenth)) + tenth == (1-2*tenth)/2
    assert (ROOT / report["key_rate"]["independent_analysis"]).is_file()
    formal = report["formal"]
    assert formal["key_theorem_selected"] is False
    assert "Z ≠ 0" in formal["selected"]["Pair"]["matching_declaration_text"]
    assert "¬ EntanglementBreaking" in formal["selected"]["Pair"]["matching_declaration_text"]
    assert "TracePreserving Θ" in formal["selected"]["Channel"]["matching_declaration_text"]
    source = (BASE / "lean/OAI/InformationTheory/DimensionTen/StateKey.lean").read_text(encoding="utf8")
    assert re.search(r"theorem main_state :.*?distillableSecretKey.*?= 0", source, re.S)
    persisted = json.loads((ROOT / "results/ppt2_family272.json").read_text(encoding="utf8"))
    assert persisted["d10_geometry_exact"] == json.loads(json.dumps(report["d10_geometry_exact"]))
    assert persisted["formal"] == formal


def test_exact_channel_and_kernel_dimension(report):
    channel = report["d21_exact"]
    assert channel["moving_effect_traces"] == report["d10_pair"]["effect_traces"]
    assert channel["integer_mac_upper_bound"] < 2**63
    assert channel["tp_max_integer_residual"] == channel["pt_max_integer_residual"] == 0
    assert channel["flag_effects_symmetric"] and channel["choi_hermitian_max_integer_residual"] == 0
    assert channel["square_corner_max_integer_residual"] == channel["flag_cross_nonzeros"] == 0
    assert channel["flag_square_numerator"] == channel["square_denominator"] > 0
    for minors in channel["flag_scaled_leading_minors"]:
        assert len(minors) == 10 and all(sp.Integer(v) > 0 for v in minors)
    minor = report["d10_pair"]["rank_minor"]
    assert len(minor["rows"]) == len(minor["columns"]) == minor["rank_lower_bound"] == 80
    assert (minor["prime"], minor["det_mod_prime"]) == (41, 23)
    assert report["d10_geometry_exact"]["kernel_vectors_independent"]


def test_four_effects_on_actual_state_against_its_purification(report):
    key = report["key_rate"]
    exact, eve = key["state_probe_exact"], key["state_probe_purification"]
    p00, p01, p10, p11 = map(sp.Rational, exact["probabilities_00_01_10_11"])
    norm_sq = sp.Rational(exact["coherence_norm_squared"])
    assert sum((p00, p01, p10, p11)) == 1
    assert exact["trace"] == report["d10_pair"]["choi_trace"]
    # This one positive summand already dominates the squared corner norm.
    assert 0 < norm_sq < p10*p11
    assert max(abs(float(p)-v) for p, v in zip([p00,p01,p10,p11], eve["probabilities"])) < 1e-14
    assert abs(float(norm_sq) - eve["root_fidelity_squared"]) < 1e-15
    assert eve["purification_reconstruction_residual"] < 1e-14
    assert key["endpoint_fidelity"] == "2/5"
    assert key["uniform_bit_unhalved_norm_gap"] == "1/5"
