from fractions import Fraction
import json
from pathlib import Path

import pytest
import sympy as sp

from src.audit_npt_2611_34921 import certify, coefficients, direct_kernel, psd_minors


ROOT = Path(__file__).resolve().parents[1]


def test_all_four_published_conditions_and_replay():
    recomputed = certify((ROOT / "inputs/npt_v1_paper.tex").read_bytes())
    frozen = json.loads((ROOT / "results/npt_finite_certificate.json").read_bytes())
    assert recomputed["Q_hermitian"]
    assert recomputed["choi_contraction_equals_37_times_1448rho"]
    assert recomputed["eq_2d"] == {
        "shape": [4096, 64], "nonzeros": 0, "entries_covered": 262144, "equality_patterns": 203,
    }
    for name, expected_nullity in (("plus", 0), ("minus", 64), ("gamma", 0)):
        r = recomputed["psd"][name]
        assert (r["rank"], r["nullity"], r["negative"]) == (4096 - expected_nullity, expected_nullity, 0)
        assert [(b["size"], b["multiplicity"]) for b in r["blocks"]] == [
            (1, 56), (3, 336), (6, 280), (22, 8), (42, 28),
        ]
        assert sum(b["multiplicity"] * b["nullity"] for b in r["blocks"]) == expected_nullity
        lo, hi = map(Fraction, r["first_positive"]["unscaled_interval_closed_open"])
        assert 0 < lo < hi and hi - lo == Fraction(1, 10**6)
        for record in (r, frozen["psd"][name]):
            for b in record["blocks"]:
                # Precision, rounding and eigensystem choices can vary across installations.
                assert 0 <= float(b.pop("mp_eigen_residual_inf")) < 1e-52
    assert recomputed["psd"]["gamma"]["first_positive"]["rational_value_if_linear"] == "3/40"
    assert recomputed == frozen


def test_zero_pivot_requires_vanishing_residual_row():
    assert psd_minors(sp.Matrix([[1, 1, 0], [1, 1, 0], [0, 0, 2]])) == [1, 0, 2]
    with pytest.raises(ArithmeticError, match="Non-PSD"):
        psd_minors(sp.Matrix([[0, 1], [1, 0]]))
    with pytest.raises(ArithmeticError, match="Non-PSD"):
        psd_minors(sp.Matrix([[1, 2], [2, 1]]))


def test_one_unit_change_to_identity_coefficient_breaks_kernel():
    coeff = list(coefficients((ROOT / "inputs/npt_v1_paper.tex").read_bytes()))
    coeff[0] += 1
    with pytest.raises(ArithmeticError, match=r"residual -1 on \(0, 0, 0, 0, 0, 0\)"):
        direct_kernel(coeff)
