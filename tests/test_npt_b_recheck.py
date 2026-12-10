import json
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest
import sympy as sp

from scripts.npt_exact_projections import (
    coherent_code_search, coherent_search, coordinate_pt_search, ray_bank, reverse_block_search,
    state_entry, word_code,
)
from scripts.recheck_npt_b import activation, recurrence_certificate
from src.audit_npt_2611_34921 import state_spectra
from src.npt_copies import projector_values


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def saved():
    return json.loads((ROOT / "results/npt_b_evidence.json").read_bytes())


def test_source_pin_and_original_negative_witness(saved):
    assert saved["source_recheck"] == json.loads((ROOT/"inputs/npt_b_recheck.json").read_bytes())
    assert saved["source_recheck"]["history_versions"] == ["v1"]
    assert saved["finite"]["state"] == state_spectra()
    assert saved["finite"]["state"]["state_Bob_PT_numerator"] == {"-1": 1, "23": 63}
    assert saved["finite"]["state"]["cup_PT_numerator_quadratic_form"] == -8


@pytest.mark.parametrize("n", [2, 3])
def test_all_coordinate_filters_and_exact_minimizer(saved, n):
    rec = coordinate_pt_search(n)
    assert json.loads(json.dumps(rec)) == saved["full_alphabet_coordinate_PT"][n-2]
    assert rec["unordered_pairs"] == comb(8**n, 2)**2
    dist = rec["unordered_by_minimum_scaled"]
    assert sum(dist.values()) == rec["unordered_pairs"]
    assert dist[str(rec["minimum_scaled"])] * 4 == rec["minimizing_ordered_pairs"]
    assert all(sp.Matrix(4, 4, b["entries"]).charpoly().as_poly().eval(b["minimum_scaled"]) == 0
               for b in rec["blocks"])
    assert rec["distinct_compressions"] == {2:54, 3:189}[n]
    word0 = (0,)*n
    word1 = word0[:-1] + (1,)
    labels = list(product((word0, word1), repeat=2))
    small = sp.Matrix([[state_entry(x,y,True) for y in labels] for x in labels])
    v = sp.Matrix([1,0,0,1])
    assert small*v == rec["minimum_scaled"]*v
    assert rec["minimum_scaled"] == {2:340, 3:6800}[n]


@pytest.mark.parametrize("n", [2, 3])
def test_gaussian_integer_bank_and_independent_ambient_swap(saved, n):
    rec = coherent_code_search(n)
    assert json.loads(json.dumps(rec)) == saved["coherent_Eq4"][n-2]
    assert rec["equal"] == 34**2 and rec["strict"] + rec["equal"] == 34**4
    assert rec["violations"] == 0
    _, r, s = ray_bank()
    code_indices = [int("".join(map(str, w)), 2) for w in word_code(n)]
    frames = []
    for index in rec["both_settings_distinct_argmax"]:
        col = np.zeros((2**n, 1), dtype=complex)
        col[code_indices, 0] = r[index] + 1j*s[index]
        frames.append(col / np.linalg.norm(col))
    rho_ratio = projector_values(frames, 2, n)[-1]
    exact = Fraction(rec["both_settings_distinct_max_ratio_fourth"])
    with mp.workdps(80):
        assert abs(rho_ratio - mp.root(mp.mpf(exact.numerator)/exact.denominator, 4)) < 2e-14


def test_coherence_search_detects_entangled_positive_control():
    # One exact Bell projector violates (4) for orthogonal local coordinate rays.
    bell = np.array([1,0,0,1])
    identity = np.eye(2, dtype=np.int64)
    found = coherent_search(np.outer(bell,bell), ["0","1"], identity, 0*identity)
    assert found["violations"] == 2
    assert found["first_violation"] == {"indices":[0,1,0,1],"K4":1,"g4":0}


@pytest.mark.parametrize("n", [1,2,3])
def test_reverse_lemma_requires_anchored_sum(saved, n):
    rec = reverse_block_search(n)
    assert json.loads(json.dumps(rec)) == saved["directed_reverse_block"][n-1]
    assert rec["valid_tests"] == 324 and rec["violations"] == 0
    control = rec["dropped_sum_control"]
    unit = 55*110**(n-1)
    assert control["diagonal"] == [2*unit,2*unit]
    assert control["upper"] == [-3*unit,0]
    assert control["determinant"] == -5*unit**2
    assert control["ones_quadratic_form"] == -110**n


def test_activator_via_sector_weights_and_schmidt_two_witness(saved):
    a = activation()
    assert a == saved["activation"]
    q = sp.Rational
    # Bell contractions select rho's antisymmetric and symmetric eigenvalues.
    w_asym, w_sym = q(1,10)*q(26,1448), q(9,10)*q(20,1448)
    f = w_asym/(w_asym+w_sym)
    assert str((w_asym+w_sym)/64) == a["bell_filter_probability"]
    assert str(f) == a["normalized_isotropic_fidelity"] == "13/103"
    # Sector eigenvalues of sigma^Gamma computed by replacing F -> 8P and P -> F/8.
    counts = {}
    for p, m1 in ((0,63),(1,1)):
        for swap_sign, m2 in ((1,36),(-1,28)):
            eigenvalue = 8 * (1 + 8*p + (1-10*p)*swap_sign)
            counts[str(eigenvalue)] = counts.get(str(eigenvalue), 0) + m1*m2
    assert counts == a["sigma_pt_spectrum_scaled"] and sum(counts.values()) == 4096
    assert str((1-8*f)/56) == a["normalized_output_pt_expectation"] == "-1/5768"
    assert q(a["two_qubit_conditional_Bell_fidelity"]) == q(121,241) > q(1,2)


def test_recurrence_via_literal_bilateral_cnot(saved):
    f = sp.Symbol("F")
    bell = sp.Matrix([1,0,0,1])
    singlet = bell*bell.T/2
    iso = f*singlet + (1-f)/3*(sp.eye(4)-singlet)
    state = sp.kronecker_product(iso, iso)
    # Source and target pairs ordered (a,b,c,d). Bilateral CNOT changes c,d.
    ids = [8*a+4*b+2*(c^a)+(d^b) for a,b,c,d in product(range(2),repeat=4)]
    kept = sp.zeros(4)
    for outcome in (0,3):
        sub = [ids[4*i+outcome] for i in range(4)]
        kept += state.extract(sub,sub)
    parsed = recurrence_certificate()
    assert parsed == saved["two_qubit_recurrence"]
    prob = kept.trace()
    good = (singlet*kept).trace()
    assert sp.simplify(prob-sp.sympify(parsed["acceptance"])) == 0
    assert sp.simplify(good-f*prob - (1-f)*(2*f-1)*(4*f-1)/9) == 0
    assert sp.simplify(good.subs(f, 1) / prob.subs(f, 1)) == 1
