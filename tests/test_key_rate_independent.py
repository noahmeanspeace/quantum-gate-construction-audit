import pytest
import sympy as sp

from src.audit_key_rate import finite_probe


def test_scalar_obstruction_exact_with_both_possible_roots():
    e = sp.symbols("e", real=True)
    crossing = (1 - 4 * e) ** 2 - 4 * e * (1 - e)
    assert sp.factor(crossing) == (2*e - 1) * (10*e - 1)
    g = sp.sqrt(e * (1 - e)) + e
    for value, upper, gap in [(0, 0, 1), (sp.Rational(1, 10), sp.Rational(2, 5), sp.Rational(1, 5))]:
        assert g.subs(e, value) == upper
        assert max(2 * value, 1 - 2 * upper) == gap
    assert (1 - 4*e).subs(e, sp.Rational(1, 2)) < 0  # extraneous from squaring


def test_choi_transfer_on_complex_rectangular_kraus_matrices():
    a = sp.Matrix([[1, sp.I], [-1, 2], [sp.I, 0]])
    b = sp.Matrix([[2, 1, -sp.I], [1, sp.I, 3]])
    def omega(n):
        return sp.eye(n).reshape(n*n, 1)
    direct = sp.kronecker_product(sp.eye(2), b*a) * omega(2)
    transferred = sp.kronecker_product(a.T, b) * omega(3)
    assert transferred == direct
    assert sp.expand(direct.dot(direct.conjugate()) - (b*a).norm()**2) == 0
    assert sp.kronecker_product(a.H, b) * omega(3) != direct


def test_traceless_private_shield_block_still_has_half_trace_norm():
    sigma = sp.eye(2)/2
    twist = sp.diag(1, -1)
    block = sigma * twist.H / 2
    assert block.trace() == 0
    assert sum(block.singular_values()) == sp.Rational(1, 2)
    # Both normalized Eve branches have identical density, even for this twist.
    chi = sp.eye(2) / sp.sqrt(2)
    assert (twist * chi).T * (twist * chi).conjugate() == chi.T * chi.conjugate()


def test_public_coin_retained_erased_and_singular_ideal_comparison():
    half = sp.Rational(1, 2)
    # Rows are transcripts. Columns are equal-bit branches. Both unequal branches vanish.
    actual = sp.Matrix([[half, 0], [0, half], [0, 0]])
    odds = sp.symbols("odds", nonnegative=True)
    for u in (odds/(1+odds), sp.Integer(1)):
        ideal = sp.Matrix([u, 1-u, 0]) * sp.Matrix([[half, half]])
        difference = (actual - ideal).applyfunc(sp.factor)
        assert sp.simplify(sum(abs(x) for x in difference)) == 1
        assert (sp.ones(1, 3) * difference).applyfunc(sp.simplify) == sp.zeros(1, 2)
    ideal_on_third_transcript = sp.Matrix([[0, 0], [0, 0], [half, half]])
    assert sum(abs(x) for x in actual - ideal_on_third_transcript) == 2


def test_noncommuting_pullbacks_normalize_on_singular_support():
    a0 = sp.Matrix([[2, sp.I, 0], [-sp.I, 1, 0], [0, 0, 0]])
    a1 = sp.diag(4, 3, 0) - a0
    for effect in (a0, a1):
        assert effect.is_positive_semidefinite
    assert a0*a1 != a1*a0
    s = sp.diag(sp.Rational(1, 2), 1/sp.sqrt(3), 1)
    b0, b1 = s.H*a0*s, s.H*a1*s
    assert b0 + b1 == sp.diag(1, 1, 0)
    assert b0*b1 == b1*b0
    assert s.det() != 0


def test_bell_state_falsifies_four_effect_bound_without_representation():
    zero = sp.diag(1, 0)
    one = sp.diag(0, 1)
    ket = sp.Matrix([1, 0, 0, 1])/sp.sqrt(2)
    state = ket * ket.H
    weights = [(sp.kronecker_product(a, b)*state).trace() for a in (zero, one) for b in (zero, one)]
    block = sp.kronecker_product(zero, zero)*state*sp.kronecker_product(one, one)
    assert weights == [sp.Rational(1, 2), 0, 0, sp.Rational(1, 2)]
    assert sum(block.singular_values()) == sp.Rational(1, 2)


@pytest.mark.parametrize("copies", [1, 2])
def test_root_fidelity_and_shield_svd_follow_independent_routes(copies):
    report = finite_probe(copies)
    for name in ("mass_residual", "branch_probability_residual", "privacy_identity_residual"):
        assert report[name] < 10**-35
    assert report["shield_trace_norm"] > 0
    assert report["four_effect_slack"] >= 0
    assert report["lower_fidelity_slack"] >= 0
    error = report["ccq_unhalved_error_to_actual_eve_marginal"]
    assert 2 * report["mismatch_probability"] <= error + 10**-35
    assert error >= sp.Rational(1, 5)
