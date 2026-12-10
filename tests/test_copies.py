from fractions import Fraction
from itertools import product

import mpmath as mp
import numpy as np
import pytest
import sympy as sp

from src.npt_copies import (apply_werner, copy_lower_bound, paired_frames,
                            projected_pt_value, projector_values)


def dense_word_operator(m, n, transpose_b=False):
    """Independent entrywise original Werner formula in grouped basis."""
    words = list(product(range(m), repeat=2*n))
    entries = []
    for row in words:
        line = []
        for col in words:
            factors = []
            for i in range(n):
                a, b = row[i], row[n+i]
                c, d = col[i], col[n+i]
                if transpose_b:
                    b, d = d, b
                factors.append(23*int(a == c and b == d) - 3*int(a == d and b == c))
            line.append(np.prod(factors))
        entries.append(line)
    return np.array(entries) / 23**n


@pytest.mark.parametrize("n", [1, 2, 3])
def test_swap_expansion_and_pt_contraction(n):
    m = 2
    rng = np.random.default_rng(n)
    raw = rng.normal(size=(m**(2*n), 2)) + 1j * rng.normal(size=(m**(2*n), 2))
    dense = dense_word_operator(m, n)
    assert np.max(np.abs(apply_werner(raw, m, n) - dense @ raw)) < 4e-15
    x = raw[:, 0].reshape(m**n, -1)
    pt = dense_word_operator(m, n, True)
    exact_route = np.vdot(x.ravel(), pt @ x.ravel())
    assert abs(projected_pt_value(x, m, n)-exact_route) < 8e-14
    assert np.isclose(np.trace(pt), np.trace(dense), atol=1e-12)


def test_lower_bounds_and_precision():
    t = sp.symbols("t")
    for n in (1, 2, 3, 4):
        value = (1 - ((1+t)**n - (1-t)**n)).subs(t, sp.Rational(3, 23))
        assert copy_lower_bound(n) == Fraction(value)
    assert copy_lower_bound(2) == Fraction(11, 23)
    assert copy_lower_bound(3) > 0 > copy_lower_bound(4)
    with mp.workdps(80):
        # Equal local coordinate projectors on the same word saturate (4).
        p = (1-mp.mpf(3)/23)**3
        assert abs(p / mp.root(p**4, 4) - 1) < mp.mpf("1e-79")
        g = (1+mp.sqrt(2))/4
        s = (1+1/mp.sqrt(2))/2
        assert abs((s+mp.sqrt(s*(1-s)))/2 - g) < mp.mpf("1e-79")


def test_projector_trace_norm_in_ambient_basis():
    rng = np.random.default_rng(403)
    a, c = paired_frames(rng, 4, 2, 0.7)
    b, d = paired_frames(rng, 4, 2, 0.3)
    k, p, ratio = projector_values((a, c, b, d), 2, 2)
    r = dense_word_operator(2, 2)
    projectors = [np.kron(x @ x.conj().T, y @ y.conj().T)
                  for x in (a, c) for y in (b, d)]
    ambient_k = np.linalg.svd(projectors[0] @ r @ projectors[-1], compute_uv=False).sum()
    assert abs(ambient_k - k) < 1e-13
    assert np.max(np.abs([np.trace(q @ r)-s for q, s in zip(projectors, p)])) < 1e-13
    assert 0 < ratio < 1
    assert abs(projector_values((a, a, b, b), 2, 2)[-1] - 1) < 2e-15


@pytest.mark.parametrize("n", [2,3])
def test_nontrivial_repetition_code_projectors_at_85_digits(n):
    # Exact compression onto words 00...0, 11...1, taken separately by each
    # party. Every original matrix entry on these four words is an nth power.
    a = [sp.Matrix([3,4])/5, sp.Matrix([5,12])/13]
    b = [sp.Matrix([7,24])/25, sp.Matrix([8,-15])/17]
    local = sp.eye(4)*23 - 3*sp.Matrix([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]])
    r = local.applyfunc(lambda x: (x/23)**n)
    columns = [sp.kronecker_product(x,y) for x in a for y in b]
    p = [(v.T*r*v)[0] for v in columns]
    cross = abs((columns[0].T*r*columns[3])[0])
    assert 0 < cross**4 < sp.prod(p)
    with mp.workdps(85):
        exact_ratio = mp.mpf(str((cross/sp.root(sp.prod(p),4)).evalf(85)))
        numerical = []
        for v in a+b:
            embed = np.zeros((2**n,1))
            embed[[0,-1],0] = list(map(float,v))
            numerical.append(embed)
        assert abs(projector_values(numerical,2,n)[-1] - exact_ratio) < mp.mpf("2e-15")
