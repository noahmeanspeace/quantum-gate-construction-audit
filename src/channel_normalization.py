"""Trace-preserving representatives of the frozen ten-dimensional PPT pair."""

from itertools import product

import numpy as np
import sympy as sp
from mpmath import mp

from .audit_ppt2_fam272 import choi, direct_maps, embeddings, integer_pair


def trace_effects(blocks):
    """D = Phi2*(I) on its six-dimensional support, and W Phi1*(D) W.
    
    W contains the norms of the unnormalised symmetric basis columns.
    Coordinates of raw[a,b] are 2 W[a,a] W[b,b] times S(E_ab).
    """
    symmetric, exterior, hodge = embeddings()
    weights = np.diag(symmetric.T @ symmetric).tolist()
    columns = [[divmod(int(k), 4) for k in np.flatnonzero(column)]
               for column in symmetric.T]
    blocks = blocks.astype(object)
    gram = {(p, q): blocks[p].T @ blocks[q] for p, q in product(range(4), repeat=2)}
    raw = {}
    for a, left in enumerate(columns):
        for b, right in enumerate(columns):
            entries = sum(np.kron(gram[p, q], gram[r, s])
                          for (p, r), (q, s) in product(left, right))
            raw[a, b] = sp.Matrix(exterior.T @ entries @ exterior)

    star = sp.Matrix(hodge)
    mid = sum((star * raw[a, a].T * star.T / (2 * weight)
               for a, weight in enumerate(weights)), sp.zeros(6))
    pullback = sp.Matrix(10, 10, lambda a, b: (raw[a, b] * mid).trace() / 2)
    return mid, pullback, weights


def exact_pivots(matrix):
    """Return positive pivots and verify the rational LDL decomposition."""
    if matrix != matrix.T:
        raise ValueError("effect is not symmetric")
    lower, diagonal = matrix.LDLdecomposition(hermitian=False)
    pivots = list(diagonal.diagonal())
    if any(pivot <= 0 for pivot in pivots) or lower * diagonal * lower.T != matrix:
        raise ValueError("positive-definite factorization failed")
    return [str(pivot) for pivot in pivots]


def make_filtered_units(units, input_factor, output_factor):
    """Return X -> B Phi(A X A*) B* on every complex matrix unit."""
    return np.einsum("ia,jb,ijuv,ku,lv->abkl", input_factor,
                     input_factor.conj(), units, output_factor,
                     output_factor.conj(), optimize=True)


def channel_diagnostics(blocks):
    """Independent numerical construction from normalized tensor Gram maps."""
    a, b = direct_maps(blocks)
    mid = np.trace(b, axis1=2, axis2=3).T[:6, :6]
    pullback = np.einsum("abij,ji->ba", a[:, :, :6, :6], mid)
    g = np.linalg.cholesky(mid).conj().T
    l = np.linalg.cholesky(pullback).conj().T
    first = np.zeros_like(a)
    first[:, :, :6, :6] = make_filtered_units(a[:, :, :6, :6], np.linalg.inv(l), g)
    second = np.zeros_like(b)
    second[:6, :6] = make_filtered_units(b[:6, :6], np.linalg.inv(g), np.eye(10))
    for k in range(6, 10):
        second[k, k, 0, 0] = 1
    composite = np.einsum("abij,ijuv->abuv", first, second, optimize=True)
    # Undo the input filter locally and compare to a different (integer Kraus) route.
    recovered = choi(make_filtered_units(composite, l, np.eye(10)))
    _, expected, _ = integer_pair(blocks)
    return {
        "tp_max_abs": [float(np.max(np.abs(np.trace(phi, axis1=2, axis2=3) - np.eye(10))))
                       for phi in (first, second)],
        "min_choi_eigenvalue": [float(np.linalg.eigvalsh(choi(phi))[0]) for phi in (first, second)],
        "min_output_pt_eigenvalue": [float(np.linalg.eigvalsh(choi(phi.swapaxes(2, 3)))[0])
                                     for phi in (first, second)],
        "relative_recovered_choi_residual": float(np.linalg.norm(recovered - expected)
                                                  / np.linalg.norm(expected)),
    }


def filter_precision(mid, pullback, weights, digits=85):
    context = mp.clone()
    context.dps = digits

    def convert(matrix):
        return context.matrix([[context.mpf(int(value.p)) / int(value.q)
                                for value in row] for row in matrix.tolist()])

    w_inverse = context.diag([1 / context.sqrt(w) for w in weights])
    residuals = []
    for effect in [convert(mid), w_inverse * convert(pullback) * w_inverse]:
        factor = context.cholesky(effect).H
        inverse = factor ** -1
        residuals.append(context.nstr(context.norm(inverse.H * effect * inverse
                                                   - context.eye(effect.rows)), 14))
    return residuals


def normalization_certificate(blocks):
    mid, pullback, weights = trace_effects(blocks)
    return {
        "scope": "Independent filtered pair on M10; original equation (6.5) unchanged.",
        "D_support": [0, 1, 2, 3, 4, 5],
        "sym_basis_squared_norms": weights,
        "D_block": [[str(x) for x in row] for row in mid.tolist()],
        "W_HW": [[str(x) for x in row] for row in pullback.tolist()],
        "D_exact_ldl_pivots": exact_pivots(mid),
        "W_HW_exact_ldl_pivots": exact_pivots(pullback),
        "trace_H": str(sum(pullback[i, i] / w for i, w in enumerate(weights))),
        "identity_residuals_85_digits": filter_precision(mid, pullback, weights),
        "all_unit_checks_float64": channel_diagnostics(blocks),
    }

