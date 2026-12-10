"""Finite-copy tests of the Werner state in arXiv:2611.34921v1.

The grouped basis has Alice's n digits first.  Compression to m letters
per copy leaves the coefficients 23, 3 and 1448 of the d=8 state intact.
"""
from fractions import Fraction
from itertools import combinations
from math import comb

import numpy as np


def copy_lower_bound(n, rank=2):
    """Lower bound for (1448/23)^n times the PT expectation on a unit vector."""
    if n < 1 or rank < 1:
        raise ValueError("positive copy number and Schmidt rank required")
    t = Fraction(3, 23)
    return 1 - rank * sum(comb(n, k) * t**k for k in range(1, n+1, 2))


def apply_werner(columns, letters, n):
    """Apply (I - 3F/23)^tensor n to columns, without forming a dense state."""
    if not 1 <= letters <= 8 or n < 1:
        raise ValueError("invalid compression")
    data = np.asarray(columns).reshape((letters,) * (2*n) + (-1,))
    result = data.copy().astype(np.result_type(data, float))
    for k in range(1, n+1):
        factor = (-3 / 23) ** k
        for subset in combinations(range(n), k):
            order = list(range(data.ndim))
            for s in subset:
                order[s], order[n+s] = order[n+s], order[s]
            result += factor * data.transpose(order)
    return result.reshape(columns.shape)


def projector_values(frames, letters, n):
    """Eq. (4) projected trace norm K, four populations, K/geometric mean."""
    a0, a1, b0, b1 = frames
    bases = [np.kron(a, b) for a in (a0, a1) for b in (b0, b1)]
    transformed = [apply_werner(x, letters, n) for x in bases]
    populations = [float(np.vdot(x, y).real) for x, y in zip(bases, transformed)]
    corner = bases[0].conj().T @ transformed[-1]
    coherence = float(np.linalg.svd(corner, compute_uv=False).sum())
    scale = float(np.exp(np.mean(np.log(populations))))
    return coherence, populations, coherence / scale


def projected_pt_value(matrix, letters, n):
    """Unnormalized PT quadratic form via partial traces of Schmidt matrix."""
    x = np.asarray(matrix).reshape((letters,) * (2*n))
    labels = np.arange(2*n)
    result = 0.0
    for k in range(n+1):
        for subset in combinations(range(n), k):
            repeated = labels.copy()
            for site in subset:
                repeated[n+site] = repeated[site]
            contracted = np.einsum(x, repeated.tolist())
            result += (-3 / 23)**k * float(np.vdot(contracted, contracted).real)
    return result


def paired_frames(rng, dim, rank, theta):
    """Correlated local subspaces with all principal angles equal to theta."""
    raw = rng.normal(size=(dim, 2*rank)) + 1j*rng.normal(size=(dim, 2*rank))
    q, _ = np.linalg.qr(raw)
    a, orthogonal = q[:, :rank], q[:, rank:]
    return a, np.cos(theta)*a + np.sin(theta)*orthogonal
