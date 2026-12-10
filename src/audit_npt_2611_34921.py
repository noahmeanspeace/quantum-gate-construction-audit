"""Offline finite certificate for arXiv:2611.34921v1, Lemma 3 and Appendix A."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
import json
import re
from tempfile import NamedTemporaryFile

import mpmath
import numpy as np
from scipy import sparse
import sympy as sp


D = 8
SCALE = 40
PERMS = tuple(permutations(range(4)))
TEX_HASH = "56efbdf9de4cb86b331243630b83c9e5adbf1a107b39ceafea4f5dbbf6da7d35"


def coefficients(tex):
    if sha256(tex).hexdigest() != TEX_HASH:
        raise ValueError("Expected the frozen v1 paper.tex")
    text = tex.decode().split(r"In this order, the coefficients $m_\pi$ are")[1]
    numbers = tuple(map(int, re.findall(r"-?\d+", text.split(r"\end{aligned}")[0])))
    if len(numbers) != len(PERMS):
        raise ValueError("Expected one integer per four-system permutation")
    return numbers


def flatten(labels):
    return np.ravel_multi_index(labels.T, (D,) * 4)


def partial_transpose(matrix, legs):
    coo = matrix.tocoo()
    rows = np.array(np.unravel_index(coo.row, (D,) * 4))
    cols = np.array(np.unravel_index(coo.col, (D,) * 4))
    rows[legs], cols[legs] = cols[legs].copy(), rows[legs].copy()
    return sparse.csr_matrix((coo.data, (flatten(rows.T), flatten(cols.T))), shape=coo.shape)


def full_matrices(labels, coeff):
    """Route 1. Permutation actions and tensor-product Choi construction."""
    ident = sparse.eye(D**2, dtype=np.int64, format="csr")
    pair = np.arange(D**2).reshape(D, D)
    swap = ident[pair.T.ravel()]
    u = sparse.csr_matrix(np.eye(D, dtype=np.int64).reshape(-1, 1))
    grouped = sparse.kron(5 * ident - 3 * swap, 18 * ident + 37 * (u @ u.T), format="csr")
    order = flatten(labels[:, [0, 2, 1, 3]])
    j40 = SCALE * grouped[order][:, order]

    cols = np.arange(D**4)
    total = sparse.csr_matrix(j40.shape, dtype=np.int64)
    for perm, weight in zip(PERMS, coeff, strict=True):
        rows = flatten(labels[:, perm])
        total += sparse.csr_matrix((np.full(len(cols), weight, np.int64), (rows, cols)),
                                   shape=j40.shape)
    q40 = partial_transpose(total, [1])
    if (q40 - q40.T).nnz:
        raise ArithmeticError("Q is not Hermitian")
    matrices = dict(plus=j40 + q40, minus=j40 - q40, gamma=partial_transpose(q40, [0, 1]))
    injection = sparse.kron(u, ident, format="csr")
    state_numerator = 23 * ident - 3 * swap
    if ((injection.T @ j40 @ injection) - SCALE * 37 * state_numerator).nnz:
        raise ArithmeticError("Choi contraction does not reproduce the stated Werner state")
    if state_numerator.diagonal().sum() != 1448:
        raise ArithmeticError("State normalization differs")
    residual = matrices["minus"] @ injection
    residual.eliminate_zeros()
    if residual.nnz:
        raise ArithmeticError(f"Nonzero kernel residual at {residual.nonzero()[0][0]}")
    return matrices, {"shape": list(residual.shape), "nonzeros": residual.nnz}


def j_entry(row, col):
    """Route 2. Apply L and M to the two input matrix units."""
    i, j, k, l = row
    a, b, c, e = col
    left = 5 * (i == a and k == c) - 3 * (k == a and c == i)
    right = 18 * (j == b and l == e) + 37 * (l == j and e == b)
    return left * right


def state_spectra():
    """Original two legs. Report integer spectra before the density normalization."""
    identity = sp.eye(D**2)
    swap = sp.zeros(D**2)
    bob_transpose = sp.zeros(D**2)
    for a, b in product(range(D), repeat=2):
        swap[a*D+b, b*D+a] = 1
        bob_transpose[a*D+a, b*D+b] = 1
    state = 23*identity - 3*swap
    transposed = 23*identity - 3*bob_transpose
    cup = sp.eye(D).reshape(D**2, 1)
    if state.trace() != 1448 or transposed*cup != -cup:
        raise ArithmeticError("Original Werner trace or Bob transpose differs")
    return {
        "denominator": int(state.trace()),
        "state_numerator": {str(k): int(v) for k, v in state.eigenvals().items()},
        "state_Bob_PT_numerator": {str(k): int(v) for k, v in transposed.eigenvals().items()},
        "cup_norm_squared": int(cup.dot(cup)),
        "cup_PT_numerator_quadratic_form": int(cup.dot(transposed*cup)),
    }


def q_entry(row, col, coeff, transposed_leg):
    """40Q uses leg 1 (zero-based). The two input transposes leave only leg 0."""
    r, c = list(row), list(col)
    r[transposed_leg], c[transposed_leg] = c[transposed_leg], r[transposed_leg]
    return sum(w for p, w in zip(PERMS, coeff, strict=True)
               if r[0] == c[p[0]] and r[1] == c[p[1]]
               and r[2] == c[p[2]] and r[3] == c[p[3]])


def direct_entry(row, col, coeff, kind):
    if kind == "gamma":
        return q_entry(row, col, coeff, 0)
    if kind not in ("plus", "minus"):
        raise ValueError(f"Unknown Choi condition: {kind}")
    q = q_entry(row, col, coeff, 1)
    return SCALE * j_entry(row, col) + (q if kind == "plus" else -q)


def direct_kernel(coeff):
    """Restricted-growth strings enumerate orbits of six external indices."""
    patterns = [()]
    for _ in range(6):
        patterns = [p + (a,) for p in patterns for a in range(max(p, default=-1) + 2)]
    covered = 0
    for pattern in patterns:
        row, (k, l) = pattern[:4], pattern[4:]
        value = sum(direct_entry(row, (s, s, k, l), coeff, "minus") for s in range(D))
        if value:
            raise ArithmeticError(f"40(J-Q) kernel residual {value} on {pattern}")
        covered += int(sp.FallingFactorial(D, len(set(pattern))))
    if covered != D**6:
        raise ArithmeticError("Kernel orbit coverage mismatch")
    return {"equality_patterns": len(patterns), "entries_covered": covered}


def phase_blocks(labels, matrix, positive_leg):
    """Partition all labels and compare every block after simultaneous relabeling."""
    groups = defaultdict(list)
    for idx, row in enumerate(labels):
        weight = -np.bincount(row, minlength=D)
        weight[row[positive_leg]] += 2
        groups[tuple(weight)].append(idx)
    group_id = np.empty(len(labels), dtype=int)
    reps = {}
    counts = Counter()
    for group, (weight, indices) in enumerate(groups.items()):
        group_id[indices] = group
        rename = np.argsort(np.argsort(weight, kind="stable"))
        renamed = rename[labels[indices]]
        order = np.argsort(flatten(renamed))
        ids = np.asarray(indices)[order]
        basis = renamed[order].tolist()
        block = matrix[ids][:, ids].toarray()
        n = len(ids)
        counts[n] += 1
        if n in reps:
            first_basis, first_block = reps[n]
            if basis != first_basis or not np.array_equal(first_block, block):
                raise ArithmeticError("Relabeled blocks differ")
        else:
            reps[n] = (basis, block)
    r, c = matrix.nonzero()
    if np.any(group_id[r] != group_id[c]):
        raise ArithmeticError("Nonzero matrix entry between two phase blocks")
    return reps, counts


def psd_minors(matrix):
    """Bareiss symmetric elimination. A zero pivot must have a zero residual row."""
    if matrix != matrix.T:
        raise ArithmeticError("Expected real symmetric block")
    cur = matrix.tolist()
    previous = 1
    minors = []
    while cur:
        pivot = cur[0][0]
        if pivot < 0 or (pivot == 0 and any(cur[0])):
            raise ArithmeticError("Non-PSD Schur complement")
        minors.append(int(pivot))
        if pivot:
            next_cur = []
            for i in range(1, len(cur)):
                row = []
                for j in range(1, len(cur)):
                    val, rem = divmod(pivot * cur[i][j] - cur[i][0] * cur[0][j], previous)
                    if rem:
                        raise ArithmeticError("Inexact Bareiss division")
                    row.append(val)
                next_cur.append(row)
            cur = next_cur
            previous = pivot
        else:
            cur = [row[1:] for row in cur[1:]]
    return minors


def spectral_check(direct, nullity):
    """Characteristic polynomial on Route 2, plus a 65-decimal eigensystem check."""
    x = sp.Symbol("x")
    poly = (-direct).charpoly(x).as_poly()
    support = poly.exquo(sp.Poly(x**nullity, x))
    if any(c <= 0 for c in support.all_coeffs()):
        raise ArithmeticError("Positive spectrum or exact nullity not reproduced")

    ctx = mpmath.mp.clone()
    ctx.dps = 65
    mat = ctx.matrix(direct.tolist()) / SCALE
    vals, vecs = ctx.eigsy(mat)
    tol = ctx.mpf("1e-52")
    residual = ctx.mnorm(mat * vecs - vecs * ctx.diag(vals), "inf")
    if residual >= tol or sum(abs(z) < tol for z in vals) != nullity:
        raise ArithmeticError("High-precision eigensystem disagrees with exact route")
    interval = None
    if nullity < direct.rows:
        # The approximation proposes endpoints. Exact shifted polynomial signs decide.
        unit = 10**6
        floor = int(ctx.floor(vals[nullity] * unit))
        def lower_bound(endpoint):
            shifted = support.to_field().shift(-sp.Rational(SCALE * endpoint, unit))
            return all(c >= 0 for c in shifted.all_coeffs())

        # A grid-aligned root can round to either side in floating point.
        lo = next((k for k in (floor + 1, floor, floor - 1) if lower_bound(k)), None)
        if lo is None or lo < 0 or lower_bound(lo + 1):
            raise ArithmeticError("First positive eigenvalue bound failed")
        hi = lo + 1
        interval = [str(sp.Rational(lo, unit)), str(sp.Rational(hi, unit))]
    return {
        "det_xI_plus_40A_descending": [str(c) for c in poly.all_coeffs()],
        "first_positive_unscaled_interval_closed_open": interval,
        "mp_eigen_residual_inf": ctx.nstr(residual, 6),
    }


def global_gap(blocks):
    """Identify the algebraic eigenvalue isolated by the global rational bounds."""
    intervals = [list(map(sp.Rational, b["first_positive_unscaled_interval_closed_open"]))
                 for b in blocks if b["nullity"] < b["size"]]
    lo = min(a for a, _ in intervals)
    hi = min(b for _, b in intervals)
    x = sp.Symbol("x")
    factors = set()
    for block in blocks:
        coeff = list(map(int, block["det_xI_plus_40A_descending"]))
        # det(tI+40A) has roots -40 lambda. Convert to polynomials in +40 lambda.
        poly = sp.Poly.from_list(coeff, x).transform(sp.Poly(-x, x), sp.Poly(1, x))
        factors.update(f.monic() for f, _ in poly.factor_list()[1])
    isolated = [f for f in factors if f.count_roots(SCALE * lo, SCALE * hi)]
    if len(isolated) != 1 or isolated[0].count_roots(SCALE * lo, SCALE * hi) != 1:
        raise ArithmeticError("Global smallest positive eigenvalue not isolated")
    factor = isolated[0]
    exact = str(-factor.nth(0) / SCALE) if factor.degree() == 1 else None
    return {"unscaled_interval_closed_open": [str(lo), str(hi)],
            "minimal_polynomial_in_40lambda_descending": [int(c) for c in factor.all_coeffs()],
            "rational_value_if_linear": exact}


def certify(tex):
    coeff = coefficients(tex)
    labels = np.array(list(product(range(D), repeat=4)))
    matrices, kernel = full_matrices(labels, coeff)
    kernel.update(direct_kernel(coeff))
    result = {"arxiv": "2611.34921v1", "tex_sha256": TEX_HASH, "dimension": D**4,
              "integer_scale": SCALE, "m_pi_lexicographic": list(coeff),
              "Q_hermitian": True, "choi_contraction_equals_37_times_1448rho": True,
              "eq_2d": kernel, "psd": {}}
    for kind, matrix in matrices.items():
        reps, counts = phase_blocks(labels, matrix, 0 if kind == "gamma" else 1)
        blocks = []
        for size, (basis, block) in sorted(reps.items()):
            direct = sp.Matrix([[direct_entry(r, c, coeff, kind) for c in basis] for r in basis])
            sparse_block = sp.Matrix(block)
            if direct != sparse_block:
                raise ArithmeticError(f"Independent entries disagree for {kind}, size {size}")
            minors = psd_minors(sparse_block)
            nullity = minors.count(0)
            blocks.append({"size": size, "multiplicity": counts[size], "basis_zero_based": basis,
                           "bareiss_minors": list(map(str, minors)), "nullity": nullity,
                           **spectral_check(direct, nullity)})
        multiplicity_total = sum(b["size"] * b["multiplicity"] for b in blocks)
        if multiplicity_total != D**4:
            raise ArithmeticError("Incomplete phase basis")
        nullity = sum(b["nullity"] * b["multiplicity"] for b in blocks)
        result["psd"][kind] = {"rank": D**4 - nullity, "nullity": nullity, "negative": 0,
                               "first_positive": global_gap(blocks), "blocks": blocks}
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    report = certify((root / "inputs/npt_v1_paper.tex").read_bytes())
    dest = root / "results/npt_finite_certificate.json"
    with NamedTemporaryFile(dir=dest.parent, prefix=dest.name + ".", delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        staging.write_bytes((json.dumps(report, indent=2) + "\n").encode())
        staging.replace(dest)
    finally:
        staging.unlink(missing_ok=True)
    for kind, item in report["psd"].items():
        print(f"{kind}: rank {item['rank']}, nullity {item['nullity']}, negative {item['negative']}")
    print("Eq. (2d):", report["eq_2d"])
