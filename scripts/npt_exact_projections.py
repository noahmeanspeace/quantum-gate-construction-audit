"""Finite adversarial filter families for arXiv:2611.34921v1, from the state alone."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import perm, prod

import numpy as np
import sympy as sp


def state_entry(left, right, transpose=False):
    """Product of integer entries of 1448 rho, optionally transposed on Bob."""
    a, b = left
    c, d = right
    if transpose:
        b, d = d, b
    return prod(23 * (i == k and j == l) - 3 * (i == l and j == k)
                for i, j, k, l in zip(a, b, c, d, strict=True))


def four_letter_patterns():
    """One canonical labeling per equality pattern of (a0,a1,b0,b1) at a site."""
    return [p for p in product(range(4), repeat=4)
            if all(v <= 1 + max(p[:i], default=-1) for i, v in enumerate(p))]


def coordinate_pt_search(n):
    """Exhaust all ordered distinct coordinate-word pairs on Alice and Bob."""
    grouped = Counter()
    representatives = {}
    eligible = 0
    patterns = four_letter_patterns()
    for sites in product(patterns, repeat=n):
        a0, a1, b0, b1 = zip(*sites, strict=True)
        if a0 == a1 or b0 == b1:
            continue
        eligible += 1
        labels = list(product((a0, a1), (b0, b1)))
        entries = tuple(state_entry(row, col, True) for row in labels for col in labels)
        grouped[entries] += prod(perm(8, len(set(s))) for s in sites)
        representatives.setdefault(entries, [a0, a1, b0, b1])
    total = sum(grouped.values())
    if total != (8**n * (8**n - 1))**2:
        raise ArithmeticError("Coordinate filter orbits are incomplete")

    # Aligned coordinate words differing on one site attain this trial bound.
    lower = 17 * 20**(n-1)
    records = []
    minimizing_count = 0
    distribution = Counter()
    for entries, weight in sorted(grouped.items()):
        matrix = sp.Matrix(4, 4, entries)
        # A nonzero off-diagonal changes both word labels. Every changed site is
        # matched on both sides, so the two connected diagonals coincide.
        for i, j in combinations(range(4), 2):
            if matrix[i,j] and (i+j != 3 or matrix[i,i] != matrix[j,j]):
                raise ArithmeticError("Unexpected compression coupling")
        least = int(min(matrix[i,i]-abs(matrix[i,3-i]) for i in range(4)))
        # An individual ordered matrix need not have a count divisible by four.
        distribution[least] += weight
        shifted = matrix - lower * sp.eye(4)
        # All 15 principal minors, including those away from the leading corner.
        minors = [int(shifted.extract(ids, ids).det())
                  for order in range(1, 5) for ids in combinations(range(4), order)]
        if min(minors) < 0:
            raise ArithmeticError(f"Candidate spectral bound fails at {representatives[entries]}")
        if minors[-1] == 0:
            minimizing_count += weight
        records.append(dict(entries=entries, minimum_scaled=least, ordered_count=weight, principal_minors=minors,
                            representative=representatives[entries]))
    if not minimizing_count:
        raise ArithmeticError("Coordinate minimum was not attained")
    if min(distribution) != lower or any(weight%4 for weight in distribution.values()):
        raise ArithmeticError("Eigenvalue distribution disagrees with coordinate orbit counting")
    return dict(n=n, alphabet=8, canonical_patterns_tested=len(patterns)**n,
                eligible_orbits=eligible, ordered_pairs=total, unordered_pairs=total//4,
                unordered_by_minimum_scaled={str(k):v//4 for k,v in sorted(distribution.items())},
                distinct_compressions=len(grouped), denominator=1448**n,
                minimum_scaled=lower, minimizing_ordered_pairs=minimizing_count, blocks=records)


def word_code(n):
    if n == 2:
        return list(product(range(2), repeat=2))
    if n == 3:
        return [w for w in product(range(2), repeat=3) if sum(w) % 2 == 0]
    raise ValueError("This search uses the two- and three-copy codes")


def ray_bank():
    """Real and imaginary integer components. Normalizations cancel from K^4/g^4."""
    real = list(np.eye(4, dtype=np.int64))
    imag = list(np.zeros((4, 4), dtype=np.int64))
    names = [f"e{i}" for i in range(4)]
    for i, j in combinations(range(4), 2):
        for x, y, z in ((1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (6, 1, 0)):
            r, s = np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64)
            r[i], r[j], s[j] = x, y, z
            real.append(r)
            imag.append(s)
            names.append(f"{x}e{i}+({y}+{z}i)e{j}")
    return names, np.asarray(real), np.asarray(imag)


def coherent_search(operator, names, real, imag):
    """Certify Lemma 5 Eq. (4) on every ordered quadruple from a fixed ray bank."""
    side = len(names)
    # Gaussian-integer products. Bound every intermediate, including a partial sum.
    dimension = operator.shape[0]
    c = max(int(abs(real).max()), int(abs(imag).max()))
    product_bound = 2 * c*c
    if 2 * dimension**2 * product_bound**2 * int(abs(operator).max()) >= 2**63:
        raise OverflowError("Integer contraction requires wider storage")
    r = np.kron(real, real) - np.kron(imag, imag)
    s = np.kron(real, imag) + np.kron(imag, real)
    r_op, s_op = r @ operator, s @ operator
    transition_re = r_op @ r.T + s_op @ s.T
    transition_im = r_op @ s.T - s_op @ r.T
    populations = list(map(int, transition_re.diagonal()))
    if min(populations) < 0:
        raise ValueError("The search expects nonnegative populations")
    equal = violated = 0
    closest = None
    witness = None
    best_num, best_den = -1, 1
    for start, end in product(range(side**2), repeat=2):
        a0, b0 = divmod(start, side)
        a1, b1 = divmod(end, side)
        # Python integers before squaring or multiplying four expectations.
        numerator = (int(transition_re[start, end])**2 + int(transition_im[start, end])**2)**2
        indices = (start, a0*side+b1, a1*side+b0, end)
        denominator = prod(populations[k] for k in indices)
        equal += numerator == denominator
        if numerator > denominator:
            violated += 1
            if witness is None:
                witness = dict(indices=[a0, a1, b0, b1], K4=numerator, g4=denominator)
        if a0 != a1 and b0 != b1 and denominator and numerator*best_den > best_num*denominator:
            best_num, best_den = numerator, denominator
            closest = [a0, a1, b0, b1]
    return dict(local_rays=names, quadruples=side**4, equal=equal, strict=side**4-equal-violated,
                violations=violated, first_violation=witness, both_settings_distinct_argmax=closest,
                both_settings_distinct_max_ratio_fourth=(str(Fraction(best_num, best_den))
                                                         if closest is not None else None))


def coherent_code_search(n):
    code = word_code(n)
    pairs = list(product(code, repeat=2))
    operator = np.asarray([[state_entry(i, j) for j in pairs] for i in pairs], dtype=np.int64)
    return dict(n=n, code=code, **coherent_search(operator, *ray_bank()))


def reverse_block_search(n):
    """Probe Eq. (3) directly using C on matrix units, without the auxiliary Q."""
    if n not in (1,2,3):
        raise ValueError("Supported directed search sizes are 1, 2 and 3")
    pair = ((0,0),)
    one_zero = ((1,0),)
    both_one = ((1,1),)
    cup = tuple((s,s) for s in range(8))
    # The input family is spanned by u_n and three product coordinate kets P,Q,R.
    inputs = [(cup,)*n, (pair,)*n, (one_zero,) + (pair,)*(n-1), (both_one,)*n]
    outputs = [tuple(site[0] for site in ket) for ket in inputs[1:]]

    def local(left, right, row, col):
        k,l = row
        c,e = col
        return sum((5*(i == a and k == c) - 3*(k == a and c == i)) *
                   (18*(j == b and l == e) + 37*(l == j and e == b))
                   for i,j in left for a,b in right)

    def kernel(row, col):
        return [[prod(local(a,b,r,c) for a,b,r,c in zip(left,right,row,col,strict=True))
                 for right in inputs] for left in inputs]

    def entry(x, matrix, y):
        # Gaussian integers, with the complex conjugate on the bra coefficients.
        re = im = 0
        for (a,b), line in zip(x,matrix,strict=True):
            for v,(c,d) in zip(line,y,strict=True):
                re += v*(a*c+b*d)
                im += v*(b*c-a*d)
        return re, im

    kernels = [[kernel(i,j) for j in outputs] for i in outputs]
    def compression(i,j,v,w):
        a, imag_a = entry(w,kernels[i][i],w)
        d, imag_d = entry(v,kernels[j][j],v)
        re, im = entry(v,kernels[i][j],w)
        if imag_a or imag_d:
            raise ArithmeticError("Nonreal diagonal in reverse-block compression")
        return a, d, re, im, a*d-re*re-im*im

    scalars = ((0,0),(1,0),(-1,0),(0,1),(0,-1),(1,1))
    tested = singular = violations = 0
    smallest = None
    first = None
    for alpha,beta in product(scalars,repeat=2):
        v = [(0,0),(1,0),alpha,beta]
        w = [(1,0),(-1,0),(-alpha[0],-alpha[1]),(-beta[0],-beta[1])]
        for i,j in product(range(3),repeat=2):
            a,d,re,im,det = compression(i,j,v,w)
            smallest = det if smallest is None else min(smallest,det)
            tested += 1
            singular += det == 0
            if min(a,d,det) < 0:
                violations += 1
                if first is None:
                    first = dict(alpha=alpha,beta=beta,output_indices=[i,j],
                                 diagonal=[a,d],upper=[re,im],determinant=det)
    # Drop v+w=u_n deliberately. The integer vector (1,1) detects the failure.
    v = [(0,0),(1,0),(0,0),(0,0)]
    w = [(0,0),(0,0),(1,0),(0,0)]
    a,d,re,im,det = compression(1,0,v,w)
    return dict(n=n, valid_tests=tested, singular=singular, violations=violations,
                smallest_determinant=smallest, first_violation=first, scalars=scalars,
                dropped_sum_control=dict(diagonal=[a,d],upper=[re,im],determinant=det,
                                         ones_quadratic_form=a+d+2*re))
