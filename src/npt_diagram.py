"""Exact diagram certificate for arXiv:2611.34921v1, Appendix A.

From the project directory, run
    python -m src.npt_diagram > results/npt_diagram.json
or supply --output PATH to avoid shell-specific stdout encodings.
"""

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations
from math import comb
from pathlib import Path

import mpmath
import sympy as sp


def read_coefficients(source):
    """Extract only the signed integer array from the v1 TeX."""
    start = r"In this order, the coefficients $m_\pi$ are"
    array = source.split(start, 1)[1].split(r"\begin{aligned}", 1)[1]
    array = array.split(r"\end{aligned}", 1)[0]
    array = re.sub(r"[\\&{}\s.]", "", array)
    fields = array.split(",")
    if len(fields) != 24 or not all(re.fullmatch(r"-?\d+", n) for n in fields):
        raise ValueError("Expected exactly 24 signed integers in Appendix A")
    return tuple(map(int, fields))


def pairing(edges):
    """Canonical unoriented pairs; top endpoints 0..3, bottom endpoints 4..7."""
    return tuple(sorted(tuple(sorted(edge)) for edge in edges))


def transpose_sites(diagram, sites):
    def exchange(v):
        return (v + 4) % 8 if v % 4 in sites else v

    return pairing((exchange(a), exchange(b)) for a, b in diagram)


def permutation_basis(wall):
    return tuple(
        transpose_sites(pairing((i, 4 + p[i]) for i in range(4)), (wall,))
        for p in permutations(range(4))
    )


def components(order, edges):
    adjacent = [[] for _ in range(order)]
    for a, b in edges:
        adjacent[a].append(b)
        adjacent[b].append(a)
    visited = set()
    for start in range(order):
        if start in visited:
            continue
        group = set()
        todo = [start]
        while todo:
            v = todo.pop()
            if v not in group:
                group.add(v)
                todo.extend(adjacent[v])
        visited.update(group)
        yield group


def stack(upper, lower):
    """Sum the four intermediate indices of the product upper @ lower."""
    edges = upper + tuple((a + 4, b + 4) for a, b in lower)
    pairs = []
    loops = 0
    for group in components(12, edges):
        boundary = [v if v < 4 else v - 4 for v in group if v < 4 or v >= 8]
        if boundary:
            assert len(boundary) == 2
            pairs.append(boundary)
        else:
            loops += 1
    return pairing(pairs), loops


def overlap(first, second, d):
    """Hilbert-Schmidt pairing from delta identifications on a shared boundary."""
    return d ** sum(1 for _ in components(8, first + second))


@dataclass(frozen=True)
class DiagramAlgebra:
    basis: tuple
    products: tuple
    trace: sp.ImmutableMatrix
    gram: sp.ImmutableMatrix

    @classmethod
    def build(cls, wall, d):
        basis = permutation_basis(wall)
        index = {b: i for i, b in enumerate(basis)}

        def term(first, second):
            result, loops = stack(first, second)
            return index[result], d**loops

        products = tuple(tuple(term(a, b) for b in basis) for a in basis)
        gram = sp.ImmutableMatrix([[overlap(a, b, d) for b in basis] for a in basis])
        return cls(basis, products, gram[0, :], gram)

    def left(self, coeffs):
        matrix = sp.zeros(24)
        for coeff, row in zip(coeffs, self.products, strict=True):
            if coeff:
                for j, (i, scale) in enumerate(row):
                    matrix[i, j] += coeff * scale
        return matrix


def choi_coefficients(basis):
    """Unnormalized input-first Choi matrix from the two local maps in (1)."""
    # Alice (in 0, out 2): depolarizing is the identity, transpose a swap.
    alice = ((5, ((0, 4), (2, 6))), (-3, ((0, 6), (2, 4))))
    # Bob (in 1, out 3): identity channel ties the two top and two bottom legs.
    bob = ((18, ((1, 5), (3, 7))), (37, ((1, 3), (5, 7))))
    terms = {pairing(a + b): s * t for s, a in alice for t, b in bob}
    assert terms.keys() <= set(basis)
    return sp.Matrix([terms.get(b, 0) for b in basis])


def trace_of(alg, coeffs):
    return (alg.trace * coeffs)[0]


def at_identity(poly, left):
    """Coordinate vector of p(A) by Horner evaluation on the algebra unit."""
    unit = sp.eye(24)[:, 0]
    value = sp.zeros(24, 1)
    for c in poly.all_coeffs():
        value = left * value + c * unit
    return value


def spectrum(alg, coeffs, d):
    x = sp.Symbol("x")
    left = alg.left(coeffs)
    assert left.T * alg.gram == alg.gram * left
    char = left.charpoly(x).as_poly()
    _, factors = char.factor_list()
    minimal = char.sqf_part().set_domain(sp.QQ)
    assert at_identity(minimal, left).is_zero_matrix
    records = []
    inertia = dict(positive=0, zero=0, negative=0)
    kernel = sp.zeros(24, 1)
    total_projector = sp.zeros(24, 1)
    for factor, exponent in factors:
        factor = factor.set_domain(sp.QQ)
        other = minimal.exquo(factor)
        polynomial = (other * other.invert(factor)).rem(minimal)
        projector = at_identity(polynomial, left)
        assert alg.left(projector) * projector == projector
        total_projector += projector
        rank = trace_of(alg, projector)
        multiplicity = rank / factor.degree()
        assert multiplicity.is_Integer and multiplicity > 0
        roots = []
        # Intervals in the integer-scaled variable x = 40 * physical eigenvalue.
        for (lo, hi), order in factor.intervals(eps=sp.Rational(1, 10**12)):
            assert order == 1
            if lo == hi == 0:
                sign = "zero"
                kernel = projector
            elif lo > 0:
                sign = "positive"
            elif hi < 0:
                sign = "negative"
            else:
                raise ArithmeticError("Interval straddles zero")
            inertia[sign] += int(multiplicity)
            roots.append(dict(interval=[str(lo), str(hi)], sign=sign))
        assert len(roots) == factor.degree()
        records.append(dict(
            coefficients_descending=list(map(int, factor.all_coeffs())),
            regular_exponent=int(exponent), physical_exponent=int(multiplicity),
            real_roots=roots,
        ))
    assert total_projector == sp.eye(24)[:, 0]
    assert trace_of(alg, kernel) == inertia["zero"]
    assert (left * kernel).is_zero_matrix and sum(inertia.values()) == d**4
    return dict(
        coefficients=list(map(int, coeffs)), hermitian=True, factors=records,
        inertia=inertia, kernel_projector=list(map(str, kernel)),
        physical_trace_scaled=int(trace_of(alg, coeffs)),
    )


def certificate(tex_bytes):
    d = 8
    m = read_coefficients(tex_bytes.decode("utf-8"))
    input_b = DiagramAlgebra.build(wall=1, d=d)
    input_a = DiagramAlgebra.build(wall=0, d=d)
    q = sp.Matrix(m)  # 40Q, in the wall-2 basis
    j = 40 * choi_coefficients(input_b.basis)
    after_pt = tuple(transpose_sites(b, (0, 1)) for b in input_b.basis)
    assert after_pt == input_a.basis
    assert all(q[i] == q[input_b.basis.index(transpose_sites(b, range(4)))]
               for i, b in enumerate(input_b.basis))
    ops = {
        "J_plus_Q": spectrum(input_b, j + q, d),
        "J_minus_Q": spectrum(input_b, j - q, d),
        "Q_Gamma_in": spectrum(input_a, q, d),
    }
    # E = |u><u| on the two inputs, tensored with the output identity.
    cup_cap = pairing(((0, 1), (4, 5), (2, 6), (3, 7)))
    image = sp.eye(24)[:, input_b.basis.index(cup_cap)] / d
    assert input_b.left(image) * image == image
    residual = input_b.left(j - q) * image
    kernel = sp.Matrix(list(map(sp.Rational, ops["J_minus_Q"]["kernel_projector"])))
    det = input_b.gram.det()
    assert det > 0 and input_b.gram == input_a.gram
    return dict(
        source="https://arxiv.org/abs/2611.34921v1",
        source_tex_sha256=hashlib.sha256(tex_bytes).hexdigest(),
        dimension=d, integer_scale=40, permutations_one_based=[
            "".join(map(str, p)) for p in permutations(range(1, 5))
        ],
        m=list(m), J_unscaled_coefficients=list(map(int, j / 40)),
        table_I_size_and_count=[
            [1, d * (d - 1)], [3, d * (d - 1) * (d - 2)], [6, d * comb(d - 1, 3)],
            [1 + 3 * (d - 1), d], [6 + 6 * (d - 2), comb(d, 2)],
        ],
        gram_determinant=str(det), operators=ops,
        eq_2d=dict(
            input_projector=list(map(str, image)),
            scaled_operator_times_input_projector=list(map(str, residual)),
            input_projector_rank=int(trace_of(input_b, image)),
            kernel_equals_input_image=kernel == image,
            residual_zero=bool(residual.is_zero_matrix),
        ),
    )


def cyclic_trace(layers, d):
    """Independent closed Einstein summation; no product table or diagram decoding."""
    count = 4 * len(layers)
    labels = list(range(count))

    def root(v):
        while v != labels[v]:
            v = labels[v]
        return v

    free = count
    for k, layer in enumerate(layers):
        # Column on layer k is the row on k+1, with the final boundary periodic.
        for a, b in layer:
            u = root((4 * k + a) % count)
            v = root((4 * k + b) % count)
            if u != v:
                labels[u] = v
                free -= 1
    return d**free


def gram_pencil(name, weights, d):
    """Tr(B_i^* B_j), Tr(B_i^* A B_j) directly from cyclic delta constraints."""
    ps = tuple(permutations(range(4)))
    wall = 0 if name == "Q_Gamma_in" else 1

    def delta_layer(p):
        # Exchange row/column at the wall in delta(row_i, col_p(i)).
        return tuple((i + 4 * (i == wall), j + 4 * (j != wall)) for i, j in enumerate(p))

    basis = tuple(delta_layer(p) for p in ps)
    adjoints = tuple(tuple((a ^ 4, b ^ 4) for a, b in layer) for layer in basis)
    sign = -1 if name == "J_minus_Q" else 1
    terms = [(sign * m, layer) for m, layer in zip(weights, basis, strict=True)]
    if name != "Q_Gamma_in":
        # Independently insert Eq. (1) as a product of the local Kronecker deltas.
        for transpose in (False, True):
            alice = ((0, 6), (2, 4)) if transpose else ((0, 4), (2, 6))
            for identity_channel in (False, True):
                bob = ((1, 3), (5, 7)) if identity_channel else ((1, 5), (3, 7))
                weight = (-3 if transpose else 5) * (37 if identity_channel else 18)
                terms.append((40 * weight, alice + bob))
    gram = [[cyclic_trace((a, b), d) for b in basis] for a in adjoints]
    form = [[sum(m * cyclic_trace((a, layer, b), d) for m, layer in terms)
             for b in basis] for a in adjoints]
    return gram, form


def gram_cross_check(exact, dps=80):
    """Independent numerical eigensystems and physical weights of the unit."""
    ctx = mpmath.mp.clone()
    ctx.dps = dps
    tolerance = ctx.power(10, 15 - dps)
    d = exact["dimension"]
    results = {}

    def from_fraction(s):
        v = Fraction(s)
        return ctx.mpf(v.numerator) / v.denominator

    for name, op in exact["operators"].items():
        gram, form = gram_pencil(name, exact["m"], d)
        g, h = ctx.matrix(gram), ctx.matrix(form)
        assert g == g.T and h == h.T
        chol = ctx.cholesky(g)
        inv = chol**-1
        reduced = inv * h * inv.T
        values, vectors = ctx.eigsy(reduced)
        residual = ctx.mnorm(reduced * vectors - vectors * ctx.diag(values), "inf")
        # Projection of the algebra identity in the orthonormalized coordinates.
        overlaps = chol[0, :] * vectors
        groups = []
        for f in op["factors"]:
            for r in f["real_roots"]:
                lo, hi = map(from_fraction, r["interval"])
                c = f["coefficients_descending"]
                root = lo if lo == hi else ctx.findroot(
                    lambda x: ctx.polyval(c, x), (lo + hi) / 2, solver="newton",
                )
                assert lo <= root <= hi
                groups.append((root, f["regular_exponent"], f["physical_exponent"]))
        max_error = max_mass_error = ctx.zero
        k = 0
        for root, count, multiplicity in sorted(groups):
            ids = range(k, k + count)
            max_error = max(max_error, *(abs(values[i] - root) for i in ids))
            mass = ctx.fsum(overlaps[i]**2 for i in ids)
            max_mass_error = max(max_mass_error, abs(mass - multiplicity))
            k += count
        assert k == 24 and max(residual, max_error, max_mass_error) < tolerance
        results[name] = dict(
            absolute_eigenpair_residual_inf=ctx.nstr(residual, 6),
            max_absolute_scaled_root_error=ctx.nstr(max_error, 6),
            max_absolute_physical_multiplicity_error=ctx.nstr(max_mass_error, 6),
            checked_regular_eigenvalues=k, checked_physical_dimension=d**4,
        )
    return dict(decimal_precision=dps, absolute_tolerance=ctx.nstr(tolerance, 6),
                integer_scale=exact["integer_scale"], operators=results)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=project / "inputs/npt_v1_paper.tex")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gram-output", type=Path, help="also run the independent 80-digit pencil")
    args = parser.parse_args()
    exact = certificate(args.source.read_bytes())
    result = json.dumps(exact, indent=2) + "\n"
    if args.gram_output:
        numeric = gram_cross_check(exact)
        args.gram_output.write_text(json.dumps(numeric, indent=2) + "\n", encoding="utf-8")
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
