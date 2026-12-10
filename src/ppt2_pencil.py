"""Characteristic-zero audit of the integer pencil, starting from the paper's TeX."""
from itertools import combinations
from pathlib import Path
import re

import sympy as s


def read_pencil(source):
    source = Path(source).read_text(encoding="utf-8")
    found = re.findall(r"M_[0-3]&=\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}", source, re.S)
    matrices = [s.Matrix([[int(v.strip()) for v in row.split("&")] for row in block.strip().split(r"\\")])
                for block in found]
    if len(matrices) != 4 or any(m.shape != (6, 4) for m in matrices):
        raise ValueError("expected four six-by-four matrices from Eq. (7.1)")
    return matrices


def simplex_exponents():
    return [(a,b,k-a-b) for k in range(5) for a in range(k+1) for b in range(k-a+1)]


def coefficient_matrix(mats, exps):
    """Recover the 15 quartics by exact evaluation/interpolation at 35 points."""
    rows = list(combinations(range(6), 4))
    evaluations = []
    for x,y,z in exps:
        mat = mats[0] + x*mats[1] + y*mats[2] + z*mats[3]
        evaluations.append([mat.extract(sub, range(4)).det(method="domain-ge") for sub in rows])
    vandermonde = s.Matrix([[x**a*y**b*z**c for a,b,c in exps] for x,y,z in exps])
    return (vandermonde.inv() * s.Matrix(evaluations)).T


def multiplication(reductions, exps):
    operators = []
    for axis in range(3):
        op = s.zeros(20)
        for column, powers in enumerate(exps[:20]):
            shifted = list(powers)
            shifted[axis] += 1
            idx = exps.index(tuple(shifted))
            if idx < 20:
                op[idx, column] = 1
            else:
                op[:,column] = reductions[idx-20, :].T
        operators.append(op)
    return operators


def modp(q, prime):
    num, den = s.fraction(q)
    return int(num) * pow(int(den), -1, prime) % prime


def pencil_certificate(path):
    exps = simplex_exponents()
    coeff = coefficient_matrix(read_pencil(path), exps)
    top = coeff[:,20:]
    ops = multiplication(-top.inv() * coeff[:,:20], exps)
    if any(a*b != b*a for a,b in combinations(ops,2)):
        raise ArithmeticError("inconsistent coordinate multiplication")
    # Surjectivity onto the formal 20-space and the exact annihilation
    # of every quartic are both checked on a cyclic vector.
    unit = s.eye(20)[:,0]
    values = []
    for powers in exps:
        v = unit
        for op, k in zip(ops,powers):
            for _ in range(k):
                v = op*v
        values.append(v)
    evaluation = s.Matrix.hstack(*values)
    if evaluation[:,:20] != s.eye(20) or evaluation*coeff.T != s.zeros(20,15):
        raise ArithmeticError("quotient relations or monomial basis failed")
    f = ops[0].charpoly().as_poly()
    residues = {}
    for prime in (41,131,139):
        red = s.Poly.from_list([modp(q,prime) for q in f.all_coeffs()], f.gens[0], modulus=prime)
        factors = red.factor_list()[1]
        residues[str(prime)] = {"top_determinant":int(top.det() % prime),
                               "factor_degrees":sorted([factor.degree() for factor,k in factors for _ in range(k)]),
                               "squarefree":all(k == 1 for factor,k in factors)}
    # Trace pairing on the ten dehomogenized quadratics. Its reduction is
    # E^t E for the embedding matrix E in a splitting field (no conjugation).
    prime = 41
    finite_ops = [op.applyfunc(lambda q: modp(q,prime)) for op in ops]
    quad = []
    for powers in exps[:10]:
        op = s.eye(20)
        for coord, k in zip(finite_ops,powers):
            op = (op*coord**k).applyfunc(lambda value: value % prime)
        quad.append(op)
    gram = s.Matrix([[sum(a[i,j]*b[j,i] for i in range(20) for j in range(20)) % prime
                      for b in quad] for a in quad])
    return {"degree":f.degree(), "characteristic_polynomial_monic_descending":list(map(str,f.all_coeffs())),
            "commutator_nonzeros":[0,0,0], "cyclic_monomial_rank":20,
            "quartic_residual_nonzeros":0, "specializations":residues,
            "quadratic_trace_gram_mod_41":[[int(x) for x in gram.row(i)] for i in range(10)],
            "quadratic_trace_gram_det_mod_41":int(gram.det()%41)}
