"""Independent arithmetic and channel reconstruction for OpenAI family 272."""
from itertools import combinations, combinations_with_replacement, product
from math import prod
import re

import mpmath as mp
import numpy as np
import sympy as sp


def paper_blocks(tex):
    """Read the four displayed matrices in equation (7.1) of the frozen TeX."""
    matrices = re.findall(r"M_([0-3])&=\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}", tex, re.S)
    if sorted(i for i, _ in matrices) != list("0123"):
        raise ValueError("Expected one displayed matrix for each of M_0 through M_3")
    values = []
    for _, body in sorted(matrices):
        rows = [[int(entry.strip()) for entry in row.split("&")] for row in body.strip().split(r"\\")]
        if len(rows) != 6 or any(len(row) != 4 for row in rows):
            raise ValueError("Each displayed matrix must have six rows and four columns")
        values.append(rows)
    return np.array(values)


def rational_geometry(blocks, choi_numerator):
    """Interpolate actual numeric minors on an unisolvent simplex over Q."""
    powers = [(a, b, degree-a-b) for degree in range(5)
              for a in range(degree+1) for b in range(degree-a+1)]
    interpolate = sp.Matrix([[prod(x**e for x, e in zip(t, alpha)) for alpha in powers]
                             for t in powers])
    values = []
    for t in powers:
        pencil = sp.Matrix(np.einsum("i,irc->rc", (1, *t), blocks))
        values.append([pencil[list(rows), :].det() for rows in combinations(range(6), 4)])
    coeff = (interpolate.inv() * sp.Matrix(values)).T
    low, high = coeff[:, :20], coeff[:, 20:]
    reductions = -high.inv() * low
    basis = sp.eye(20)
    columns = []
    for a, b, c in powers[:20]:
        k = powers.index((a+1, b, c))
        columns.append(basis[:, k] if k < 20 else reductions[k-20, :].T)
    multiply = sp.Matrix.hstack(*columns)
    krylov = [basis[:, 0]]
    for _ in range(19):
        krylov.append(multiply * krylov[-1])
    cyclic = sp.Matrix.hstack(*krylov)
    targets = [powers.index(e) for e in [(0, 1, 0), (0, 0, 1)]]
    coords = cyclic.inv() * basis[:, targets]
    z = sp.Symbol("z")
    polynomial = sp.Poly(multiply.charpoly(z).as_expr(), z, domain=sp.QQ)
    coord_polys = [sp.Poly.from_list(list(reversed(coords[:, i])), z, domain=sp.QQ) for i in range(2)]
    # Verify the parametrization in the field itself, independently of confluence
    # of multivariate border reductions. A degree-four product is reduced each step.
    residues = [sp.Poly(1, z, domain=sp.QQ)]
    factors = [sp.Poly(z, z, domain=sp.QQ), *coord_polys]
    for alpha in powers[1:]:
        i = next(i for i, e in enumerate(alpha) if e)
        prev = tuple(e - (j == i) for j, e in enumerate(alpha))
        residues.append((residues[powers.index(prev)] * factors[i]).rem(polynomial))
    field_basis = sp.Matrix([[v.nth(i) for i in range(20)] for v in residues])
    relations_ok = coeff * field_basis == sp.zeros(15, 20)
    # Rank in the power basis is certified by the inverse change of basis.
    cyclic_basis_ok = field_basis[:20, :].T * cyclic == basis
    # In the rescaled Choi basis the coordinates of the candidate kernel
    # vector are simply x_i*x_j*x_k*x_l. Collect all 100 component equations.
    pairs = list(combinations_with_replacement(range(4), 2))
    quartics = sp.zeros(100, len(powers))
    for col, (ij, kl) in enumerate(product(pairs, repeat=2)):
        exponent = tuple((ij+kl).count(k) for k in (1, 2, 3))
        quartics[col, powers.index(exponent)] = 1
    kernel_ok = sp.Matrix(choi_numerator) * quartics * basis.col_join(reductions) == sp.zeros(100, 20)
    primes = {}
    for p in (41, 131, 139):
        reduced = [int(c.p) * pow(int(c.q), -1, p) % p for c in polynomial.all_coeffs()]
        mod = sp.Poly.from_list(reduced, z, modulus=p)
        fact = mod.factor_list()[1]
        primes[p] = {"det_H": int(high.det() % p), "coefficients": reduced,
                     "factor_degrees": sorted(f.degree() for f, _ in fact),
                     "squarefree": all(e == 1 for _, e in fact)}
    return polynomial, coord_polys, {"det_H": str(high.det()), "prime_data": primes,
                                    "all_minors_zero_in_field": relations_ok,
                                    "low_monomials_basis": cyclic_basis_ok,
                                    "kernel_vectors_independent": cyclic_basis_ok and all(
                                        1 in quartics[:, i] for i in range(20)),
                                    "all_100_kernel_components_zero_in_field": kernel_ok}


def point_diagnostics(blocks, polynomial, coords, dps=90):
    """Root reconstruction and residuals. These are diagnostics, not interval proofs."""
    with mp.workdps(dps):
        convert = lambda c: mp.mpf(int(c.p)) / int(c.q)
        hs = [[convert(c) for c in poly.all_coeffs()] for poly in coords]
        roots = polynomial.nroots(n=dps, maxsteps=300)
        points, residuals, evals = [], [], []
        for root in roots:
            z = mp.mpc(*[str(value) for value in root.as_real_imag()])
            x = [mp.mpf(1), z, *(mp.polyval(h, z) for h in hs)]
            pencil = mp.matrix([[sum(x[k]*int(blocks[k, i, j]) for k in range(4))
                                 for j in range(4)] for i in range(6)])
            scale = max(abs(v) for v in pencil)
            for rows in combinations(range(6), 4):
                minor = mp.matrix([[pencil[i, j] for j in range(4)] for i in rows])
                residuals.append(abs(mp.det(minor)) / scale**4)
            points.append([[mp.nstr(v.real, 40), mp.nstr(v.imag, 40)] for v in x])
            evals.append([complex(x[i]*x[j]) for i, j in combinations_with_replacement(range(4), 2)])
        evaluations = np.asarray(evals)
        evaluations /= np.linalg.norm(evaluations, axis=1)[:, None]
        subsets = np.asarray(list(combinations(range(20), 10)))
        min_abs, min_rows = float("inf"), None
        for subset in np.array_split(subsets, 128):
            dets = np.abs(np.linalg.det(evaluations[subset]))
            k = int(np.argmin(dets))
            if dets[k] < min_abs:
                min_abs, min_rows = float(dets[k]), subset[k].tolist()
        return {"dps": dps, "points_x0_one_re_im": points,
                "max_relative_pencil_minor": mp.nstr(max(residuals), 9),
                "n_ten_subsets": len(subsets), "min_abs_row_normalized_det_float64": min_abs,
                "min_subset_zero_indexed": min_rows}


def embeddings():
    eye = np.eye(16, dtype=int)
    sym = [eye[4*i+j] if i == j else eye[4*i+j] + eye[4*j+i]
           for i, j in combinations_with_replacement(range(4), 2)]
    pairs = list(combinations(range(4), 2))
    wedge = [eye[4*i+j] - eye[4*j+i] for i, j in pairs]
    hodge = np.zeros((6, 6), dtype=int)
    for j, ij in enumerate(pairs):
        kl = tuple(i for i in range(4) if i not in ij)
        permutation = ij + kl
        hodge[pairs.index(kl), j] = (-1)**sum(a > b for a, b in combinations(permutation, 2))
    return np.stack(sym).T, np.stack(wedge).T, hodge


def integer_pair(blocks):
    """Remove square-root column norms. S_ab = raw_ab/(2 sqrt(w_a w_b))."""
    sym, wedge, hodge = embeddings()
    weights = np.diag(sym.T @ sym)
    # Python integers remove machine-word overflow from the exact Gram route.
    kraus = blocks.astype(object).transpose(1, 2, 0)
    tensor = np.array([wedge.T @ np.kron(a, b) @ sym for a, b in product(kraus, repeat=2)])
    factors = tensor.transpose(2, 1, 0).reshape(60, 36)
    raw = (factors @ factors.T).reshape(10, 6, 10, 6).transpose(0, 2, 1, 3)
    dual = hodge @ raw.swapaxes(2, 3) @ hodge.T
    # Adjoint on matrix units and input-first Choi indices, equation (6.6).
    numer = (raw.swapaxes(0, 1).reshape(100, 36) @ dual.reshape(100, 36).T
             ).reshape(10, 10, 10, 10).transpose(0, 2, 1, 3).reshape(100, 100)
    norms = np.kron(weights, weights)
    diag = [sp.Rational(int(v), int(4*w)) for v, w in zip(numer.diagonal(), norms)]
    trace_map = sum(sp.Rational(int(raw[a, a].trace()), int(2*w)) for a, w in enumerate(weights))
    # tr Phi2(E_jj) reads the j-th diagonal of E R(I_10) E*, including the padded block.
    inclusion = sp.eye(10)[:, :6]
    r_identity = sum((sp.Matrix(dual[a, a]) / int(2*w) for a, w in enumerate(weights)), sp.zeros(6))
    second_effect = inclusion * r_identity * inclusion.T
    z = numer.astype(float) / (4 * np.sqrt(np.outer(norms, norms)))
    info = {"all_gram_blocks_symmetric": all(np.array_equal(a.T@b, b.T@a)
                                              for a, b in product(blocks, repeat=2)),
            "raw_S_in_out_symmetric": bool(np.array_equal(raw, raw.swapaxes(0, 1)) and
                                           np.array_equal(raw, raw.swapaxes(2, 3))),
            "full_rank_input_gram": (blocks[0].T@blocks[0]).tolist(),
            "choi_entry_00": str(diag[0]), "choi_trace": str(sum(diag)),
            "effect_traces": [str(trace_map), str(second_effect.trace())],
            "phi1_trace_on_E00": str(sp.Rational(int(raw[0, 0].trace()), 2)),
            "phi2_trace_on_E99": str(second_effect[9, 9]), "coefficient": str(1/(1+trace_map))}
    return numer, z, info


def direct_maps(blocks):
    """Construct superoperators directly from L(E_ij) blocks, without Kraus products."""
    sym, wedge, hodge = embeddings()
    sym = sym / np.linalg.norm(sym, axis=0)
    wedge = wedge / np.sqrt(2)
    gram = np.einsum("ira,jrb->ijab", blocks, blocks)
    tensor = np.einsum("ijab,klcd->ikjlacbd", gram, gram).reshape(16, 16, 16, 16)
    s = np.einsum("pa,qb,pqrs,ri,sj->abij", sym, sym, tensor, wedge, wedge, optimize=True)
    r = hodge @ s.swapaxes(2, 3) @ hodge.T
    phi1 = np.zeros((10, 10, 10, 10))
    phi2 = np.zeros_like(phi1)
    phi1[:, :, :6, :6] = s.swapaxes(0, 1)
    phi2[:6, :6] = r.transpose(2, 3, 0, 1)
    return phi1, phi2


def choi(units):
    a, _, b, _ = units.shape
    return units.transpose(0, 2, 1, 3).reshape(a*b, a*b)


def exact_channel_certificate(blocks, choi_numerator):
    """Build Eq. (8.3) on every matrix unit in rational, congruence-scaled coordinates."""
    sym, wedge, hodge = embeddings()
    weights = np.diag(sym.T @ sym)
    # The Choi matrix of L is a Gram matrix. Group the two reference factors
    # before the two outputs, then compress on the symmetric and exterior frames.
    columns = blocks.transpose(1, 0, 2).reshape(6, 16).astype(object)
    gram = columns.T @ columns
    doubled = np.kron(gram, gram).reshape((4,)*8).transpose(0, 2, 1, 3, 4, 6, 5, 7)
    frame = np.kron(sym, wedge)
    compressed = (frame.T @ doubled.reshape(256, 256) @ frame).reshape(10, 6, 10, 6)
    s = compressed.transpose(0, 2, 1, 3)
    first = s.swapaxes(0, 1)
    second = (hodge @ s.swapaxes(2, 3) @ hodge.T).transpose(2, 3, 0, 1)
    trace1 = first.trace(axis1=2, axis2=3)
    # In the second branch the output frame carries the symmetric weights.
    trace2_twice = sum((2//w)*second[:, :, a, a] for a, w in enumerate(weights))
    trace2 = np.array([[sp.Rational(v, 2) for v in row] for row in trace2_twice])
    traces = [sum(sp.Rational(trace1[a, a], 2*w) for a, w in enumerate(weights)),
              sp.Rational(trace2.trace(), 2)]
    if traces[0] != traces[1] or not traces[0].is_Integer:
        raise ValueError("Expected the common integer trace of the published pair")
    k = int(2*(1+traces[0]))
    # D² has the symmetric weights on the first block. In this chart the
    # four-index array represents k D Theta(D E_ab D) D for k = 2/c.
    w_all = np.r_[weights, np.ones(11, dtype=int)]
    chart = np.zeros((21,)*4, dtype=object)
    chart[:10, :10, 10:16, 10:16] = first
    chart[10:16, 10:16, :10, :10] = second
    f1 = k*np.diag(weights) - trace1
    f2 = k*sp.eye(10)
    f2[:6, :6] -= sp.Matrix(trace2)
    chart[:10, :10, 20, 20] = f1
    chart[10:20, 10:20, 20, 20] = np.array(f2)
    chart[20, 20, 20, 20] = k
    # All entries of 2*chart are integral, including the flag effects.
    doubled_chart = 2*chart
    if any(int(v) != v for v in doubled_chart.flat):
        raise ArithmeticError("Nonintegral rescaling")
    max_entry = int(max(abs(v) for v in doubled_chart.flat))
    if 441*4*max_entry**2 > np.iinfo(np.int64).max:
        raise OverflowError("Contraction exceeds the proved integer bound")
    units = doubled_chart.astype(np.int64)
    middle = (4//np.outer(w_all, w_all)).ravel()
    table = units.reshape(441, 441)
    square = ((table*middle) @ table).reshape(units.shape)
    corner = choi(square[:10, :10, :10, :10])
    # The square has denominator 16 k². The expected scaled corner is
    # c² times numerator/4, so its stored numerator equals 16*numerator.
    trace = sum((2//w)*units[:, :, j, j] for j, w in enumerate(w_all))
    flags = [sp.Matrix(f1), f2]
    return {
        "moving_effect_traces": [str(t) for t in traces],
        "doubled_chart_denominator": 2*k, "integer_mac_upper_bound": 441*4*max_entry**2,
        "flag_scaled_leading_minors": [[str(f[:i, :i].det()) for i in range(1, 11)] for f in flags],
        "flag_effects_symmetric": all(f == f.T for f in flags),
        "choi_hermitian_max_integer_residual": int(np.max(abs(choi(units)-choi(units).T))),
        "tp_max_integer_residual": int(np.max(abs(trace-4*k*np.diag(w_all)))),
        "pt_max_integer_residual": int(np.max(abs(units-units.swapaxes(2, 3)))),
        "square_corner_max_integer_residual": int(np.max(abs(corner-16*choi_numerator))),
        "flag_square_numerator": int(square[20, 20, 20, 20]), "square_denominator": 16*k*k,
        "flag_cross_nonzeros": int(np.count_nonzero(choi(square)[-1, :-1])),
    }


def rank_minor(numerator, prime=41):
    """Find and evaluate a nonsingular subminor of the rational Choi numerator."""
    if not sp.isprime(prime):
        raise ValueError("A prime field is required")
    domain = sp.Matrix(numerator).to_DM().convert_to(sp.GF(prime))
    _, cols = domain.rref()
    _, rows = domain.transpose().rref()
    det = domain.extract(rows, cols).det()
    return {"prime": prime, "rows": list(rows), "columns": list(cols),
            "rank_lower_bound": len(cols), "det_mod_prime": int(det) % prime}


def exact_state_probe(numerator, weights):
    """Exact four-effect test on Z/tr Z with a complex rank-one outcome in each lab."""
    weights = [int(w) for w in weights]
    if any(weights[i] != 1 for i in (0, 4, 9)):
        raise ValueError("The selected directions must be diagonal symmetric tensors")
    a, b = sp.zeros(10, 1), sp.zeros(10, 1)
    a[0], a[4] = 1, sp.I
    b[0], b[9] = 1, (3+4*sp.I)/5
    pa, pb = a*a.H/2, b*b.H/2
    # D^{-1} P D^{-1}=P on the selected weight-one directions.
    metric = sp.diag(*(sp.Rational(1, w) for w in weights))
    x, y = [pa, metric-pa], [pb, metric-pb]
    nmat = sp.Matrix(numerator)
    total = sum(nmat[10*i+j, 10*i+j]*metric[i, i]*metric[j, j]
                for i in range(10) for j in range(10))
    effects = [sp.kronecker_product(left, right) for left, right in product(x, y)]
    def pairing(effect):
        return sp.simplify(sum(v*nmat[j, i] for (i, j), v in effect.todok().items())/total)
    probabilities = [pairing(effect) for effect in effects]
    projected = nmat*sp.kronecker_product(a, b)/(2*total)
    norm_sq = sp.simplify((projected.H*effects[3]*projected)[0])
    # A normalized rank-one D00 makes the filtered corner rank at most one.
    return {"probabilities_00_01_10_11": list(map(str, probabilities)),
            "coherence_norm_squared": str(norm_sq), "trace": str(total/4)}


def purification_probe(phi1, phi2):
    """Root fidelity via Eve's actual branch densities from the matrix-unit route."""
    state = choi((phi1.reshape(100, 100) @ phi2.reshape(100, 100)).reshape((10,)*4))
    state = state/state.trace()
    values, vectors = np.linalg.eigh(state)
    amplitudes = vectors*np.sqrt(np.maximum(values, 0))
    a, b = np.zeros(10, complex), np.zeros(10, complex)
    a[[0, 4]], b[[0, 9]] = [1, 1j], [1, (3+4j)/5]
    a, b = a/np.sqrt(2), b/np.sqrt(2)
    pa, pb = np.outer(a, a.conj()), np.outer(b, b.conj())
    probabilities = []
    for left, right in product((pa, np.eye(10)-pa), (pb, np.eye(10)-pb)):
        probabilities.append(float(np.trace(np.kron(left, right) @ state).real))
    eve00 = amplitudes.T @ np.kron(a, b).conj()
    eve11 = (amplitudes.conj().T @ np.kron(np.eye(10)-pa, np.eye(10)-pb) @ amplitudes).T
    return {"probabilities": probabilities, "root_fidelity_squared": float(np.vdot(eve00, eve11@eve00).real),
            "purification_reconstruction_residual": float(np.linalg.norm(amplitudes@amplitudes.conj().T-state)),
            "smallest_eigenvalue_before_roundoff_clipping": float(values[0])}


def channel_checks(phi1, phi2, z):
    """Evaluate (8.3) on *all* 441 matrix units, square it and extract the corner."""
    theta = np.zeros((21, 21, 21, 21))
    coefficients, min_effect = [], []
    for offset, units in [(0, phi1), (10, phi2)]:
        block = slice(offset, offset+10)
        out = slice(10-offset, 20-offset)
        effect = np.trace(units, axis1=2, axis2=3).T
        c = 1/(1+np.trace(effect))
        remainder = np.eye(10) - c*effect
        coefficients.append(float(c))
        min_effect.append(float(np.linalg.eigvalsh(remainder)[0]))
        theta[block, block, out, out] = c*units
        theta[block, block, -1, -1] = remainder.T
    theta[-1, -1, -1, -1] = 1
    square = (theta.reshape(441, 441) @ theta.reshape(441, 441)).reshape(theta.shape)
    corner = choi(square[:10, :10, :10, :10]) / prod(coefficients)
    return {"coefficients": coefficients, "min_defect_eigenvalues": min_effect,
            "trace_preservation_max_abs": float(np.max(np.abs(np.trace(theta, axis1=2, axis2=3)-np.eye(21)))),
            "choi_min_eigenvalue": float(np.linalg.eigvalsh(choi(theta))[0]),
            "partial_transpose_min_eigenvalue": float(np.linalg.eigvalsh(choi(theta.swapaxes(2, 3)))[0]),
            "scaled_corner_relative_frobenius": float(np.linalg.norm(corner-z)/np.linalg.norm(z)),
            "square_flag_entry": float(square[-1, -1, -1, -1]),
            "square_flag_off_diagonal_norm": float(np.linalg.norm(choi(square)[-1, :-1]))}
