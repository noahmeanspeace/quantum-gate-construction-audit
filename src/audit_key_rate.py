"""Finite high-precision cross-checks for the operational half of family 272."""

from itertools import product
import json

from mpmath import mp


def tensor(ctx, left, right):
    return ctx.matrix([
        [left[i, j] * right[k, l]
         for j in range(left.cols) for l in range(right.cols)]
        for i in range(left.rows) for k in range(right.rows)
    ])


def trace(ctx, matrix):
    return ctx.fsum(matrix[i, i] for i in range(matrix.rows))


def trace_norm(ctx, matrix):
    return ctx.fsum(ctx.svd(matrix, compute_uv=False))


def positive_root(ctx, matrix):
    eigenvalues, basis = ctx.eighe(matrix)
    if min(eigenvalues) < -ctx.eps * 100 * max(1, ctx.norm(matrix)):
        raise ValueError("Positive matrix required")
    roots = [ctx.sqrt(max(0, x)) for x in eigenvalues]
    return basis * ctx.diag(roots) * basis.H


def purification_matrix(ctx, copies):
    """Columns are AB amplitudes at fixed Eve label, in grouped Alice/Bob order."""
    alice = (ctx.matrix([1, 0]), ctx.matrix([1, ctx.j]) / ctx.sqrt(2))
    bob = (ctx.matrix([1, 1]) / ctx.sqrt(2), ctx.matrix([2, 1]) / ctx.sqrt(5))
    weights = (ctx.mpf(1) / 3, ctx.mpf(2) / 3)
    size = 2 ** copies
    amplitudes = ctx.matrix(size * size, size)
    for label, word in enumerate(product(range(2), repeat=copies)):
        a = ctx.matrix([1])
        b = ctx.matrix([1])
        probability = ctx.mpf(1)
        for symbol in word:
            a = tensor(ctx, a, alice[symbol])
            b = tensor(ctx, b, bob[symbol])
            probability *= weights[symbol]
        amplitudes[:, label] = ctx.sqrt(probability) * tensor(ctx, a, b)
    return amplitudes


def local_filters(ctx, size, party):
    """A complete binary instrument with a complex joint change of basis."""
    unitary = ctx.matrix([
        [ctx.expjpi(ctx.mpf(2 * row * col) / size
                    + ctx.mpf((party + 1) * col * col) / 7) / ctx.sqrt(size)
         for col in range(size)] for row in range(size)
    ])
    weights = [ctx.mpf((k + party) % size) / size for k in range(size)]
    return tuple(ctx.diag([ctx.sqrt(w if bit == 0 else 1 - w) for w in weights])
                 * unitary for bit in (0, 1))


def finite_probe(copies, decimal_digits=85):
    """Compare a shield SVD with actual Eve states from a purifying experiment."""
    if copies not in (1, 2):
        raise ValueError("The finite probes use one or two copies")
    ctx = mp.clone()
    ctx.dps = decimal_digits
    amplitudes = purification_matrix(ctx, copies)
    state = amplitudes * amplitudes.H
    size = 2 ** copies
    left = local_filters(ctx, size, 0)
    right = local_filters(ctx, size, 1)
    eve = {}
    probabilities = {}
    effects = {}
    for i, j in product(range(2), repeat=2):
        branch = tensor(ctx, left[i], right[j])
        filtered = branch * amplitudes
        # Physical partial trace on AB in the basis used for the purification.
        eve[i, j] = filtered.T * filtered.conjugate()
        probabilities[i, j] = ctx.re(trace(ctx, eve[i, j]))
        effects[i, j] = tensor(ctx, left[i].H * left[i], right[j].H * right[j])

    shield_norm = trace_norm(ctx, positive_root(ctx, effects[0, 0])
                             * state * positive_root(ctx, effects[1, 1]))
    # Eve route uses only the much smaller purifying register.
    fidelity = trace_norm(ctx, positive_root(ctx, eve[0, 0]) * positive_root(ctx, eve[1, 1]))
    p00, p01, p10, p11 = (probabilities[key] for key in ((0, 0), (0, 1), (1, 0), (1, 1)))
    coherence_ceiling = ctx.sqrt(p00 * p01) + ctx.sqrt(p10 * p11) + 2 * ctx.sqrt(p01 * p10)
    mismatch = p01 + p10
    comparison = sum(eve.values(), ctx.zeros(size))
    error = mismatch + sum(trace_norm(ctx, eve[i, i] - comparison / 2) for i in (0, 1))
    block_probability_residual = max(abs(trace(ctx, effect * state) - probabilities[key])
                                     for key, effect in effects.items())
    return {
        "mass_residual": abs(sum(probabilities.values()) - 1),
        "branch_probability_residual": block_probability_residual,
        "shield_trace_norm": shield_norm,
        "eve_root_fidelity": fidelity,
        "privacy_identity_residual": abs(shield_norm - fidelity),
        "four_effect_slack": coherence_ceiling - shield_norm,
        "mismatch_probability": mismatch,
        "ccq_unhalved_error_to_actual_eve_marginal": error,
        "lower_fidelity_slack": fidelity - (1 - error) / 2,
    }


if __name__ == "__main__":
    print(json.dumps({
        "decimal_digits": 85,
        "cases": {str(n): {k: mp.nstr(v, 18) for k, v in finite_probe(n).items()}
                  for n in (1, 2)},
    }, indent=2))
