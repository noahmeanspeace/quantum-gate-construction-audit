import hashlib
import json
import sys
import tarfile
from itertools import permutations, product
from pathlib import Path

import pytest
import sympy as sp

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src import npt_diagram as nd


@pytest.fixture(scope="module")
def result():
    tex = (PROJECT / "inputs/npt_v1_paper.tex").read_bytes()
    return nd.certificate(tex)


def test_v1_input_and_persisted_certificate(result):
    with tarfile.open(PROJECT / "inputs/npt_v1_source.tar.gz") as archive:
        source = archive.extractfile("paper.tex").read()
    digest = hashlib.sha256(source).hexdigest()
    assert result["source_tex_sha256"] == digest == (
        "56efbdf9de4cb86b331243630b83c9e5adbf1a107b39ceafea4f5dbbf6da7d35"
    )
    assert result["m"] == [
        88, 77, 16, 24, 24, 16, 380, 40, -288, 128, -525, 760,
        -288, -525, 884, -876, 612, -756, 128, 760, -876, 2060, -756, -172,
    ]
    assert result == json.loads((PROJECT / "results/npt_diagram.json").read_bytes())


def test_row_to_column_convention_on_all_diagrams():
    # Assign each source row a distinct color. The permutation and its prescribed
    # partial transpose then have an unambiguous delta pattern, including 3-cycles.
    for wall, diagram_set in ((0, nd.permutation_basis(0)), (1, nd.permutation_basis(1))):
        for p, diag in zip(permutations(range(4)), diagram_set, strict=True):
            row = list(range(4))
            col = [p.index(i) for i in range(4)]
            row[wall], col[wall] = col[wall], row[wall]
            values = row + col
            assert all(values[i] == values[j] for i, j in diag)
            assert sum(all(values[i] == values[j] for i, j in b) for b in diagram_set) == 1


def test_choi_from_maps_on_all_binary_matrix_entries(result):
    basis = nd.permutation_basis(1)
    j = [(b, c) for b, c in zip(basis, result["J_unscaled_coefficients"]) if c]
    for v in product(range(2), repeat=8):
        i, j_in, k, l, a, b_in, c, e = v
        alice = 5 * (i == a and k == c) - 3 * (k == a and c == i)
        bob = 18 * (j_in == b_in and l == e) + 37 * (l == j_in and e == b_in)
        assert sum(s for diagram, s in j if all(v[u] == v[w] for u, w in diagram)) == alice * bob


def test_products_gram_and_limit():
    a = nd.DiagramAlgebra.build(wall=1, d=8)
    unit = sp.eye(24)[:, 0]
    assert a.left(unit) == sp.eye(24)
    assert a.trace[0] == 8**4 and a.gram.is_positive_definite
    # At d=1 every equality holds and every loop has one label.
    collapsed = nd.DiagramAlgebra.build(wall=1, d=1)
    assert collapsed.gram == sp.ones(24)
    for i, b in enumerate(a.basis):
        assert a.left(sp.eye(24)[:, i])[:, 0] == sp.eye(24)[:, i]
        adjoint = nd.transpose_sites(b, range(4))
        idx, scale = a.products[a.basis.index(adjoint)][i]
        assert scale * a.trace[idx] == a.gram[i, i]
        assert all(s == 1 for _, s in collapsed.products[i])


@pytest.mark.parametrize(("key", "positive", "zero"), [
    ("J_plus_Q", 4096, 0), ("J_minus_Q", 4032, 64), ("Q_Gamma_in", 4096, 0),
])
def test_inertia_trace_and_factor_signs(result, key, positive, zero):
    op = result["operators"][key]
    assert op["inertia"] == dict(positive=positive, zero=zero, negative=0)
    roots_regular = roots_physical = trace = 0
    for f in op["factors"]:
        c = f["coefficients_descending"]
        degree = len(c) - 1
        roots_regular += degree * f["regular_exponent"]
        roots_physical += degree * f["physical_exponent"]
        trace -= c[1] * f["physical_exponent"]
        if c == [1, 0]:
            assert f["real_roots"] == [dict(interval=["0", "0"], sign="zero")]
            assert f["physical_exponent"] == zero
        else:
            # Alternating nonzero coefficients exclude all x <= 0 by substitution.
            assert all((-1)**k * value > 0 for k, value in enumerate(c))
            assert all(sp.Rational(r["interval"][0]) > 0 for r in f["real_roots"])
    assert (roots_regular, roots_physical, trace) == (24, 4096, op["physical_trace_scaled"])


def test_full_kernel_and_single_integer_perturbation(result):
    alg = nd.DiagramAlgebra.build(wall=1, d=8)
    eq = result["eq_2d"]
    image = sp.Matrix(list(map(sp.Rational, eq["input_projector"])))
    minus = result["operators"]["J_minus_Q"]
    assert [str(v) for v in image] == minus["kernel_projector"]
    assert image[6] == sp.Rational(1, 8) and sum(image) == image[6]
    assert eq["input_projector_rank"] == 64 and eq["kernel_equals_input_image"]
    assert eq["residual_zero"] and eq["scaled_operator_times_input_projector"] == ["0"] * 24
    # Change the first printed coefficient 88 -> 89 and the whole image becomes negative.
    broken = sp.Matrix(minus["coefficients"])
    broken[0] -= 1
    assert alg.left(broken) * image == -image
