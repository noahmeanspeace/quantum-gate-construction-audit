from pathlib import Path

import sympy as s
from src.ppt2_pencil import pencil_certificate, read_pencil


def test_full_spark_certificate_from_original_equations():
    source = Path(__file__).resolve().parents[1] / "inputs/family272/preprint/build/source/sections/certificate.tex"
    ms = read_pencil(source)
    assert ms[0].T * ms[0] == 36*s.eye(4)
    assert all(a.T*b == b.T*a for a in ms for b in ms)
    data = pencil_certificate(source)
    assert data["degree"] == data["cyclic_monomial_rank"] == 20
    assert data["quartic_residual_nonzeros"] == sum(data["commutator_nonzeros"]) == 0
    assert [v["factor_degrees"] for v in data["specializations"].values()] == [[20],[1,2,17],[1,19]]
    assert all(v["squarefree"] for v in data["specializations"].values())
    assert s.Matrix(data["quadratic_trace_gram_mod_41"]).det() % 41 == data["quadratic_trace_gram_det_mod_41"] == 2
