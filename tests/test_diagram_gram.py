import json
import sys
from decimal import Decimal
from pathlib import Path

import sympy as sp

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src import npt_diagram as nd


def test_closed_network_forms_and_80_digit_spectra():
    result = json.loads((PROJECT / "results/npt_diagram.json").read_bytes())
    for key, op in result["operators"].items():
        alg = nd.DiagramAlgebra.build(wall=int(key != "Q_Gamma_in"), d=8)
        g, h = nd.gram_pencil(key, result["m"], 8)
        assert sp.Matrix(g) == alg.gram
        assert sp.Matrix(h) == alg.gram * alg.left(op["coefficients"])
    replay = nd.gram_cross_check(result, dps=80)
    saved = json.loads((PROJECT / "results/npt_diagram_gram.json").read_bytes())
    for record in (replay, saved):
        assert record["decimal_precision"] == 80 and set(record["operators"]) == set(result["operators"])
        for metrics in record["operators"].values():
            assert metrics["checked_regular_eigenvalues"] == 24
            assert metrics["checked_physical_dimension"] == 4096
            for metric in ("absolute_eigenpair_residual_inf", "max_absolute_scaled_root_error",
                           "max_absolute_physical_multiplicity_error"):
                assert 0 <= Decimal(metrics[metric]) < Decimal("1e-65")


def test_printed_table_count_is_independent_of_spectral_reduction():
    data = json.loads((PROJECT / "results/npt_diagram.json").read_bytes())
    rows = data["table_I_size_and_count"]
    assert rows == [[1, 56], [3, 336], [6, 280], [22, 8], [42, 28]]
    assert sum(size * count for size, count in rows) == 8**4
