import json
from pathlib import Path

import numpy as np
import sympy as sp

from src.audit_ppt2_fam272 import paper_blocks
from src.channel_normalization import make_filtered_units, normalization_certificate


def test_same_dimension_channel_pair_from_frozen_source():
    root = Path(__file__).resolve().parents[1]
    source = root / "inputs/family272/preprint/build/source/sections/certificate.tex"
    cert = normalization_certificate(paper_blocks(source.read_text(encoding="utf8")))
    stored = json.loads((root / "results/channel_normalization.json").read_bytes())
    for name in ("D_block", "W_HW", "D_exact_ldl_pivots", "W_HW_exact_ldl_pivots"):
        assert cert[name] == stored[name]
    assert cert["D_support"] == list(range(6))
    assert len(cert["D_exact_ldl_pivots"]) == 6
    assert len(cert["W_HW_exact_ldl_pivots"]) == 10
    assert all(sp.Rational(p) > 0 for p in cert["D_exact_ldl_pivots"] + cert["W_HW_exact_ldl_pivots"])
    assert cert["trace_H"] == "130208350782"
    assert max(map(float, cert["identity_residuals_85_digits"])) < 1e-75
    numeric = cert["all_unit_checks_float64"]
    assert max(numeric["tp_max_abs"]) < 1e-12
    assert min(numeric["min_choi_eigenvalue"] + numeric["min_output_pt_eigenvalue"]) > -1e-12
    assert numeric["relative_recovered_choi_residual"] < 1e-12


def test_matrix_unit_filter_has_correct_complex_conjugations():
    a = np.array([[1, 2j], [3+1j, 4]])
    b = np.array([[1j, 2], [-3, 1-1j]])
    units = np.eye(4).reshape(2, 2, 2, 2)
    got = make_filtered_units(units, a, b)
    for i, j in np.ndindex(2, 2):
        v = b @ a
        np.testing.assert_allclose(got[i, j], np.outer(v[:, i], v[:, j].conj()))

