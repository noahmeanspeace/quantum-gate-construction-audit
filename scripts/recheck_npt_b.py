"""Rebuild workflow B evidence. Use --refresh-sources to repeat the public GETs."""
import argparse
import csv
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from scipy import sparse
import sympy as sp

from scripts.npt_exact_projections import coherent_code_search, coordinate_pt_search, reverse_block_search
from scripts.search_copies import run_search
from scripts.sync_npt_v1 import verify
from src.audit_npt_2611_34921 import certify, partial_transpose, state_spectra
from src.npt_diagram import certificate, gram_cross_check


def write_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as f:
        staging = Path(f.name)
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
    try:
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def refresh_sources(inputs):
    sources = {
        "npt_history.html": "abs/2611.34921",
        "npt_v1_source.tar.gz": "src/2611.34921v1",
        "npt_v1.pdf": "pdf/2611.34921v1",
        "npt_vollbrecht_wolf_v1.tar.gz": "src/quant-ph/0201103v1",
        "npt_vollbrecht_wolf_v1.pdf": "pdf/quant-ph/0201103v1",
    }
    checked = {}
    for name, suffix in sources.items():
        url = "https://arxiv.org/" + suffix
        with urlopen(url, timeout=35) as response:
            payload = response.read()
            checked[name] = dict(url=url, final_url=response.geturl(), status=response.status,
                                 bytes=len(payload), sha256=sha256(payload).hexdigest())
        if name == "npt_history.html":
            versions = re.findall(r"<strong>\[(v\d+)\]</strong>", payload.decode())
            if versions != ["v1"]:
                raise ValueError(f"Version history changed. Review new submission: {versions}")
        if payload != (inputs / name).read_bytes():
            raise ValueError(f"Public response differs from frozen {name}; retain both for review")
    write_json(inputs / "npt_b_recheck.json", dict(
        checked_utc=datetime.now(timezone.utc).isoformat(), history_versions=versions, files=checked))


def activation():
    """Exact Vollbrecht--Wolf extremal PPT activator for this particular rho."""
    d = 8
    ident = sparse.eye(d*d, dtype=np.int64, format="csr")
    swap = ident[np.arange(d*d).reshape(d, d).T.ravel()]
    cup = sparse.csr_matrix(np.eye(d, dtype=np.int64).reshape(-1, 1))
    cap = cup @ cup.T
    state = 23*ident - 3*swap
    # Pair order (A1,B1,A2,B2). 40320 sigma is integral in this basis.
    scaled = (9*sparse.kron(ident-swap, cap, format="csr")
              + sparse.kron(ident+swap, 8*ident-cap, format="csr"))
    scale = int(scaled.trace())
    if scale != 40320:
        raise ArithmeticError("Activator normalization")
    pt = partial_transpose(scaled, [1, 3])
    # Cubic annihilator and physical trace powers certify the complete inertia.
    if (pt @ (pt-16*sparse.eye(4096, dtype=np.int64)) @
            (pt-144*sparse.eye(4096, dtype=np.int64))).nnz:
        raise ArithmeticError("PPT spectral identity")
    tr1, tr2 = int(pt.trace()), int((pt @ pt).trace())
    r144, remainder = divmod(tr2 - 16*tr1, 144*(144-16))
    r16, remainder2 = divmod(tr1 - 144*r144, 16)
    if remainder or remainder2 or min(r144, r16, 4096-r144-r16) < 0:
        raise ArithmeticError("Activator multiplicities")

    # Bell projections on A0:A1 and B0:B1 give a joint amplitude 1/d.
    # Contract the input against every first-pair index of sigma.
    coo = scaled.tocoo()
    weights = np.asarray(state[coo.row//64, coo.col//64]).ravel()
    out = sparse.csr_matrix((coo.data*weights, (coo.row % 64, coo.col % 64)), shape=(64,64))
    trace = int(out.trace())
    fidelity = Fraction(int((cup.T @ out @ cup)[0, 0]), d*trace)
    success = Fraction(trace, d**2 * 1448 * scale)
    # For an independent, dimension-four test, compress onto local letters 0 and 1
    # and partially transpose the compression. Its antisymmetric vector has norm sqrt(2).
    ids = [0, 1, 8, 9]
    small = out[ids][:, ids].toarray().reshape(2, 2, 2, 2)
    small_pt = small.transpose(0, 3, 2, 1).reshape(4, 4)
    v = np.array([0, 1, -1, 0])
    expectation = Fraction(int(v @ small_pt @ v), 2*trace)
    projected_trace = int(np.trace(small_pt))
    bell = np.array([1, 0, 0, 1])
    qubit_fidelity = Fraction(int(bell @ small.reshape(4, 4) @ bell), 2*projected_trace)
    if fidelity <= Fraction(1,d) or expectation >= 0:
        raise ArithmeticError("Activation filter failed")
    return dict(source="quant-ph/0201103v1", sector_weights=["1/10","0","0","9/10"],
                sigma_scale=scale, sigma_pt_spectrum_scaled={
                    "0": 4096-r144-r16, "16": r16, "144": r144},
                bell_filter_probability=str(success), normalized_isotropic_fidelity=str(fidelity),
                excess_over_one_eighth=str(fidelity-Fraction(1,8)),
                normalized_output_pt_expectation=str(expectation),
                two_letter_projection_probability_given_filter=str(Fraction(projected_trace, trace)),
                two_qubit_conditional_Bell_fidelity=str(qubit_fidelity))


def recurrence_certificate():
    """Enumerate two isotropic Bell-label pairs under the bilateral XOR protocol."""
    f = sp.Symbol("F")
    q = (1-f)/3
    labels = {(0, 0): f, (0, 1): q, (1, 0): q, (1, 1): q}
    keep = target = 0
    for (x1, z1), p1 in labels.items():
        for (x2, z2), p2 in labels.items():
            if x1 == x2:
                keep += p1*p2
                if x1 == 0 and z1 == z2:
                    target += p1*p2
    gain = sp.factor(target-f*keep)
    if sp.expand(gain-(1-f)*(2*f-1)*(4*f-1)/9) != 0:
        raise ArithmeticError("Bilateral parity gain does not factor")
    return dict(acceptance=str(sp.factor(keep)), kept_Bell_mass=str(sp.factor(target)),
                acceptance_times_fidelity_gain=str(gain), fidelity_fixed_points=["1/4", "1/2", "1"],
                sharp_SEP_fidelity_from_uniform_bound="1/2")


def finite_replay(root, tex):
    block = certify(tex)
    old = json.loads((root / "results/npt_finite_certificate.json").read_bytes())
    bounds = []
    for record in (block, old):
        for op in record["psd"].values():
            for b in op["blocks"]:
                bounds.append(float(b.pop("mp_eigen_residual_inf")))
    if block != old or max(bounds) >= 1e-52:
        raise ArithmeticError("Finite block replay disagrees with legacy results")
    diag = certificate(tex)
    if diag != json.loads((root / "results/npt_diagram.json").read_bytes()):
        raise ArithmeticError("Exact diagram replay disagrees")
    for key, name in (("plus","J_plus_Q"), ("minus","J_minus_Q"), ("gamma","Q_Gamma_in")):
        item = block["psd"][key]
        if diag["operators"][name]["inertia"] != {
            "positive": item["rank"], "negative": item["negative"], "zero": item["nullity"],
        }:
            raise ArithmeticError(f"Independent physical inertia differs at {name}")
    return dict(tex_sha256=block["tex_sha256"], state=state_spectra(),
                Q_dimension=block["dimension"], Q_hermitian=block["Q_hermitian"],
                kernel=block["eq_2d"], kernel_is_exactly_cup_image=diag["eq_2d"]["kernel_equals_input_image"],
                inertia={k: v["inertia"] for k,v in diag["operators"].items()},
                smallest_positive={k:v["first_positive"] for k,v in block["psd"].items()},
                integer_coefficients=block["m_pi_lexicographic"],
                largest_block_numeric_residual=max(bounds), gram_replay=gram_cross_check(diag))


def legacy_search_replay(root):
    rows, stats = run_search()
    with (root / "results/npt_projection_search.csv").open(newline="", encoding="utf-8") as f:
        saved = list(csv.DictReader(f))
    if len(rows) != len(saved):
        raise ArithmeticError("Legacy search count differs")
    largest_change = 0.
    for row, old in zip(rows, saved, strict=True):
        for key, value in row.items():
            if value is None:
                if old[key] != "":
                    raise ArithmeticError("Unexpected PT value")
            elif isinstance(value, int):
                if value != int(old[key]):
                    raise ArithmeticError("Projection indices differ")
            else:
                delta = abs(float(old[key]) - value)
                if not isfinite(delta):
                    raise ArithmeticError(f"Nonfinite projection comparison in {key}")
                largest_change = max(largest_change, delta)
    if not largest_change < 1e-12:
        raise ArithmeticError("Legacy numerical projection replay differs")
    return dict(**stats, rows_compared=len(rows), max_absolute_csv_change=largest_change)


def run(root):
    inputs = root / "inputs"
    refresh = json.loads((inputs / "npt_b_recheck.json").read_bytes())
    for name, response in refresh["files"].items():
        data = (inputs / name).read_bytes()
        if sha256(data).hexdigest() != response["sha256"] or len(data) != response["bytes"]:
            raise ValueError(f"Frozen source changed: {name}")
    if verify(inputs) != 9:
        raise ValueError("Incomplete v1 archive")
    finite = finite_replay(root, (inputs / "npt_v1_paper.tex").read_bytes())
    return dict(source_recheck=refresh, finite=finite, finite_copy_controls=legacy_search_replay(root),
                full_alphabet_coordinate_PT=[coordinate_pt_search(n) for n in (2,3)],
                directed_reverse_block=[reverse_block_search(n) for n in (1,2,3)],
                coherent_Eq4=[coherent_code_search(n) for n in (2,3)], activation=activation(),
                two_qubit_recurrence=recurrence_certificate(),
                general_n=dict(method="analytic implication from the exact finite certificate",
                               source_lines=[[204,234],[235,264],[317,381],[444,508],[384,405],[63,73]],
                               human_audit="docs/npt_copies.md",
                               fidelity_upper="(1+sqrt(2))/4", formal_proof_replayed=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-sources", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.refresh_sources:
        refresh_sources(root / "inputs")
    write_json(root / "results/npt_b_evidence.json", run(root))
