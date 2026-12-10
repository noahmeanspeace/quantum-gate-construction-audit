"""Reproduce the audit offline with python -m scripts.sync_ppt2_audit."""
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

import mpmath
import numpy as np
import sympy as sp

from .sync_ppt2_family272 import BASE, verify
from src.audit_ppt2_fam272 import (channel_checks, choi, direct_maps, embeddings,
                                   exact_channel_certificate, exact_state_probe, integer_pair,
                                   paper_blocks, point_diagnostics, purification_probe,
                                   rank_minor, rational_geometry)


ROOT = BASE.parents[1]


def attachment_replay():
    recorded = BASE / "preprint/verification"
    checks = {}
    with tempfile.TemporaryDirectory(prefix="ppt2_replay_", dir=ROOT / "results") as tmp:
        for program, filename in [("exact_certificate", "certificate-output.txt"),
                                  ("combinatorics_exact_checks", "combinatorics_exact_checks.json"),
                                  ("gadget_exact_check", "gadget_exact_check.json")]:
            script = Path(tmp) / (program + ".py")
            shutil.copyfile(recorded / script.name, script)
            process = subprocess.run([sys.executable, "-I", "-B", str(script)], cwd=tmp,
                                     capture_output=True, timeout=90, check=True)
            got = process.stdout
            if program == "combinatorics_exact_checks":
                got = (Path(tmp) / filename).read_bytes()
            expected = (recorded / filename).read_bytes()
            canonical = got.replace(b"\r\n", b"\n")
            if canonical != expected:
                raise ValueError(f"Attachment output mismatch: {program}")
            checks[program] = {"exit": process.returncode, "expected_file": filename,
                               "match_after_crlf_to_lf": True, "sha256_lf": hashlib.sha256(canonical).hexdigest()}
    return checks


def formal_coverage():
    directory = BASE / "lean/ComparatorChallenges"
    checks = {}
    for suffix in ("Pair", "Channel"):
        path = directory / ("DimensionTen" + suffix)
        descriptor = json.loads(path.with_suffix(".json").read_text())
        name = descriptor["theorem_names"][0].split(".")[-1]
        solution = BASE / "lean" / (descriptor["solution_module"].replace(".", "/") + ".lean")
        def signature(file):
            source = file.read_text(encoding="utf8")
            declaration = re.search(rf"theorem {name}\s*:(.*?)\s*:=(?=\s*(?:by\b|⟨))", source, re.S)
            if declaration is None:
                raise ValueError(f"Missing {name} declaration in {file}")
            return " ".join(declaration[1].split())
        comparator_type = signature(path.with_suffix(".lean"))
        if comparator_type != signature(solution):
            raise ValueError(name + " declaration differs")
        checks[suffix] = {**descriptor, "matching_declaration_text": comparator_type}
    return {"selected": checks, "key_theorem_selected": False,
            "additional_key_source": "OAI.InformationTheory.DimensionTen.StateKey",
            "additional_key_model": "finite total terminal readouts and their trace-norm closure",
            "lean_toolchain": (BASE / "lean/lean-toolchain").read_text().strip(),
            "workflow_c_method": "source declarations, solution imports and publisher scope; no kernel execution"}


def audit():
    frozen = verify()
    blocks = paper_blocks((BASE / "preprint/build/source/sections/certificate.tex").read_text(encoding="utf8"))
    numerator, z, pair = integer_pair(blocks)
    f, coords, geometry = rational_geometry(blocks, numerator)
    for key in ("low_monomials_basis", "all_minors_zero_in_field", "all_100_kernel_components_zero_in_field",
                "kernel_vectors_independent"):
        if not geometry[key]:
            raise ValueError(key)
    geometry["monic_f_descending"] = [str(c) for c in f.all_coeffs()]
    geometry["t2_t3_in_t1_descending"] = [[str(c) for c in h.all_coeffs()] for h in coords]
    phi1, phi2 = direct_maps(blocks)
    composite = np.einsum("abij,ijuv->abuv", phi1, phi2, optimize=True)
    pair["independent_choi_relative_frobenius"] = float(np.linalg.norm(choi(composite)-z) / np.linalg.norm(z))
    pair["rank_minor"] = rank_minor(numerator)
    sym, _, _ = embeddings()
    exact_probe = exact_state_probe(numerator, np.diag(sym.T@sym))
    e = sp.Symbol("e", nonnegative=True)
    # The crossing for eta=2e must satisfy 1-4e >= 0 before squaring.
    crossings = [r for r in sp.solve((1-4*e)**2 - 4*e*(1-e), e) if 0 <= r <= sp.Rational(1, 4)]
    if len(crossings) != 1:
        raise ValueError("Ambiguous scalar crossing")
    e_star, = crossings
    return {"primary_revision": frozen["revisions"]["openai/math"],
            "software": {"python": platform.python_version(), "numpy": np.__version__,
                         "sympy": sp.__version__, "mpmath": mpmath.__version__},
            "archive_files": len(frozen["files"]), "attachment_replay": attachment_replay(),
            "d10_geometry_exact": geometry, "d10_geometry_numeric": point_diagnostics(blocks, f, coords),
            "d10_pair": pair, "d21_channel": channel_checks(phi1, phi2, z),
            "d21_exact": exact_channel_certificate(blocks, numerator),
            "key_rate": {"scope": "Definitions 4.1 and 5.1, completed on actual input",
                         "rate": "0", "uniform_bit_unhalved_norm_gap": str(2*e_star),
                         "trace_distance_gap": str(e_star), "endpoint_fidelity": str((1-2*e_star)/2),
                         "state_probe_exact": exact_probe, "state_probe_purification": purification_probe(phi1, phi2),
                         "independent_analysis": "docs/key_rate_independent.md"},
            "formal": formal_coverage()}


if __name__ == "__main__":
    report = audit()
    output = ROOT / "results/ppt2_family272.json"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", newline="\n", dir=output.parent,
                                     prefix="ppt2_", suffix=".tmp", delete=False) as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(output)
    print(output)
