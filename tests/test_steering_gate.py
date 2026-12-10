from pathlib import Path
import hashlib
import json
from math import comb

from mpmath import mp
import sympy as sp


def test_haar_qutrit_extrema_and_two_distinct_projective_thresholds():
    x, y, v = sp.symbols("x y v", real=True)

    def ordered_simplex_average(observable):
        inner = sp.integrate(observable, (y, x, (1 - x) / 2))
        return 12 * sp.integrate(inner, (x, 0, sp.Rational(1, 3)))

    low = ordered_simplex_average(x)
    high = ordered_simplex_average(1 - x - y)
    assert ordered_simplex_average(1) == 1
    assert (low, high) == (sp.Rational(1, 9), sp.Rational(11, 18))
    assert sp.solve((1 - v) / 9 - low / 3, v) == [sp.Rational(2, 3)]
    assert sp.solve(v / 3 + (1 - v) / 9 - high / 3, v) == [sp.Rational(5, 12)]
    d = sp.Integer(3)
    assert (3 * d - 1) * (d - 1)**(d - 1) / ((d + 1) * d**d) == sp.Rational(8, 27)

    # Integrate the level-set tail probabilities by inclusion-exclusion.
    ctx = mp.clone()
    ctx.dps = 75
    one = ctx.mpf(1)
    expected_min = ctx.quad(lambda t: (1 - 3 * t)**2, [0, one / 3])
    def upper_tail(t):
        return ctx.fsum((-1)**(k + 1) * comb(3, k) * max(0, 1 - k*t)**2
                        for k in range(1, 4))
    expected_max = ctx.quad(upper_tail, [0, one / 3, one / 2, one])
    assert abs(expected_min - one / 9) < ctx.mpf("1e-69")
    assert abs(expected_max - 11 * one / 18) < ctx.mpf("1e-69")


def test_steering_review_sources_are_versioned_and_frozen():
    directory = Path(__file__).resolve().parents[1] / "inputs/steering_gate"
    sources = json.loads((directory / "manifest.json").read_bytes())
    assert {record["version"] for record in sources} == {"1501.03332v3", "quant-ph/0612147v3"}
    for record in sources:
        assert record["url"].endswith(record["version"])
        for suffix, digest in (("pdf", "pdf_sha256"), ("html", "history_sha256")):
            data = (directory / (record["id"] + "." + suffix)).read_bytes()
            assert hashlib.sha256(data).hexdigest() == record[digest]



def test_werner_one_round_response_reconstructs_qutrit_assemblage():
    z = sp.symbols("z")
    upper = sp.Rational(1, 3)
    parallel = sp.integrate(z * (1 - z)**2, (z, 0, upper))
    transverse = sp.integrate((1 - z)**3 / 2, (z, 0, upper))
    visibility = 6 * (transverse - parallel)
    assert visibility == sp.Rational(43, 108)
    # Conditional output for an effect a*P, after dividing by the weight a.
    background = transverse + (upper - parallel - 2*transverse) / 3
    assert background == (2 + visibility) / 18
    assert 3*background + parallel - transverse == upper
    ctx = mp.clone()
    ctx.dps = 75
    # Independent radial variable r = sqrt(z), Haar reference amplitudes.
    one = ctx.mpf(1)
    endpoint = ctx.sqrt(one / 3)
    contrast = ctx.quad(lambda r: r*(1-r*r)**2*(1-3*r*r), [0, endpoint])
    assert abs(6*contrast - 43*one/108) < ctx.mpf("1e-69")
