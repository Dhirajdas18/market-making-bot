"""The lab's JS (src/mm/lab.js) against the Python model, on seeded cases (needs node)."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mm import quoting, sim

LAB = Path(__file__).parents[1] / "src" / "mm" / "lab.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _cases():
    rng = np.random.default_rng(7)
    return [{"s0": 100.0, "T": 1.0, "dt": 0.005, "sigma": float(rng.uniform(0.5, 3)),
             "k": float(rng.uniform(0.5, 3)), "A": float(rng.uniform(50, 200)),
             "gamma": float(rng.choice([0.01, 0.1, 0.5, 1.0])), "q_max": int(rng.integers(2, 31)),
             "seed": int(rng.integers(1, 2**31))} for _ in range(20)]


def _node(script: str):
    out = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_mulberry32_matches_js():
    got = _node(f"const MM = require({json.dumps(str(LAB))}); const r = MM.mulberry32(42);"
                "console.log(JSON.stringify(Array.from({length: 5}, r)));")
    assert np.array_equal(got, sim.mulberry32(42, 5))


def test_quotes_match_python():
    cases = _cases()
    js = _node(f"const MM = require({json.dumps(str(LAB))}); const C = {json.dumps(cases)};"
               "console.log(JSON.stringify(C.map((c) => ({as: MM.asQuotes(100, 3, c.gamma, c.sigma,"
               " 0.4, c.k), g: MM.glftExact(c.q_max, c.gamma, c.sigma, c.A, c.k, 0.4)"
               ".map((a) => a.map((x) => isFinite(x) ? x : null))}))));")
    for c, j in zip(cases, js, strict=True):
        assert np.allclose(j["as"], quoting.as_quotes(100, 3, c["gamma"], c["sigma"], 0.4, c["k"]),
                           rtol=0, atol=1e-9)
        b, a = quoting.glft_exact(c["q_max"], c["gamma"], c["sigma"], c["A"], c["k"], 0.4)
        for side_js, side_py in zip(j["g"], (b, a), strict=True):
            fin = np.isfinite(side_py)
            assert [x is None for x in side_js] == list(~fin)
            assert np.allclose(np.array(side_js, dtype=float)[fin], side_py[fin], rtol=0, atol=1e-7)


@pytest.mark.parametrize("strategy", sim.STRATEGIES)
def test_one_path_simulation_matches_python(strategy):
    cases = _cases()[:5]
    js = _node(f"const MM = require({json.dumps(str(LAB))}); const C = {json.dumps(cases)};"
               f"console.log(JSON.stringify(C.map((c) => MM.simulate({json.dumps(strategy)}, c, 2,"
               " c.seed).profit)));")
    for c, prof in zip(cases, js, strict=True):
        u = sim.mulberry32(c["seed"], sim.steps(c) * 2 * 3).reshape(sim.steps(c), 2, 3)
        assert np.allclose(prof, sim.simulate(strategy, c, u)["profit"], rtol=0, atol=1e-6)


def test_lab_rejects_bad_inputs():
    bad = [{"q_max": 2.5}, {"q_max": 0}, {"q_max": 31}, {"gamma": -1}, {"sigma": float("nan")}]
    base = {"gamma": 0.1, "sigma": 2, "k": 1.5, "A": 140, "q_max": 10, "seed": 7}
    js = _node(f"const MM = require({json.dumps(str(LAB))}); const B = {json.dumps(base)};"
               f"const X = {json.dumps(bad).replace('NaN', 'null')};"
               "console.log(JSON.stringify([MM.validParams(B),"
               " ...X.map((x) => MM.validParams(Object.assign({}, B, x,"
               " x.sigma === null ? {sigma: NaN} : {})))]));")
    assert js == [True, False, False, False, False, False]
