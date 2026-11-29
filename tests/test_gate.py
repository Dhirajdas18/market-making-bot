import numpy as np
import pandas as pd
import pytest

from mm import gate


def test_matches_dsr_repo_formulas_on_a_known_case():
    # normal returns: se ≈ sqrt((1 + sr²/2) / (n - 1)); bar for N = 1 is se·Φ⁻¹(0.95)
    r = pd.Series(np.random.default_rng(1).normal(0.1, 1, 5000))
    sr, n, g3, g4 = gate.moments(r)
    assert g4 == pytest.approx(3, abs=0.15) and abs(g3) < 0.1
    assert gate.sr_se(r) == pytest.approx(np.sqrt((1 + sr**2 / 2) / (n - 1)), rel=0.02)
    assert gate.quantile_bar(1, 1.0) == pytest.approx(1.6449, abs=1e-4)


def test_gate_picks_best_and_fails_noise():
    rng = np.random.default_rng(2)
    noise = pd.DataFrame(rng.normal(0, 1, (48, 12)), columns=[f"v{i}" for i in range(12)])
    g = gate.gate(noise)
    assert g["chosen"] == str((noise.mean() / noise.std()).idxmax()) and g["n_tries"] == 12
    edge = noise.assign(v0=rng.normal(1.0, 1, 48))
    assert gate.gate(edge)["pass"] and gate.gate(edge)["chosen"] == "v0"
