import json

import numpy as np

from mm import reports


def test_check_refuses_a_second_run(tmp_path, monkeypatch):
    monkeypatch.setattr(reports, "RUNS", tmp_path)
    (tmp_path / "check.json").write_text(json.dumps({"ran": "2026-11-29T00:00:00+00:00",
                                                     "printed": {"BTCUSDT x": "saved"}}))

    def boom(*a, **k):
        raise AssertionError("must not recompute")

    monkeypatch.setattr(reports, "run_variants", boom)
    out = reports.check_report(tmp_path)
    assert out["BTCUSDT x"] == "saved" and "not run again" in out["already run"]


def test_block_bootstrap_p():
    rng = np.random.default_rng(0)
    assert reports.block_bootstrap_p(rng.normal(1.0, 1, 60)) < 0.01
    assert reports.block_bootstrap_p(rng.normal(0.0, 1, 60)) > 0.05
    assert reports.block_bootstrap_p(rng.normal(-1.0, 1, 60)) > 0.5
