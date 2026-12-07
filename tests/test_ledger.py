import tempfile
from pathlib import Path
from arsmr.ml.ledger import PRIOR_TRIALS, n_trials, p_two_sided, record_primary


def _metrics(t, n=279):
    return {"survivorship_filter_active": True,
            "diagnostics": {"vol_neutral": {"ic": {"model": {"t_stat_nonoverlap": t, "n_nonoverlap": n}}}}}


def test_ledger_counts_looks_and_adjusts():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "exp.jsonl"
        assert n_trials(path) == PRIOR_TRIALS
        r1 = record_primary(path, _metrics(2.5), 14, ["a", "b"])
        assert r1["total_looks_so_far"] == PRIOR_TRIALS + 1
        assert abs(r1["p_bonferroni"] - min(1, r1["p_raw"] * (PRIOR_TRIALS + 1))) < 1e-3
        assert r1["reading"] == "does NOT survive correction"       # t=2.5 is NOT enough after ~9 looks
        r2 = record_primary(path, _metrics(5.0), 14, ["a", "b"])
        assert r2["total_looks_so_far"] == PRIOR_TRIALS + 2 and r2["reading"] == "survives correction"
        assert p_two_sided(0.0, 100) > 0.99
