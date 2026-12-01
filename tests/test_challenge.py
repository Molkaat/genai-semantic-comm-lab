from semcomlab import challenge
from semcomlab.models import ImageJSCC


def test_score_runs_and_reports_fields():
    s = challenge.score(ImageJSCC(k=challenge.K))
    assert set(s) >= {"mean_psnr", "mean_acc", "mean_papr_db", "params", "valid"}
    assert s["valid"]


def test_wrong_budget_is_flagged_invalid():
    assert not challenge.score(ImageJSCC(k=16))["valid"]
