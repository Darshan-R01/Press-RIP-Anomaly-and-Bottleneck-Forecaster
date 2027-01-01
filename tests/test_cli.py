import pandas as pd

from press_rip.cli import main


def test_cli_generate_train_score(tmp_path):
    data, model = tmp_path / "d.csv", tmp_path / "m"
    assert main(["generate", "--out", str(data)]) == 0
    assert main(["train", "--data", str(data), "--model-dir", str(model)]) == 0
    raw = pd.read_csv(data).iloc[420:520].drop(columns=["true_fault", "glitch"])
    raw.to_csv(tmp_path / "new.csv", index=False)
    out = tmp_path / "scored.csv"
    assert main(["score", "--model", str(model / "bundle.joblib"), "--input", str(tmp_path / "new.csv"),
                 "--out", str(out)]) == 0
    assert "recommendation" in pd.read_csv(out).columns


def test_cli_reports_bad_input(tmp_path):
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "bad.csv", index=False)
    assert main(["train", "--data", str(tmp_path / "bad.csv"), "--model-dir", str(tmp_path / "m")]) == 2
