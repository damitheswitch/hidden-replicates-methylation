"""Verify the aggregate-only example against a simulated run and failure cases."""
from pathlib import Path
import runpy

import pandas as pd
import pytest

from methylaudit import relationship_groups


ROOT = Path(__file__).resolve().parents[1]
render = runpy.run_path(str(ROOT / "examples/report_folds.py"))["render"]


def test_example_matches_preview(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["end_to_end.py", str(tmp_path)])
    runpy.run_path(str(ROOT / "examples/end_to_end.py"))
    folds = pd.read_csv(tmp_path / "3_groups_and_folds.csv", dtype=str)
    pairs = pd.read_csv(tmp_path / "2_reviewed_pairs.csv", dtype=str)
    report = render(folds, pairs, simulated=True)
    assert report == (ROOT / "examples/donor_report.md").read_text(encoding="utf8")
    assert "150 / 180" in report and "T000" not in report
    with pytest.raises(ValueError, match="primary policy"):
        render(folds.assign(donor_group="44"), pairs)
    with pytest.raises(ValueError, match="fold"):
        render(folds.assign(fold=""), pairs)


@pytest.mark.parametrize("decision", ["confirmed", "unreviewed", "unresolved"])
def test_attention_for_crossings(decision):
    records = pd.DataFrame(dict(dataset_id=["a", "b"], sample_id=["01", "02"],
                                partition=["train", "bench"]))
    pairs = pd.DataFrame([dict(dataset_a="a", dataset_b="b", sample_a="01", sample_b="02",
                               disposition=decision, evidence="correlation_candidate")])
    folds = relationship_groups(records, pairs).assign(fold=[0, 1])
    if decision == "confirmed":
        result = render(folds, pairs)
        assert "Documented donor groups crossing folds | 1" in result
    else:
        with pytest.warns(UserWarning):
            result = render(folds, pairs)
        assert "Additional candidate groups crossing folds | 1" in result
    assert "Review needed" in result and "Supplied data" in result
