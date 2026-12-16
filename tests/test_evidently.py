import pytest
from src.common import FEATURES
from src.drift import report, simulate


def test_evidently_report(students, tmp_path, monkeypatch):
    pytest.importorskip('evidently')
    monkeypatch.setattr('src.drift.REPORTS', tmp_path)
    reference = students[FEATURES]
    summary = report(reference, simulate(reference))
    assert 'dataset_drift' in summary
    assert (tmp_path / 'drift.html').exists()
