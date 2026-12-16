import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from src.common import FEATURES, TARGET
from src.ingestion import extract
from src.preprocessing import load, split, validate_features
from src.training import candidates, fit_candidate, metrics
from src.drift import simulate


def test_extract_local(tmp_path, monkeypatch, students):
    monkeypatch.setattr('src.ingestion.REPORTS', tmp_path)
    source = tmp_path / 'source.csv'
    output = tmp_path / 'raw.csv'
    students.assign(Target=students[TARGET].map({0: 'Graduate', 1: 'Dropout'})).to_csv(source, sep=';', index=False)
    extract(source, destination=output)
    assert source.read_bytes() == output.read_bytes()
    assert (tmp_path / 'extraction.json').exists()
    assert len(load(output)) == len(students)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract(tmp_path / 'missing.csv', destination=tmp_path / 'out.csv')


def test_target_mapping(tmp_path, students):
    students.loc[0, TARGET] = 0
    frame = students.assign(Target=students[TARGET].map({0: 'Graduate', 1: 'Dropout'}))
    frame.loc[0, TARGET] = 'Enrolled'
    file = tmp_path / 'data.csv'
    frame.to_csv(file, sep=';', index=False)
    assert load(file).loc[0, TARGET] == 0


def test_invalid_schema(students):
    with pytest.raises(ValueError):
        validate_features(students[FEATURES[:-1]])


def test_invalid_grade(students):
    frame = students[FEATURES].copy()
    frame.loc[0, 'Curricular units 1st sem (grade)'] = 25
    with pytest.raises(ValueError):
        validate_features(frame)


def test_missing_values(students):
    frame = students[FEATURES].copy()
    frame.iloc[0, 0] = float('nan')
    assert pd.isna(validate_features(frame).iloc[0, 0])
    with pytest.raises(ValueError):
        validate_features(frame, allow_missing=False)


def test_split(students):
    parts = split(students)
    assert [len(parts[k]) for k in ('train','validation','test')] == [72, 24, 24]
    assert not set(parts['train'].index) & set(parts['test'].index)
    assert not set(parts['validation'].index) & set(parts['test'].index)
    assert not set(parts['train'].index) & set(parts['validation'].index)


def test_fit_both_families(students):
    parts = split(students)
    for family in ('logistic', 'forest'):
        estimator = next(e for f, p, e in candidates() if f == family)
        model, result = fit_candidate(estimator, parts['train'], parts['validation'])
        assert 0 <= result['f1'] <= 1
        assert model.predict_proba(parts['test'][FEATURES]).shape == (24, 2)


def test_unseen_category(students):
    parts = split(students)
    model, _ = fit_candidate(LogisticRegression(), parts['train'], parts['validation'])
    sample = parts['test'][FEATURES].copy()
    sample['Course'] = 9999
    assert len(model.predict(sample)) == len(sample)


def test_metrics():
    import numpy as np
    assert metrics([0, 1], np.array([0.1, 0.9]))['f1'] == 1


def test_drift(students):
    original = students[FEATURES]
    shifted = simulate(original)
    assert shifted['Curricular units 2nd sem (grade)'].mean() < original['Curricular units 2nd sem (grade)'].mean()
    assert shifted['Age at enrollment'].equals(original['Age at enrollment'])
