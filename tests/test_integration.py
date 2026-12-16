import json

import mlflow
import numpy as np
import pandas as pd

from src import ingestion, preprocessing, training, registry, serving
from src.common import FEATURES, TARGET, MODEL_NAME


def test_feature_engineering(students):
    x = students[FEATURES].copy()

    x.loc[0, 'Curricular units 1st sem (enrolled)'] = 0
    x.loc[1, 'Curricular units 1st sem (enrolled)'] = 4
    x.loc[1, 'Curricular units 1st sem (approved)'] = 2

    result = preprocessing.feature_engineering(x)

    assert result.shape[1] == 39
    assert pd.isna(result.loc[0, 'approval_rate_1st'])
    assert result.loc[1, 'approval_rate_1st'] == 0.5

    expected = (
        x['Curricular units 2nd sem (grade)']
        - x['Curricular units 1st sem (grade)']
    )

    np.testing.assert_allclose(
        result['grade_change'], expected
    )


def test_full_pipeline(students, tmp_path, monkeypatch):
    data = tmp_path / 'data'
    reports = tmp_path / 'reports'
    raw = data / 'raw' / 'data.csv'
    source = tmp_path / 'source.csv'

    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(ingestion, 'REPORTS', reports)
    monkeypatch.setattr(preprocessing, 'REPORTS', reports)
    monkeypatch.setattr(preprocessing, 'DATA', data)
    monkeypatch.setattr(training, 'REPORTS', reports)
    monkeypatch.setattr(training, 'RAW', raw)

    for module in (training, registry, serving):
        monkeypatch.setattr(module, 'MLFLOW_URI', uri)

    students.assign(
        Target=students[TARGET].map({
            0: 'Graduate',
            1: 'Dropout'
        })
    ).to_csv(source, sep=';', index=False)

    old_tracking = mlflow.get_tracking_uri()
    old_registry = mlflow.get_registry_uri()

    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_registry_uri(uri)

        # Extraction
        ingestion.extract(source, destination=raw)

        assert raw.exists()

        # Preparation
        parts = preprocessing.prepare(raw)

        assert sum(map(len, parts.values())) == len(students)

        for name in ('train', 'validation', 'test'):
            assert (data / 'processed' / f'{name}.csv').exists()

        quality = json.loads(
            (reports / 'quality.json').read_text(encoding='utf-8')
        )

        assert quality['rows'] == len(students)

        # Training and tracking
        result = training.train(parts, promote=True)

        assert len(result['trials']) == 6
        assert len(result['models']) == 2
        assert result['selected'] in ('logistic', 'forest')

        assert (reports / 'metrics.json').exists()
        assert (reports / 'metrics.csv').exists()

        # Model Registry
        client = mlflow.tracking.MlflowClient()

        model_version = client.get_model_version_by_alias(
            MODEL_NAME, 'champion'
        )

        assert model_version.status == 'READY'
        assert str(model_version.version) == str(result['version'])

        # Promotion
        registry.promote(result['version'])

        # Loading and prediction
        model, version = serving.load_model()

        probabilities = model.predict_proba(
            parts['test'][FEATURES]
        )[:, 1]

        assert str(version) == str(result['version'])
        assert len(probabilities) == len(parts['test'])
        assert np.all((probabilities >= 0) & (probabilities <= 1))

    finally:
        mlflow.set_tracking_uri(old_tracking)
        mlflow.set_registry_uri(old_registry)