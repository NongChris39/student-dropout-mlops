from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from src.common import FEATURES
from src.preprocessing import split
from src.training import fit_candidate
from src.serving import create_app


def test_api(students, tmp_path, monkeypatch):
    monkeypatch.setenv('PREDICTIONS_PATH', str(tmp_path / 'predictions.jsonl'))
    parts = split(students)
    model, _ = fit_candidate(LogisticRegression(), parts['train'], parts['validation'])
    with TestClient(create_app(lambda: (model, 'test'))) as client:
        assert client.get('/health').json()['model_version'] == 'test'
        response = client.post('/predict', json=students.iloc[0][FEATURES].to_dict())
        assert response.status_code == 200
        assert response.json()['prediction'] in (0, 1)
        assert 0 <= response.json()['probability'] <= 1
        assert response.headers['X-Request-ID'] == response.json()['request_id']
        assert client.post('/predict', json={'age': -5}).status_code == 422
        assert 'model_predictions_total' in client.get('/metrics').text
        assert (tmp_path / 'predictions.jsonl').exists()
