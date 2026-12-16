"""API REST, validation, métriques et corrélation des requêtes."""
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from src.common import FEATURES, MLFLOW_URI, MODEL_NAME, REPORTS, logger
from src.preprocessing import validate_features

log = logger(__name__)
REQUESTS = Counter('api_requests_total', 'Requests HTTP', ['endpoint', 'status'])
LATENCY = Histogram('api_request_seconds', 'Latence HTTP', ['endpoint'])
PREDICTIONS = Counter('model_predictions_total', 'Classes prédites', ['version', 'label'])
SCORES = Histogram('model_probability', 'Score de décrochage', buckets=(0.1, 0.25, 0.5, 0.75, 0.9, 1))
CPU = Gauge('service_cpu_percent', 'CPU du processus')
MEMORY = Gauge('service_memory_bytes', 'RSS du processus')
VERSION = Gauge('model_active_version', 'Version active', ['version'])
PERFORMANCE = Gauge('model_labelled_performance', 'Performance sur lot étiqueté rejoué', ['metric', 'version'])
PROCESS = psutil.Process()


def load_model():
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(MLFLOW_URI)
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, 'champion').version
    return mlflow.sklearn.load_model(f'models:/{MODEL_NAME}/{version}'), str(version)


def create_app(loader=load_model):
    @asynccontextmanager
    async def lifespan(app):
        app.state.model, app.state.version = loader()
        VERSION.labels(app.state.version).set(1)
        log.info('service_started', extra={'context': {'version': app.state.version}})
        yield
        VERSION.labels(app.state.version).set(0)
        log.info('service_stopped')

    app = FastAPI(title='Student Dropout API', lifespan=lifespan)

    @app.middleware('http')
    async def observe(request: Request, call_next):
        request.state.request_id = str(uuid.uuid4())
        start = time.perf_counter()
        endpoint = request.url.path if request.url.path in ['/predict', '/health', '/metrics'] else 'other'
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers['X-Request-ID'] = request.state.request_id
            return response
        except Exception:
            log.exception('request_failed', extra={'context': {'request_id': request.state.request_id}})
            raise
        finally:
            elapsed = time.perf_counter() - start
            REQUESTS.labels(endpoint, str(status)).inc()
            LATENCY.labels(endpoint).observe(elapsed)
            log.info('request', extra={'context': {'request_id': request.state.request_id, 'endpoint': endpoint, 'status': status, 'seconds': elapsed}})

    @app.get('/health')
    def health():
        return {'status': 'ok', 'model_version': app.state.version}

    @app.get('/metrics')
    def prometheus():
        CPU.set(PROCESS.cpu_percent())
        MEMORY.set(PROCESS.memory_info().rss)
        performance_path = REPORTS / 'production_metrics.json'
        if performance_path.exists():
            try:
                payload = json.loads(performance_path.read_text(encoding='utf-8'))
                for name, value in payload['metrics'].items():
                    PERFORMANCE.labels(name, payload['version']).set(value)
            except (OSError, ValueError, KeyError):
                log.warning('performance_file_unreadable')
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get('/schema')
    def schema():
        return {'features': FEATURES, 'type': 'numeric values; categorical codes as documented by UCI'}

    @app.post('/predict')
    def predict(payload: dict, request: Request):
        try:
            frame = validate_features(pd.DataFrame([payload]), allow_missing=False)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        probability = float(app.state.model.predict_proba(frame)[0, 1])
        label = int(probability >= 0.5)
        PREDICTIONS.labels(app.state.version, str(label)).inc()
        SCORES.observe(probability)
        # Seules les démonstrations avec données publiques sont autorisées dans ce projet.
        path = Path(os.getenv('PREDICTIONS_PATH', str(REPORTS / 'predictions.jsonl')))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'request_id': request.state.request_id, 'model_version': app.state.version,
                                     'features': frame.iloc[0].to_dict(), 'probability': probability, 'prediction': label})+'\n')
        log.info('prediction', extra={'context': {'request_id': request.state.request_id, 'version': app.state.version, 'label': label}})
        return {'prediction': label, 'probability': probability, 'model_version': app.state.version, 'request_id': request.state.request_id}

    return app


app = create_app()
