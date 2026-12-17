"""Serveur local pour le formulaire étudiant. Aucune dépendance supplémentaire."""
import csv
import json
import math
import sys
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, parse_qs
from urllib.request import build_opener, ProxyHandler, Request

HERE = Path(__file__).resolve().parent
# Compatible avec scripts/ à côté du projet ou à l'intérieur du projet.
CANDIDATES = (HERE.parent, HERE.parent / 'student-dropout-mlops')
ROOT = next((p for p in CANDIDATES if (p / 'src' / 'common.py').is_file()), None)
if ROOT is None:
    raise SystemExit('Projet student-dropout-mlops introuvable. Emplacements vérifiés : '
                     + ' ; '.join(str(p) for p in CANDIDATES))
sys.path.insert(0, str(ROOT))
from src.common import CATEGORICAL, FEATURES  # noqa: E402 — schéma exact du projet

API = 'http://127.0.0.1:8000'
PORT = 8766
OPENER = build_opener(ProxyHandler({}))

@lru_cache(maxsize=1)
def dataset():
    path = ROOT / 'data' / 'processed' / 'test.csv'
    if not path.is_file():
        raise ValueError('test.csv introuvable : exécutez le pipeline du projet avant la démonstration.')
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if set(reader.fieldnames or []) != set(FEATURES + ['Target']):
            raise ValueError('Schéma du fichier test.csv incompatible avec src.common.')
        rows = []
        for row in reader:
            target = float(row['Target'])
            values = {k: float(row[k]) for k in FEATURES}
            if target not in (0, 1) or not all(math.isfinite(v) for v in values.values()):
                raise ValueError('Valeurs invalides dans test.csv.')
            rows.append({'target': int(target), 'features': values})
    if not rows:
        raise ValueError('test.csv est vide.')
    return rows


def configuration():
    rows = dataset()
    options = {k: sorted({r['features'][k] for r in rows}) for k in CATEGORICAL}
    # Ajouter les codes observés dans Train/Validation, lorsqu'ils sont disponibles.
    for name in ('train', 'validation'):
        path = ROOT / 'data' / 'processed' / (name + '.csv')
        if path.exists():
            with path.open(encoding='utf-8-sig', newline='') as f:
                vals = {k: set(options[k]) for k in CATEGORICAL}
                for row in csv.DictReader(f):
                    for k in CATEGORICAL:
                        v = float(row[k])
                        if math.isfinite(v):
                            vals[k].add(v)
                options = {k: sorted(v) for k, v in vals.items()}
    profiles = [{'index': i, 'target': r['target']} for i, r in enumerate(rows)]
    return {'features': FEATURES, 'options': options, 'profiles': profiles}


def upstream(path, payload=None):
    body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    req = Request(API + path, data=body, headers={'Content-Type': 'application/json'} if body is not None else {})
    try:
        response = OPENER.open(req, timeout=25)
    except HTTPError as exc:
        response = exc
    with response:
        raw = response.read().decode('utf-8', errors='replace')
        try:
            data = json.loads(raw)
        except ValueError:
            data = raw
        return {'status': response.status, 'data': data}


class Handler(BaseHTTPRequestHandler):
    def send(self, status, data, html=False):
        body = data if html else json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'text/html; charset=utf-8' if html else 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_call(self, post=False):
        path = urlsplit(self.path)
        try:
            if not post and path.path == '/':
                return self.send(200, (HERE / 'student_demo.html').read_bytes(), True)
            if not post and path.path == '/local/config':
                return self.send(200, configuration())
            if not post and path.path == '/local/sample':
                index = int(parse_qs(path.query).get('index', ['0'])[0])
                rows = dataset()
                if not 0 <= index < len(rows):
                    raise ValueError('Indice hors limites.')
                return self.send(200, {'index': index, **rows[index]})
            if not post and path.path == '/local/health':
                return self.send(200, upstream('/health'))
            if post and path.path == '/local/predict':
                if self.headers.get('Origin') not in (None, f'http://127.0.0.1:{PORT}', f'http://localhost:{PORT}'):
                    return self.send(403, {'error': 'Origine non autorisée.'})
                if self.headers.get_content_type() != 'application/json':
                    return self.send(415, {'error': 'JSON requis.'})
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 65536:
                    raise ValueError('Taille de requête invalide.')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict) or set(payload) != set(FEATURES):
                    raise ValueError('Les 36 variables exactes sont requises.')
                if not all(type(v) in (int, float) and math.isfinite(v) for v in payload.values()):
                    raise ValueError('Toutes les valeurs doivent être numériques et finies.')
                return self.send(200, upstream('/predict', payload))
            return self.send(404, {'error': 'Route inconnue.'})
        except (URLError, TimeoutError, ConnectionError) as exc:
            self.send(502, {'error': f'API inaccessible sur le port 8000 : {exc}'})
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.send(400, {'error': str(exc)})

    def do_GET(self):
        self.handle_call()

    def do_POST(self):
        self.handle_call(True)

if __name__ == '__main__':
    print(f'Projet détecté : {ROOT}\nFormulaire étudiant : http://localhost:{PORT}\nCtrl+C pour arrêter.', flush=True)
    with ThreadingHTTPServer(('127.0.0.1', PORT), Handler) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
