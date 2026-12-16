"""Schéma UCI 697, chemins et journalisation commune."""
import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
REPORTS = ROOT / 'reports'
RAW = DATA / 'raw' / 'data.csv'
SOURCE = 'https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip'
TARGET = 'Target'
CATEGORICAL = ['Marital status', 'Application mode', 'Course', 'Daytime/evening attendance',
               'Previous qualification', 'Nacionality', "Mother's qualification", "Father's qualification",
               "Mother's occupation", "Father's occupation", 'Displaced', 'Educational special needs',
               'Debtor', 'Tuition fees up to date', 'Gender', 'Scholarship holder', 'International']
NUMERICAL = ['Application order', 'Previous qualification (grade)', 'Admission grade', 'Age at enrollment']
for semester in ('1st', '2nd'):
    NUMERICAL += [f'Curricular units {semester} sem ({x})' for x in
                  ('credited', 'enrolled', 'evaluations', 'approved', 'grade', 'without evaluations')]
NUMERICAL += ['Unemployment rate', 'Inflation rate', 'GDP']
FEATURES = CATEGORICAL + NUMERICAL
BINARY = ['Daytime/evening attendance', 'Displaced', 'Educational special needs', 'Debtor',
          'Tuition fees up to date', 'Gender', 'Scholarship holder', 'International']
SEED = 42
MODEL_NAME = 'student-dropout'
MLFLOW_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({'timestamp': datetime.now(timezone.utc).isoformat(), 'level': record.levelname,
                           'component': record.name, 'event': record.getMessage(),
                           **getattr(record, 'context', {})}, ensure_ascii=False)


def logger(name):
    log = logging.getLogger(name)
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log
