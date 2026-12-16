"""Deux familles de modèles, sélection validation, évaluation test et Registry."""
import argparse
import subprocess
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.common import DATA, FEATURES, MLFLOW_URI, MODEL_NAME, RAW, REPORTS, SEED, TARGET, digest, logger, write_json
from src.preprocessing import transformer

log = logger(__name__)
# ==================================================
# HYPERPARAMETRES MODIFIABLES
# ==================================================

# Regression logistique
LOGISTIC_C = [0.5, 2, 5]
LOGISTIC_MAX_ITER = 1500

# Random Forest
RF_MAX_DEPTH = [8, 15, 20]
RF_N_ESTIMATORS = 150
RF_MIN_SAMPLES_SPLIT = 2
RF_MIN_SAMPLES_LEAF = 2
RF_CLASS_WEIGHT = None
RF_N_JOBS = 2

def candidates():
    models = []

    # Regression logistique
    for c in LOGISTIC_C:

        params = {
            'C': c,
            'max_iter': LOGISTIC_MAX_ITER
        }

        estimator = LogisticRegression(
            **params,
            random_state=SEED
        )

        models.append(('logistic', params, estimator))

    # Random Forest
    for depth in RF_MAX_DEPTH:

        params = {
            'n_estimators': RF_N_ESTIMATORS,
            'max_depth': depth,
            'min_samples_split': RF_MIN_SAMPLES_SPLIT,
            'min_samples_leaf': RF_MIN_SAMPLES_LEAF,
            'class_weight': RF_CLASS_WEIGHT,
            'n_jobs': RF_N_JOBS
        }

        estimator = RandomForestClassifier(
            **params,
            random_state=SEED
        )

        models.append(('forest', params, estimator))

    return models

def metrics(y, probabilities):
    pred = probabilities >= 0.5
    return {'accuracy': float(accuracy_score(y, pred)), 'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)), 'f1': float(f1_score(y, pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y, probabilities))}


def fit_candidate(estimator, train, validation):
    pipeline = Pipeline([('prepare', transformer()), ('model', estimator)])
    pipeline.fit(train[FEATURES], train[TARGET])
    return pipeline, metrics(validation[TARGET], pipeline.predict_proba(validation[FEATURES])[:, 1])


def git_revision():
    commit = os.getenv('GIT_COMMIT')

    if commit:
        return commit

    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            stderr=subprocess.DEVNULL,
            text=True
        ).strip()

    except (OSError, subprocess.CalledProcessError):
        return 'unavailable'


def train(parts, promote=False):
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment('student-dropout')
    REPORTS.mkdir(exist_ok=True)
    best_by_family = {}
    trials = []
    for family, params, estimator in candidates():
        with mlflow.start_run(run_name=family) as run:
            model, scores = fit_candidate(estimator, parts['train'], parts['validation'])
            train_scores = metrics(
              parts['train'][TARGET],
              model.predict_proba(parts['train'][FEATURES])[:, 1]
            )

            mlflow.log_metrics({
              f'train_{k}': v for k, v in train_scores.items()
            })

            mlflow.log_metric(
              'f1_generalization_gap',
              train_scores['f1'] - scores['f1']
            )
            mlflow.log_params({'family': family, 'seed': SEED, 'threshold': 0.5, **params})
            mlflow.set_tags({'data_sha256': digest(RAW), 'git_commit': git_revision()})
            mlflow.log_metrics({f'val_{k}': v for k, v in scores.items()})
            row = {'family': family, 'params': params, 'validation': scores, 'run_id': run.info.run_id}
            trials.append(row)
            if family not in best_by_family or scores['f1'] > best_by_family[family][0]['validation']['f1']:
                best_by_family[family] = (row, model)
    winner = max(best_by_family, key=lambda name: best_by_family[name][0]['validation']['f1'])
    results = []
    for family, (row, model) in best_by_family.items():
        with mlflow.start_run(run_id=row['run_id']):
            # Test jamais utilisé pour choisir la famille ni les hyperparamètres.
            test = parts['test']
            prob = model.predict_proba(test[FEATURES])[:, 1]
            test_scores = metrics(test[TARGET], prob)
            mlflow.log_metrics({f'test_{k}': v for k, v in test_scores.items()})
            matrix = confusion_matrix(test[TARGET], prob >= 0.5, labels=[0, 1])
            disp = ConfusionMatrixDisplay(matrix, display_labels=['Non-décrochage', 'Décrochage'])
            disp.plot(cmap='Blues', colorbar=False)
            plt.title(f'Matrice de confusion — {family}')
            plt.tight_layout()
            path = REPORTS / f'confusion_{family}.png'
            plt.savefig(path, dpi=150)
            plt.close()
            mlflow.log_artifact(str(path))
            mlflow.sklearn.log_model(model, 'model', signature=infer_signature(test[FEATURES], model.predict(test[FEATURES])))
            results.append({**row, 'test': test_scores, 'confusion_matrix': matrix.tolist()})
    chosen = next(r for r in results if r['family'] == winner)
    version = mlflow.register_model(f"runs:/{chosen['run_id']}/model", MODEL_NAME)
    client = MlflowClient()
    client.set_model_version_tag(MODEL_NAME, version.version, 'validation_f1', str(chosen['validation']['f1']))
    client.set_model_version_tag(MODEL_NAME, version.version, 'data_sha256', digest(RAW))
    # Promotion volontaire, aucun automatisme après dérive (bonus exclu).
    if promote:
        client.set_registered_model_alias(MODEL_NAME, 'champion', version.version)
    report = {'selected': winner, 'version': str(version.version), 'promoted': promote,
              'selection': 'F1 validation, seuil 0.5', 'trials': trials, 'models': results, 'data_sha256': digest(RAW)}
    write_json(REPORTS / 'metrics.json', report)
    pd.DataFrame([{**{'model': x['family']}, **x['test']} for x in results]).to_csv(REPORTS / 'metrics.csv', index=False)
    log.info('training_complete', extra={'context': {'model': winner, 'version': version.version}})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--promote', action='store_true')
    args = parser.parse_args()
    train({n: pd.read_csv(DATA / 'processed' / f'{n}.csv') for n in ('train', 'validation', 'test')}, args.promote)
