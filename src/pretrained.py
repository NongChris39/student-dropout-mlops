"""Import contrôlé d'artefacts MLflow préentraînés provenant de ce dépôt."""
import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from src.common import FEATURES, MLFLOW_URI, MODEL_NAME, RAW, REPORTS, ROOT, TARGET, digest, write_json

DEFAULT_ARCHIVE = ROOT / 'pretrained' / 'models.zip'
MODEL_FILES = {'MLmodel', 'model.pkl', 'requirements.txt', 'conda.yaml', 'python_env.yaml'}
METRICS = ('accuracy', 'precision', 'recall', 'f1', 'roc_auc')
TOLERANCE = 1e-8


def unpack_bundle(archive, destination):
    """Validate the manifest and extract only the expected model files."""
    destination = Path(destination)
    archive = Path(archive)
    checksum_path = archive.with_suffix(archive.suffix + '.sha256')
    expected_sha = checksum_path.read_text(encoding='ascii').split()[0].lower()
    if digest(archive) != expected_sha:
        raise ValueError('Empreinte de l’archive préentraînée incorrecte.')
    with ZipFile(archive) as bundle:
        infos = [info for info in bundle.infolist() if not info.is_dir()]
        names = [info.filename for info in infos]
        if len(names) != len(set(names)) or sum(i.file_size for i in infos) > 100 * 1024**2:
            raise ValueError('Archive dupliquée ou trop volumineuse.')
        manifest = json.loads(bundle.read('manifest.json'))
        versions = manifest['versions']
        ids = [str(record['version']) for record in versions]
        if (manifest['model_name'] != MODEL_NAME or not ids or len(ids) != len(set(ids))
                or any(not name.isdecimal() for name in ids)
                or str(manifest['champion']) not in ids):
            raise ValueError('Manifeste des versions incorrect.')
        allowed = {'manifest.json'}
        for record in versions:
            folder = 'model_v' + str(record['version'])
            allowed.update(folder + '/' + f for f in MODEL_FILES)
        if set(names) != allowed:
            raise ValueError('Fichiers inattendus ou manquants dans l’archive.')
        hashes = set()
        for record in versions:
            folder = 'model_v' + str(record['version'])
            for file in MODEL_FILES:
                name = folder + '/' + file
                checksum = record['files_sha256'][file]
                content = bundle.read(name)
                if hashlib.sha256(content).hexdigest() != checksum:
                    raise ValueError('Empreinte de fichier incorrecte : ' + name)
                target = destination.joinpath(*PurePosixPath(name).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            sha = record['files_sha256']['model.pkl']
            if sha in hashes:
                raise ValueError('Deux versions historiques contiennent le même modèle.')
            hashes.add(sha)
        return manifest


def validate_metrics(expected, actual, label):
    for name in METRICS:
        value = float(expected[name])
        if not math.isfinite(value) or not math.isclose(value, actual[name], abs_tol=TOLERANCE, rel_tol=0):
            raise ValueError(f'{label} : {name} attendu {value}, obtenu {actual[name]}')


def import_pretrained(archive=DEFAULT_ARCHIVE, csv=None):
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
    from src.ingestion import extract
    from src.preprocessing import prepare
    from src.training import metrics

    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient()
    if client.search_model_versions(f"name='{MODEL_NAME}'", max_results=1):
        raise ValueError('Le registre contient déjà des versions. Utilisez une installation neuve.')
    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder)
        manifest = unpack_bundle(archive, directory)
        parts = prepare(extract(csv))
        current_hash = digest(RAW)
        checked = []
        # Validate every model before any Registry write.
        for record in manifest['versions']:
            if record['tags'].get('data_sha256') != current_hash:
                raise ValueError('Les données ne correspondent pas aux modèles préentraînés.')
            version = str(record['version'])
            model_path = directory / f'model_v{version}'
            model = mlflow.sklearn.load_model(str(model_path))
            scores = {}
            for name, prefix in [('validation', 'val'), ('test', 'test')]:
                data = parts[name]
                result = metrics(data[TARGET], model.predict_proba(data[FEATURES])[:, 1])
                expected = {metric: record['metrics'][prefix + '_' + metric] for metric in METRICS}
                validate_metrics(expected, result, f'V{version} {name}')
                scores[name] = result
            checked.append((record, model_path, scores))
        mlflow.set_experiment('student-dropout')
        imported = {}
        report = {'data_sha256': current_hash, 'models': []}
        for record, model_path, scores in checked:
            source_version = str(record['version'])
            sha = record['files_sha256']['model.pkl']
            with mlflow.start_run(run_name=f'import_v{source_version}') as run:
                mlflow.log_params(record['params'])
                mlflow.log_metrics(record['metrics'])
                mlflow.set_tags({'operation': 'pretrained_import', 'original_run_id': record['run_id'],
                                 'original_version': source_version, 'data_sha256': current_hash,
                                 'model_sha256': sha})
                mlflow.log_artifacts(str(model_path), artifact_path='model')
                run_id = run.info.run_id
            registered = mlflow.register_model(f'runs:/{run_id}/model', MODEL_NAME)
            if registered.status != 'READY':
                raise ValueError(f'Version importée non prête : {registered.version}')
            for key, value in {'original_version': source_version, 'original_run_id': record['run_id'],
                               'model_sha256': sha, 'data_sha256': current_hash,
                               'validation_f1': str(scores['validation']['f1'])}.items():
                client.set_model_version_tag(MODEL_NAME, registered.version, key, value)
            imported[source_version] = str(registered.version)
            report['models'].append({'original_version': source_version,
                                     'registry_version': str(registered.version),
                                     'model_sha256': sha, **scores})
        champion = imported[str(manifest['champion'])]
        client.set_registered_model_alias(MODEL_NAME, 'champion', champion)
        report['champion'] = champion
        write_json(REPORTS / 'pretrained_import.json', report)
        print(json.dumps(report, indent=2))
        return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument('--csv', help='CSV UCI officiel si le téléchargement est indisponible')
    args = parser.parse_args()
    import_pretrained(args.archive, args.csv)
