"""Promotion ou rollback explicite vers une version antérieure."""
import argparse
from src.common import MLFLOW_URI, MODEL_NAME, logger


def promote(version):
    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient()
    candidate = client.get_model_version(MODEL_NAME, str(version))
    if candidate.status != 'READY':
        raise ValueError('Version non prête')
    client.set_registered_model_alias(MODEL_NAME, 'champion', str(version))
    logger(__name__).info('model_promoted', extra={'context': {'version': str(version)}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('version')
    promote(parser.parse_args().version)
