"""Rapport Evidently sur données récentes ou simulation contrôlée."""
import argparse
import json
from pathlib import Path

import pandas as pd
from src.common import DATA, FEATURES, REPORTS, logger, write_json
from src.preprocessing import validate_features


def simulate(frame):
    shifted = frame.copy()
    for semester in ('1st', '2nd'):
        col = f'Curricular units {semester} sem (grade)'
        shifted[col] = (shifted[col] - 4).clip(0, 20)
    return shifted


def report(reference, current):
    from evidently import ColumnMapping
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset
    from src.common import CATEGORICAL, NUMERICAL
    reference = validate_features(reference)
    current = validate_features(current)
    result = Report(metrics=[DataDriftPreset(drift_share=0.05)])
    result.run(reference_data=reference, current_data=current,
               column_mapping=ColumnMapping(target=None, prediction=None, numerical_features=NUMERICAL,
                                            categorical_features=CATEGORICAL))
    REPORTS.mkdir(exist_ok=True)
    result.save_html(str(REPORTS / 'drift.html'))
    result.save_json(str(REPORTS / 'drift.json'))
    summary = result.as_dict()['metrics'][0]['result']
    write_json(REPORTS / 'drift_summary.json', summary)
    log = logger(__name__)
    context = {
       'dataset_drift': summary.get('dataset_drift'),
       'drift_share': summary.get('share_of_drifted_columns'),
       'drift_threshold': summary.get('drift_share'),
       'drifted_columns': summary.get('number_of_drifted_columns')
    }

    if summary.get('dataset_drift'):
       log.warning('data_drift_detected', extra={'context': context})
    else:
       log.info('no_data_drift_detected', extra={'context': context})

    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=Path, help='JSONL produit par API')
    args = parser.parse_args()
    reference = pd.read_csv(DATA / 'processed' / 'train.csv')[FEATURES]
    if args.predictions:
        current = pd.DataFrame([json.loads(line)['features'] for line in args.predictions.read_text().splitlines()])
    else:
        current = simulate(pd.read_csv(DATA / 'processed' / 'test.csv')[FEATURES])
    report(reference, current)
