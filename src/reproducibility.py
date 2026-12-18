"""Comparer le nouvel entraînement à la campagne V2 historique."""
import argparse
import json
import math
from pathlib import Path

from src.common import REPORTS, write_json

TOLERANCE = 1e-8
METRICS = ('accuracy', 'precision', 'recall', 'f1', 'roc_auc')


def compare_results(current, historical, tolerance=TOLERANCE):
    current = json.loads(Path(current).read_text(encoding='utf-8'))
    historical = json.loads(Path(historical).read_text(encoding='utf-8'))
    rows = []
    match = current['data_sha256'] == historical['data_sha256']
    match = match and current['selected'] == historical['selected']
    expected = {model['family']: model for model in historical['models']}
    observed = {model['family']: model for model in current['models']}
    match = match and expected.keys() == observed.keys()
    for family, reference in expected.items():
        if family not in observed:
            continue
        new_model = observed[family]
        match = match and new_model['params'] == reference['params']
        for split in ('validation', 'test'):
            for metric in METRICS:
                value = float(new_model[split][metric])
                baseline = float(reference[split][metric])
                equal = math.isclose(value, baseline, rel_tol=0, abs_tol=tolerance)
                match = match and equal
                rows.append({'model': family, 'split': split, 'metric': metric,
                             'historical': baseline, 'current': value,
                             'difference': value - baseline, 'match': equal})
    return {'match': match, 'tolerance': tolerance,
            'historical_sha256': historical['data_sha256'],
            'current_sha256': current['data_sha256'],
            'historical_selected': historical['selected'],
            'current_selected': current['selected'], 'metrics': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--current', type=Path, default=REPORTS / 'metrics.json')
    parser.add_argument('--reference', type=Path, default=REPORTS / 'model_v2' / 'metrics.json')
    args = parser.parse_args()
    report = compare_results(args.current, args.reference)
    write_json(REPORTS / 'reproducibility.json', report)
    print('Reproductibilite :', 'VALIDEE' if report['match'] else 'ECARTS DETECTES')
    for row in report['metrics']:
        if not row['match']:
            print(row)
    print('Rapport : reports/reproducibility.json')
    return 0 if report['match'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
