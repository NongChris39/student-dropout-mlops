"""Rejoue un lot public étiqueté et mesure les performances de la version servie."""
import argparse
import requests
import pandas as pd
from src.common import DATA, FEATURES, REPORTS, TARGET, logger, write_json
from src.training import metrics


def replay(url='http://localhost:8000', limit=100):
    test = pd.read_csv(DATA / 'processed' / 'test.csv').sample(frac=1, random_state=42).head(limit)
    y, scores, versions = [], [], set()
    for _, row in test.iterrows():
        response = requests.post(url+'/predict', json=row[FEATURES].to_dict(), timeout=20)
        response.raise_for_status()
        result = response.json()
        y.append(int(row[TARGET]))
        scores.append(result['probability'])
        versions.add(result['model_version'])
    if len(versions) != 1:
        raise ValueError('Le modèle a changé pendant le lot')
    output = {'version': versions.pop(), 'rows': len(y), 'metrics': metrics(y, pd.Series(scores).to_numpy())}
    write_json(REPORTS / 'production_metrics.json', output)
    logger(__name__).info('labelled_replay_complete', extra={'context': output})
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://localhost:8000')
    parser.add_argument('--limit', type=int, default=100)
    args = parser.parse_args()
    print(replay(args.url, args.limit))
