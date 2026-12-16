"""Extraction reproductible depuis UCI, ou import d'un CSV officiel téléchargé."""
import argparse
import io
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.common import RAW, SOURCE, REPORTS, digest, logger, write_json

log = logger(__name__)


def extract(local=None, refresh=False, destination=RAW):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if local:
        content = Path(local).read_bytes()
    elif destination.exists() and not refresh:
        log.info('raw_reused', extra={'context': {'sha256': digest(destination)}})
        return destination
    else:
        session = requests.Session()
        session.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
                      status_forcelist=[429, 500, 502, 503, 504], allowed_methods=['GET'])))
        try:
            with session.get(SOURCE, timeout=(10, 60)) as response:
                response.raise_for_status()
                with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                    name = next(n for n in archive.namelist() if n.endswith('data.csv'))
                    content = archive.read(name)
        except Exception:
            log.exception('extraction_failed')
            raise
        finally:
            session.close()
    temporary = destination.with_suffix('.tmp')
    temporary.write_bytes(content)
    temporary.replace(destination)
    manifest = {'source': SOURCE, 'access': 'local official CSV' if local else 'HTTPS',
                'extracted_at': datetime.now(timezone.utc).isoformat(), 'sha256': digest(destination),
                'bytes': destination.stat().st_size, 'license': 'CC BY 4.0'}
    write_json(REPORTS / 'extraction.json', manifest)
    log.info('extraction_complete', extra={'context': manifest})
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv')
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    extract(args.csv, args.refresh)
