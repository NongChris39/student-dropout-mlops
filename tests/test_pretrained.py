"""Tests d'intégrité et de comparaison sans exécution des fichiers pickle."""
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from src.common import MODEL_NAME, REPORTS, digest
from src.pretrained import DEFAULT_ARCHIVE, METRICS, unpack_bundle, validate_metrics
from src.reproducibility import compare_results


class PretrainedTests(unittest.TestCase):
    def test_historical_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = unpack_bundle(DEFAULT_ARCHIVE, folder)
            self.assertEqual(manifest['model_name'], MODEL_NAME)
            self.assertEqual(manifest['champion'], '2')
            self.assertEqual([v['version'] for v in manifest['versions']], ['1', '2'])
            self.assertEqual(manifest['versions'][0]['run_id'], '93d4a1987ff24214a560fe3ec44cde7a')
            self.assertEqual(manifest['versions'][1]['run_id'], 'a8beeb9805774f9d9f9f75ff7790417d')
            self.assertNotEqual(digest(Path(folder) / 'model_v1/model.pkl'),
                                digest(Path(folder) / 'model_v2/model.pkl'))

    def test_invalid_archive_checksum(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / 'models.zip'
            archive.write_bytes(b'tampered')
            archive.with_suffix('.zip.sha256').write_text('0' * 64)
            with self.assertRaisesRegex(ValueError, 'Empreinte'):
                unpack_bundle(archive, Path(folder) / 'out')

    def test_unexpected_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / 'models.zip'
            with ZipFile(DEFAULT_ARCHIVE) as original, ZipFile(archive, 'w') as modified:
                for name in original.namelist():
                    modified.writestr(name, original.read(name))
                modified.writestr('../invalid', 'unsafe path')
            archive.with_suffix('.zip.sha256').write_text(digest(archive))
            with self.assertRaisesRegex(ValueError, 'inattendus'):
                unpack_bundle(archive, Path(folder) / 'out')

    def test_metric_validation(self):
        expected = dict.fromkeys(METRICS, 0.8)
        validate_metrics(expected, expected.copy(), 'test')
        changed = {**expected, 'f1': 0.7}
        with self.assertRaisesRegex(ValueError, 'f1'):
            validate_metrics(expected, changed, 'test')

    def test_reproducibility(self):
        reference = REPORTS / 'model_v2/metrics.json'
        report = compare_results(reference, reference)
        self.assertTrue(report['match'])
        self.assertEqual(len(report['metrics']), 20)
        with tempfile.TemporaryDirectory() as folder:
            modified = Path(folder) / 'new.json'
            data = json.loads(reference.read_text(encoding='utf-8'))
            data['models'][0]['test']['f1'] -= 0.01
            modified.write_text(json.dumps(data), encoding='utf-8')
            self.assertFalse(compare_results(modified, reference)['match'])
