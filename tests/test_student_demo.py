"""Tests du serveur HTML avec un jeu synthétique et une API simulée."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from scripts import student_demo


class StudentDemoTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        processed = root / 'data' / 'processed'
        processed.mkdir(parents=True)
        self.profiles = []
        for age, target in ((19, 0), (25, 1), (21, 0), (30, 1)):
            features = dict.fromkeys(student_demo.FEATURES, 0)
            features['Age at enrollment'] = age
            self.profiles.append({**features, 'Target': target})
        with (processed / 'test.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=student_demo.FEATURES + ['Target'])
            writer.writeheader()
            writer.writerows(self.profiles)

        self.addCleanup(student_demo.dataset.cache_clear)
        student_demo.dataset.cache_clear()
        root_patch = patch.object(student_demo, 'ROOT', root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

        server = student_demo.ThreadingHTTPServer(
            ('127.0.0.1', 0), student_demo.Handler
        )
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.base = f'http://127.0.0.1:{server.server_port}'

    def request(self, path, payload=None, origin=None):
        body = None if payload is None else json.dumps(payload).encode()
        headers = {'Content-Type': 'application/json'} if body is not None else {}
        if origin is not None:
            headers['Origin'] = origin
        req = Request(self.base + path, data=body, headers=headers)
        try:
            response = urlopen(req, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            raw = response.read().decode('utf-8')
            data = raw if path == '/' else json.loads(raw)
            return response.status, data

    def test_html_and_profiles(self):
        status, html = self.request('/')
        self.assertEqual(status, 200)
        self.assertIn('id="random"', html)
        status, config = self.request('/local/config')
        self.assertEqual(status, 200)
        self.assertEqual(config['features'], student_demo.FEATURES)
        self.assertEqual(len(config['profiles']), 4)
        status, profile = self.request('/local/sample?index=1')
        self.assertEqual(status, 200)
        self.assertEqual(profile['target'], 1)
        self.assertEqual(len(profile['features']), 36)
        self.assertEqual(profile['features']['Age at enrollment'], 25)

    def test_prediction_forwarding_and_validation(self):
        _, profile = self.request('/local/sample?index=0')
        payload = profile['features']
        expected = {'prediction': 1, 'probability': 0.8,
                    'model_version': '2', 'request_id': 'test-id'}
        with patch.object(student_demo, 'upstream',
                          return_value={'status': 200, 'data': expected}) as mock:
            status, result = self.request('/local/predict', payload)
            self.assertEqual(status, 200)
            self.assertEqual(result['data'], expected)
            mock.assert_called_once_with('/predict', payload)
            self.assertEqual(self.request('/local/predict', {'age': -5})[0], 400)
            self.assertEqual(self.request('/local/predict', payload,
                                          origin='https://example.org')[0], 403)
            mock.assert_called_once()

        with patch.object(student_demo, 'upstream', return_value={
            'status': 200, 'data': {'status': 'ok', 'model_version': '2'}
        }) as mock:
            status, health = self.request('/local/health')
            self.assertEqual(status, 200)
            self.assertEqual(health['data']['status'], 'ok')
            mock.assert_called_once_with('/health')
