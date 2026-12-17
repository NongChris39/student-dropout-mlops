"""Tests du lanceur, sans démarrer Docker ni entraîner de modèle."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts import start_services


class StartupTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / 'docker-compose.yml').touch()
        (root / 'scripts').mkdir()
        demo_script = root / 'scripts' / 'student_demo.py'
        demo_script.touch()
        processed = root / 'data' / 'processed'
        processed.mkdir(parents=True)
        (processed / 'test.csv').touch()
        for name, value in (('ROOT', root), ('DEMO_SCRIPT', demo_script)):
            scope = patch.object(start_services, name, value)
            scope.start()
            self.addCleanup(scope.stop)

    def test_reuses_running_demo(self):
        output = StringIO()
        with (
            patch.object(start_services, 'docker_cli', return_value='docker'),
            patch.object(start_services, 'ensure_docker') as engine,
            patch.object(start_services, 'start_docker_services') as services,
            patch.object(start_services, 'demo_ready', return_value=True),
            patch.object(start_services, 'active_model', return_value='2'),
            patch.object(start_services.subprocess, 'Popen') as process,
            redirect_stdout(output),
        ):
            self.assertEqual(start_services.main(), 0)
            engine.assert_called_once_with('docker')
            services.assert_called_once_with('docker')
            process.assert_not_called()
        self.assertIn('modèle actif : v2', output.getvalue())
        for _, url in start_services.URLS:
            self.assertIn(url, output.getvalue())

    def test_launches_demo_when_port_free(self):
        child = Mock()
        child.wait.return_value = 0
        child.poll.return_value = 0
        with (
            patch.object(start_services, 'docker_cli', return_value='docker'),
            patch.object(start_services, 'ensure_docker'),
            patch.object(start_services, 'start_docker_services'),
            patch.object(start_services, 'demo_ready', return_value=False),
            patch.object(start_services, 'port_open', return_value=False),
            patch.object(start_services, 'demo_python', return_value='python'),
            patch.object(start_services, 'active_model', return_value='2'),
            patch.object(start_services, 'wait_until') as wait,
            patch.object(start_services.subprocess, 'Popen', return_value=child) as launch,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(start_services.main(), 0)
            launch.assert_called_once_with(
                ['python', str(start_services.DEMO_SCRIPT)], cwd=start_services.ROOT
            )
            wait.assert_called_once_with(
                'interface utilisateur', start_services.demo_ready, 60, process=child
            )
            child.wait.assert_called_once()
            child.terminate.assert_not_called()

    def test_compose_start_does_not_train(self):
        with (
            patch.object(start_services.subprocess, 'run') as run,
            patch.object(start_services, 'wait_until') as wait,
            redirect_stdout(StringIO()),
        ):
            start_services.start_docker_services('docker')
        self.assertEqual(
            [call.args[0] for call in run.call_args_list],
            [['docker', 'compose', 'up', '-d', '--wait'], ['docker', 'compose', 'ps']],
        )
        self.assertEqual(wait.call_count, 4)

    def test_starts_docker_desktop_if_engine_stopped(self):
        desktop = start_services.ROOT / 'Docker Desktop.exe'
        with (
            patch.object(start_services.os, 'name', 'nt'),
            patch.object(start_services, 'docker_ready', return_value=False),
            patch.object(start_services, 'docker_desktop_path', return_value=desktop),
            patch.object(start_services.subprocess, 'Popen') as launch,
            patch.object(start_services, 'wait_until') as wait,
            redirect_stdout(StringIO()),
        ):
            start_services.ensure_docker('docker')
        launch.assert_called_once_with([str(desktop)], cwd=desktop.parent)
        wait.assert_called_once()
        self.assertEqual(wait.call_args.args[0], 'moteur Docker')

    def test_docker_ready_uses_version_exit_status(self):
        with patch.object(start_services.subprocess, 'run',
                          return_value=CompletedProcess(['docker', 'version'], 0, '', '')) as run:
            self.assertTrue(start_services.docker_ready('docker'))
        self.assertEqual(run.call_args.args[0], ['docker', 'version'])
        self.assertEqual(run.call_args.kwargs['timeout'], 30)

    def test_docker_failure_reports_detail(self):
        result = CompletedProcess(['docker', 'version'], 1, '', 'Engine unavailable')
        output = StringIO()
        with patch.object(start_services.subprocess, 'run', return_value=result), redirect_stdout(output):
            self.assertFalse(start_services.docker_ready('docker', report=True))
        self.assertIn('Engine unavailable', output.getvalue())

    def test_docker_timeout_is_not_ready(self):
        with patch.object(start_services.subprocess, 'run',
                          side_effect=TimeoutExpired(['docker', 'version'], 30)):
            self.assertFalse(start_services.docker_ready('docker'))

    def test_skip_check_still_starts_compose(self):
        with (
            patch.object(start_services, 'docker_cli', return_value='docker'),
            patch.object(start_services, 'ensure_docker') as engine,
            patch.object(start_services, 'start_docker_services') as services,
            patch.object(start_services, 'demo_ready', return_value=True),
            patch.object(start_services, 'active_model', return_value='2'),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(start_services.main(skip_docker_check=True), 0)
            engine.assert_not_called()
            services.assert_called_once_with('docker')
