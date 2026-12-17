"""Démarrer l'installation locale existante, sans réentraînement."""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
DEMO_SCRIPT = ROOT / 'scripts' / 'student_demo.py'
DEMO_PORT = 8766
OPENER = build_opener(ProxyHandler({}))

URLS = (
    ('Interface utilisateur', 'http://localhost:8766'),
    ('FastAPI / Swagger', 'http://localhost:8000/docs'),
    ('MLflow', 'http://localhost:5000'),
    ('Prometheus', 'http://localhost:9090'),
    ('Grafana', 'http://localhost:3000'),
)


class StartupError(RuntimeError):
    pass


def windows_docker_path(*parts):
    for variable in ('ProgramFiles', 'ProgramW6432'):
        folder = os.environ.get(variable)
        if folder:
            path = Path(folder, 'Docker', 'Docker', *parts)
            if path.is_file():
                return path
    return None


def docker_cli():
    executable = shutil.which('docker.exe') if os.name == 'nt' else shutil.which('docker')
    if not executable:
        executable = shutil.which('docker')
    if not executable and os.name == 'nt':
        executable = windows_docker_path('resources', 'bin', 'docker.exe')
    if not executable:
        raise StartupError('Docker introuvable. Installez Docker Desktop.')
    return str(executable)


def docker_ready(docker, report=False):
    # La commande version vérifie la connexion au serveur, sans dépendre
    # d'un format de sortie ni d'un appel docker info potentiellement long.
    try:
        result = subprocess.run(
            [docker, 'version'], cwd=ROOT, capture_output=True,
            text=True, errors='replace', timeout=30,
        )
        if result.returncode == 0:
            return True
        message = (result.stderr or result.stdout or '').strip()
        detail = f'code {result.returncode} : {message[-500:]}'
    except subprocess.TimeoutExpired:
        detail = 'docker version a dépassé le délai de 30 secondes.'
    except OSError as exc:
        detail = str(exc)
    if report:
        print(f'Diagnostic Docker : {detail}', flush=True)
    return False


def docker_desktop_path(docker):
    desktop = windows_docker_path('Docker Desktop.exe')
    if desktop:
        return desktop
    # Une installation personnalisée peut avoir ajouté son CLI au PATH.
    cli = Path(docker)
    if cli.is_absolute():
        for folder in list(cli.parents)[:4]:
            candidate = folder / 'Docker Desktop.exe'
            if candidate.is_file():
                return candidate
    local_app_data = os.environ.get('LOCALAPPDATA')
    if local_app_data:
        for parts in (('Programs', 'Docker', 'Docker'), ('Docker', 'Docker')):
            candidate = Path(local_app_data, *parts, 'Docker Desktop.exe')
            if candidate.is_file():
                return candidate
    return None


def wait_until(description, probe, timeout, process=None):
    deadline = time.monotonic() + timeout
    next_update = time.monotonic() + 15
    while True:
        if process is not None and process.poll() is not None:
            raise StartupError(f'{description} : arrêt prématuré du serveur.')
        if probe():
            return
        now = time.monotonic()
        if now >= deadline:
            raise StartupError(f'{description} indisponible après {timeout} s.')
        if now >= next_update:
            print(f'  En attente : {description}...', flush=True)
            next_update = now + 15
        time.sleep(2)


def ensure_docker(docker):
    if docker_ready(docker, report=True):
        print('Moteur Docker déjà actif.', flush=True)
        return
    print('Moteur Docker non joignable ; tentative de démarrage...', flush=True)
    if os.name == 'nt':
        desktop = docker_desktop_path(docker)
        if desktop:
            subprocess.Popen([str(desktop)], cwd=desktop.parent)
        else:
            print('Docker Desktop non localisé automatiquement. Ouvrez-le manuellement.')
    else:
        print('Si nécessaire, démarrez Docker avant de poursuivre.')
    wait_until('moteur Docker', lambda: docker_ready(docker), 240)


def http_body(port, path):
    try:
        with OPENER.open(f'http://127.0.0.1:{port}{path}', timeout=4) as response:
            return response.read() if response.status == 200 else None
    except (OSError, URLError):
        return None


def http_json(port, path):
    body = http_body(port, path)
    if body is None:
        return None
    try:
        return json.loads(body)
    except (ValueError, UnicodeError):
        return None


def active_model():
    result = http_json(8000, '/health')
    if isinstance(result, dict) and result.get('status') == 'ok':
        version = result.get('model_version')
        if version is not None:
            return str(version)
    return None


def demo_ready():
    health = http_json(DEMO_PORT, '/local/health')
    if not isinstance(health, dict) or health.get('status') != 200:
        return False
    data = health.get('data')
    if not isinstance(data, dict) or data.get('status') != 'ok':
        return False
    config = http_json(DEMO_PORT, '/local/config')
    return (
        isinstance(config, dict)
        and isinstance(config.get('features'), list)
        and len(config['features']) == 36
        and bool(config.get('profiles'))
    )


def port_open(port):
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=1):
            return True
    except OSError:
        return False


def demo_python():
    virtual_python = ROOT / '.venv' / (
        'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
    )
    return str(virtual_python) if virtual_python.is_file() else sys.executable


def start_docker_services(docker):
    print('Démarrage de MLflow, FastAPI, Prometheus et Grafana...', flush=True)
    subprocess.run(
        [docker, 'compose', 'up', '-d', '--wait'],
        cwd=ROOT, check=True, timeout=360,
    )
    subprocess.run([docker, 'compose', 'ps'], cwd=ROOT, check=True, timeout=30)
    wait_until('FastAPI (modèle actif)', lambda: active_model() is not None, 90)
    wait_until('MLflow', lambda: http_body(5000, '/health') is not None, 90)
    wait_until('Prometheus', lambda: http_body(9090, '/-/ready') is not None, 90)
    wait_until('Grafana', lambda: http_body(3000, '/api/health') is not None, 90)


def display_links():
    print('\n' + '=' * 68)
    print(f'SERVICES OPÉRATIONNELS — modèle actif : v{active_model()}')
    for name, url in URLS:
        print(f'  {name:<25} {url}')
    print('=' * 68, flush=True)


def main(skip_docker_check=False):
    demo = None
    try:
        if not (ROOT / 'docker-compose.yml').is_file():
            raise StartupError('docker-compose.yml introuvable à la racine.')
        if not DEMO_SCRIPT.is_file():
            raise StartupError('Interface HTML absente. Récupérez la version actuelle du dépôt.')
        if not (ROOT / 'data' / 'processed' / 'test.csv').is_file():
            raise StartupError(
                'Données Test absentes. Suivez la section installation du README '
                'pour initialiser le projet. Aucun entraînement automatique.'
            )

        docker = docker_cli()
        print(f'Docker CLI : {docker}', flush=True)
        if skip_docker_check:
            print('Vérification préalable ignorée ; Docker Compose contrôlera la connexion.')
        else:
            ensure_docker(docker)
        start_docker_services(docker)

        if demo_ready():
            print('La démonstration est déjà démarrée.')
        else:
            if port_open(DEMO_PORT):
                raise StartupError(
                    'Le port 8766 est occupé ou la démonstration existante ne répond pas. '
                    'Arrêtez cette instance avant de relancer.'
                )
            print('Démarrage de la démonstration HTML...', flush=True)
            demo = subprocess.Popen([demo_python(), str(DEMO_SCRIPT)], cwd=ROOT)
            wait_until('interface utilisateur', demo_ready, 60, process=demo)

        display_links()
        if demo is not None:
            print('Laissez ce terminal ouvert pour la démonstration.')
            print('Ctrl+C arrête uniquement la démonstration ; Docker reste actif.', flush=True)
            return demo.wait()
        return 0
    except KeyboardInterrupt:
        print('\nDémarrage interrompu ou démonstration arrêtée. Docker reste actif.')
        return 0
    except (StartupError, OSError, subprocess.SubprocessError) as exc:
        print(f'\nErreur : {exc}', file=sys.stderr)
        print('Si Docker est actif, consultez docker compose ps -a et docker compose logs.',
              file=sys.stderr)
        print('Pour une première installation, suivez le README.', file=sys.stderr)
        return 1
    finally:
        if demo is not None and demo.poll() is None:
            demo.terminate()
            try:
                demo.wait(timeout=5)
            except subprocess.TimeoutExpired:
                demo.kill()
                demo.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--skip-docker-check', action='store_true',
        help='Démarrage direct de Compose si Docker est déjà lancé.',
    )
    args = parser.parse_args()
    raise SystemExit(main(skip_docker_check=args.skip_docker_check))
