"""Initialiser une installation, par import préentraîné ou entraînement complet."""
import argparse
import subprocess
import sys
from pathlib import Path

from start_services import docker_cli, ensure_docker

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    subprocess.run([str(x) for x in args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pretrained', action='store_true')
    mode.add_argument('--train', action='store_true')
    parser.add_argument('--csv', help='CSV UCI officiel à utiliser en cas de besoin')
    parser.add_argument('--skip-docker-check', action='store_true')
    args = parser.parse_args()
    docker = docker_cli()
    if not args.skip_docker_check:
        ensure_docker(docker)
    if args.pretrained and not (ROOT / 'pretrained' / 'models.zip').is_file():
        parser.error('Archive préentraînée absente du dépôt.')
    run([docker, 'compose', 'up', '-d', '--build', '--wait', 'mlflow'])
    cmd = [sys.executable, '-m', 'src.pretrained' if args.pretrained else 'src.pipeline']
    if args.train:
        cmd.append('--promote')
    if args.csv:
        cmd.extend(['--csv', args.csv])
    run(cmd)
    if args.train:
        comparison = subprocess.run([sys.executable, '-m', 'src.reproducibility'], cwd=ROOT)
        if comparison.returncode:
            print('Comparaison historique non validee. Consulter le rapport avant utilisation.')
    run([sys.executable, str(ROOT / 'scripts' / 'start_services.py'), '--skip-docker-check'])


if __name__ == '__main__':
    main()
