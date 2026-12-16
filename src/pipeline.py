"""Une commande : extraction, préparation et entraînement enregistré."""
import argparse
from src.ingestion import extract
from src.preprocessing import prepare
from src.training import train

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv')
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--promote', action='store_true')
    args = parser.parse_args()
    train(prepare(extract(args.csv, args.refresh)), args.promote)
