"""Preserve incomplete output before retrying an interrupted launcher stage."""
import argparse
import json
from pathlib import Path
import sys
import uuid

from bios.dataset import sha256


def preserve_incomplete(path):
    saved = path.with_name(path.name+'.incomplete-'+uuid.uuid4().hex)
    path.rename(saved)
    print(f'Preserved incomplete output: {saved}', file=sys.stderr)


def prepare_training(path):
    if path.exists() and any(path.iterdir()) and not (path/'checkpoint.pt').exists():
        preserve_incomplete(path)


def evaluation_complete(path):
    if not path.exists():
        return False
    try:
        summary = json.loads((path/'summary.json').read_text())
        if summary['predictions_sha256'] == sha256(path/'predictions.jsonl'):
            return True
    except (OSError, ValueError, KeyError, TypeError):
        pass
    preserve_incomplete(path)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('training', 'evaluation'))
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    if args.action == 'training':
        prepare_training(args.path)
    else:
        print('skip' if evaluation_complete(args.path) else 'run')


if __name__ == '__main__':
    main()
