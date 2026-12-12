"""Sensitivity check: the existing first-fact diagnostic with initial BIO EOS.

The original diagnostic is intentionally unchanged to preserve prior experiment
fingerprints. This adapter changes only the BIO prompt token lists, delegates
selection/scoring/validation to that diagnostic, and records the intervention.
"""
import argparse
import json
from pathlib import Path

from bios.dataset import sha256, dump_json
from experiments import diagnose_storage as base


def run(args):
    eos = json.loads((args.tokens/'report.json').read_text())['eos_id']
    original_factory = base.make_probes

    def boundary_probes(source, tokenizer, selected, seed):
        qa, bio = original_factory(source, tokenizer, selected, seed)
        for row in bio:
            if row['prompt_ids'][0] == eos:
                raise ValueError('Original prompt already includes EOS')
            row['prompt_ids'] = [eos] + row['prompt_ids']
        return qa, bio

    # Local process only; restore the original function even if evaluation fails.
    base.make_probes = boundary_probes
    try:
        base.run(args)
    finally:
        base.make_probes = original_factory
    path = args.output/'summary.json'
    summary = json.loads(path.read_text())
    summary.update(initial_bio_eos=True, initial_bio_eos_id=eos,
                   boundary_adapter_sha256=sha256(Path(__file__)),
                   prompt_text_caveat='Recorded prompt text omits the prepended EOS token; every BIO prompt token list starts with EOS.')
    dump_json(path, summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=Path('data/generated/bios_pilot'))
    parser.add_argument('--tokens', type=Path, default=Path('data/generated/tokenized_pilot'))
    parser.add_argument('--people', type=int, default=256)
    parser.add_argument('--seed', type=int, default=4915)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.set_defaults(mode='bio')
    run(parser.parse_args())
