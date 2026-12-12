"""QA trainer adapter: prepend EOS to inputs without supervising the prefix.

Keeps the established trainer intact and fingerprints this adapter in every
checkpoint, including periodic checkpoints that may be used after interruption.
"""
from pathlib import Path

import torch

from bios.dataset import sha256
from experiments import train
from experiments.data import QARecords


def prepend_boundary(x, labels, mask, eos):
    batch = x.shape[0]
    return (torch.cat((torch.full((batch, 1), eos, dtype=x.dtype, device=x.device), x), dim=1),
            torch.cat((torch.full((batch, 1), -100, dtype=labels.dtype, device=labels.device), labels), dim=1),
            torch.cat((torch.ones((batch, 1), dtype=torch.bool, device=mask.device), mask), dim=1))


class BoundaryQARecords(QARecords):
    def batch(self, indices, context_length, pad_id, device):
        x, labels, mask = super().batch(indices, context_length-1, pad_id, device)
        return prepend_boundary(x, labels, mask, pad_id)


def main():
    adapter_hash = sha256(Path(__file__))
    parse = train.parse_args
    validate = train.validate_resume
    save = torch.save

    def args_checked():
        args = parse()
        if args.phase != 'qa' or args.group != 'qa_train':
            raise ValueError('Boundary adapter is restricted to qa_train adaptation')
        return args

    def resume_checked(state, model_config, contract):
        if state.get('qa_initial_eos') is not True or state.get('qa_eos_adapter_sha256') != adapter_hash:
            raise ValueError('Resume requires the identical initial-EOS adapter')
        validate(state, model_config, contract)

    def save_annotated(obj, *args, **kwargs):
        if isinstance(obj, dict) and 'training_contract' in obj:
            obj = dict(obj, qa_initial_eos=True, qa_eos_adapter_sha256=adapter_hash)
        return save(obj, *args, **kwargs)

    original_records = train.QARecords
    train.parse_args, train.validate_resume, train.QARecords = args_checked, resume_checked, BoundaryQARecords
    torch.save = save_annotated
    try:
        train.main()
    finally:
        train.parse_args, train.validate_resume, train.QARecords = parse, validate, original_records
        torch.save = save


if __name__ == '__main__':
    main()
