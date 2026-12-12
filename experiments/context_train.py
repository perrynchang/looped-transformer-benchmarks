"""Relevant-fact QA positive control; unchanged base trainer and QA sample order."""
from pathlib import Path

import torch

from bios.dataset import sha256
from experiments import train
from experiments.data import QARecords


import json
import numpy as np
from tokenizers import Tokenizer
from bios.dataset import read_jsonl
from experiments.diagnose_storage import encode_target
from experiments.evaluate import verify_file

SOURCE = Path('data/generated/bios_pilot')
TEMPLATES = {
    'birth_date': '{name} was born on {value}.',
    'birth_city': '{name} was born in {value}.',
    'university': '{name} attended {value}.',
    'major': '{name} studied {value}.',
    'employer': '{name} works for {value}.',
    'company_city': "{name}'s employer is located in {value}.",
}


def context_prompt(row, entity):
    value = entity[row['attribute']]
    if row['answer'] != value or row['person_id'] != entity['person_id']:
        raise ValueError('Fact/QA mismatch')
    fact = TEMPLATES[row['attribute']].format(name=entity['full_name'], value=value)
    return 'Fact: ' + fact + '\n' + row['prompt']


def provenance():
    names = ('manifest.json','entities.jsonl','splits.json','qa_train.jsonl')
    manifest = json.loads((SOURCE/'manifest.json').read_text())
    for name in names[1:]: verify_file(SOURCE,manifest,name)
    return {str(SOURCE/name):sha256(SOURCE/name) for name in names}


class ContextQARecords(QARecords):
    def __init__(self, root, group):
        if group != 'qa_train': raise ValueError('Only QA train may be adapted')
        super().__init__(root,group)
        tokenizer = Tokenizer.from_file(str(Path(root)/'tokenizer.json'))
        tokenizer.no_padding(); tokenizer.no_truncation()
        report = json.loads((Path(root)/'report.json').read_text())
        if report['source_manifests']['bio'] != sha256(SOURCE/'manifest.json'):
            raise ValueError('Source mismatch')
        provenance()
        entities = {r['person_id']:r for r in read_jsonl(SOURCE/'entities.jsonl')}
        people = set(json.loads((SOURCE/'splits.json').read_text())['train'])
        rows=list(read_jsonl(SOURCE/'qa_train.jsonl'))
        if len(rows)!=self.count: raise ValueError('QA count mismatch')
        ids=[]; offsets=[0]; starts=[]
        for i,row in enumerate(rows):
            if row['person_id'] not in people: raise ValueError('Non-training person')
            original=tokenizer.encode(row['prompt']+row['completion']).ids+[report['eos_id']]
            if original!=self.tokens[self.offsets[i]:self.offsets[i+1]].tolist():
                raise ValueError('Original QA order/token mismatch')
            prompt,target=encode_target(tokenizer,context_prompt(row,entities[row['person_id']]),row['completion'])
            ids.extend(prompt+target+[report['eos_id']]); offsets.append(len(ids)); starts.append(len(prompt))
        self.tokens=np.array(ids,dtype=np.int64)
        self.offsets=np.array(offsets,dtype=np.int64)
        self.loss_starts=np.array(starts,dtype=np.int64)
        self.max_length=int(np.diff(self.offsets).max())


def main():
    adapter_hash = sha256(Path(__file__))
    source_hashes = provenance()
    parse = train.parse_args
    validate = train.validate_resume
    save = torch.save

    def args_checked():
        args = parse()
        if args.phase != 'qa' or args.group != 'qa_train':
            raise ValueError('Context adapter is restricted to qa_train adaptation')
        return args

    def resume_checked(state, model_config, contract):
        if state.get('context_adapter_sha256') != adapter_hash or state.get('context_source_sha256') != source_hashes:
            raise ValueError('Resume requires the identical context adapter and source')
        validate(state, model_config, contract)

    def save_annotated(obj, *args, **kwargs):
        if isinstance(obj, dict) and 'training_contract' in obj:
            obj = dict(obj, context_adapter_sha256=adapter_hash, context_source_sha256=source_hashes)
        return save(obj, *args, **kwargs)

    original_records = train.QARecords
    train.parse_args, train.validate_resume, train.QARecords = args_checked, resume_checked, ContextQARecords
    torch.save = save_annotated
    try:
        train.main()
    finally:
        train.parse_args, train.validate_resume, train.QARecords = parse, validate, original_records
        torch.save = save


if __name__ == '__main__':
    main()
