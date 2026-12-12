"""Balanced Cartesian product of training people and independently supplied months."""
import hashlib
import json
import numpy as np
from tokenizers import Tokenizer
from experiments.diagnose_storage import encode_target
from experiments.manipulation_pilot_data import TaskRecords, collate
from experiments.manipulation_pilot_scoring import metadata
from experiments.month_architecture_runtime import SOURCE, TOKENS
from experiments.month_supplied_fact import INSTRUCTION


class SuppliedMonthRecords:
    def __init__(self):
        source = TaskRecords(SOURCE, TOKENS, 'birth_month_even', 'direct', 'train')
        people, rules = metadata(SOURCE)
        splits = json.loads((SOURCE/'source_splits.json').read_text())
        if len(source.rows) != 5000 or {r['person_ids'][0] for r in source.rows} != set(splits['train']):
            raise ValueError('Expected complete training population')
        self.hashes = source.hashes
        self.people, self.rules, self.rows = people, rules, source.rows
        self.tokenizer = Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
        self.tokenizer.no_padding(); self.tokenizer.no_truncation()
        self.records = []
        chain = hashlib.sha256()
        for row in self.rows:
            person = people[row['person_ids'][0]]
            if row['operand_values'] != [person['birth_month']]:
                raise ValueError('Source month mismatch')
            for month in range(1, 13):
                prompt, completion = self.text(row, month)
                p, t = encode_target(self.tokenizer, prompt, completion)
                ids = np.array(p+t+[50256], dtype=np.int64)
                if len(ids) > 512 or 50256 in ids[:-1] or len(t) != 2:
                    raise ValueError('Bad supplied fact token boundary/context/target')
                self.records.append((ids, len(p)))
                chain.update(json.dumps([row['example_id'], month, prompt, completion,
                                        ids.tolist(), len(p)], separators=(',', ':')).encode()+b'\n')
        self.count = len(self.records)
        self.product_sha256 = chain.hexdigest()

    def text(self, row, month):
        if type(month) is not int or not 1 <= month <= 12:
            raise ValueError('Invalid month')
        person = self.people[row['person_ids'][0]]
        prompt = INSTRUCTION+f'Fact: {person["full_name"]} was born in {self.rules["months"][month-1]}.\n'+row['direct']['prompt']
        return prompt, ' Yes.' if month % 2 == 0 else ' No.'

    def record(self, index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < self.count:
            raise IndexError(index)
        return self.records[index]

    def target_ids(self, index):
        ids, start = self.record(index)
        return ids[start:].tolist()

    def training_batch(self, indices, device='cpu'):
        return collate([self.record(i) for i in indices], 50256, 512, device)
