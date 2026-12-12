"""Train-only factual QA replay using the frozen tokenizer and source records."""
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from bios.dataset import read_jsonl
from experiments.diagnose_storage import encode_target
from experiments.evaluate import verify_file
from experiments.manipulation_pilot_data import collate
from experiments.manipulation_pilot_spec import digest, BIO_MANIFEST_SHA256, TOKEN_MANIFEST_SHA256


class QAReplayRecords:
    def __init__(self, source=Path('data/generated/bios_pilot'), tokens=Path('data/generated/tokenized_pilot')):
        source, tokens = Path(source), Path(tokens)
        if digest(source/'manifest.json') != BIO_MANIFEST_SHA256 or digest(tokens/'manifest.json') != TOKEN_MANIFEST_SHA256:
            raise ValueError('Replay lineage changed')
        self.hashes = {}
        for root, names in ((source, ('splits.json','qa_train.jsonl')), (tokens, ('tokenizer.json','report.json'))):
            manifest = json.loads((root/'manifest.json').read_text())
            for name in names:
                verify_file(root, manifest, name)
                self.hashes[str(root/name)] = digest(root/name)
        splits = json.loads((source/'splits.json').read_text())
        self.rows = list(read_jsonl(source/'qa_train.jsonl'))
        if len(self.rows) != 30000 or {r['person_id'] for r in self.rows} != set(splits['train']):
            raise ValueError('Replay requires the complete QA training population')
        if len({r['qa_id'] for r in self.rows}) != 30000:
            raise ValueError('Duplicate replay record')
        tok = Tokenizer.from_file(str(tokens/'tokenizer.json')); tok.no_padding(); tok.no_truncation()
        self.records = []
        for r in self.rows:
            p,t = encode_target(tok,r['prompt'],r['completion'])
            ids = np.array(p+t+[50256],dtype=np.int64)
            if len(ids)>512 or 50256 in ids[:-1]: raise ValueError('Invalid replay EOS or context')
            self.records.append((ids,len(p)))
        self.count = len(self.records)

    def record(self, i):
        if not isinstance(i,(int,np.integer)) or not 0<=i<self.count: raise IndexError(i)
        return self.records[i]

    def training_batch(self, indices, device='cpu'):
        return collate([self.record(i) for i in indices],50256,512,device)
