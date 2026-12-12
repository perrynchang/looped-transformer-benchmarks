import json
from pathlib import Path
import tarfile
from tokenizers import Tokenizer
from experiments.manipulation_pilot_retention import probes
from experiments.manipulation_pilot_runtime import TOKENS

tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
results={}
with tarfile.open('artifacts/fresh_mixed_training_archive04.tar.gz') as archive:
    for mode in ('qa','bio'):
        _,current=probes(mode,tokenizer)
        original=[json.loads(x) for x in archive.extractfile('runs/fresh_mixed_bio_qa_vanilla_4_seed101/'+mode+'_step37384/predictions.jsonl').read().splitlines()]
        assert len(current)==len(original)
        for a,b in zip(current,original):
            for key,value in a.items():
                if key not in ('prompt_ids','target_ids'): assert value==b[key],(mode,key)
            assert a['prompt_ids']==[50256]+tokenizer.encode(a['prompt']).ids
        results[mode]={'records':len(current),'same_order_prompts_targets_metadata':True}
Path('artifacts/manipulation_retention_population_check.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results))
