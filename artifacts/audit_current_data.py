"""Semantic data and every-record token audit; no model/test-set evaluation."""
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from bios.dataset import read_jsonl,sha256
from bios.validate import validate_dataset
from bios.manipulation_validate import validate_manipulation


def main():
    base=Path('data/generated');bio=base/'bios_pilot';manip=base/'manipulation_pilot';tokens=base/'tokenized_pilot'
    result=dict(bio=validate_dataset(bio),manipulation=validate_manipulation(manip),files={},groups={})
    for root in (bio,manip,tokens):
        manifest=json.loads((root/'manifest.json').read_text())
        for name,info in manifest['files'].items():
            p=root/name
            assert p.stat().st_size==info['bytes'] and sha256(p)==info['sha256'],str(p)
        result['files'][str(root)]=len(manifest['files'])
    report=json.loads((tokens/'report.json').read_text());tokenizer=Tokenizer.from_file(str(tokens/'tokenizer.json'))
    tokenizer.no_padding();tokenizer.no_truncation()
    assert tokenizer.get_vocab_size()==50257 and tokenizer.token_to_id('<|endoftext|>')==50256
    assert report['source_manifests']=={'bio':sha256(bio/'manifest.json'),'manipulation':sha256(manip/'manifest.json')}
    for name,info in report['groups'].items():
        source=(bio if info['format'] in (None,'qa') else manip)/info['source_filename']
        assert sha256(source)==info['source_sha256']
        ids=np.memmap(tokens/f'{name}.tokens.bin',dtype='<u2',mode='r')
        offsets=np.memmap(tokens/f'{name}.offsets.bin',dtype='<u8',mode='r')
        starts=np.memmap(tokens/f'{name}.loss_start.bin',dtype='<u4',mode='r')
        assert len(offsets)==info['records']+1 and len(starts)==info['records']
        assert offsets[0]==0 and offsets[-1]==len(ids)==info['tokens']
        maximum=0;count=0
        for i,row in enumerate(read_jsonl(source)):
            target=row if info['format']=='qa' else row[info['format']] if info['format'] else None
            text=target['prompt']+target['completion'] if target else row['text']
            record=ids[offsets[i]:offsets[i+1]].tolist()
            assert record[-1]==50256 and 50256 not in record[:-1]
            assert tokenizer.decode(record[:-1],skip_special_tokens=False)==text
            assert tokenizer.encode(text,add_special_tokens=False).ids==record[:-1]
            if target:
                prompt=tokenizer.encode(target['prompt'],add_special_tokens=False).ids
                assert starts[i]==len(prompt) and record[:starts[i]]==prompt
                assert tokenizer.decode(record[starts[i]:-1],skip_special_tokens=False)==target['completion']
                assert 0<starts[i]<len(record)-1
            else:assert starts[i]==0
            maximum=max(maximum,len(record));count+=1
        assert count==info['records'] and maximum==info['length_including_eos']['max'] and maximum<=512
        result['groups'][name]=dict(records=count,tokens=len(ids),max_length=maximum,status='passed')
        print(name,count,'passed',flush=True)
    result.update(status='passed',heldout_files_read_for_structural_validation=True,test_predictions_generated=False)
    Path('artifacts/project_audit_post_adaptation/data.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
