"""Local software checks, not architecture research results or a GPU sweep."""
import argparse
import io
import json
from pathlib import Path
import platform
import time
import unittest
import numpy as np
import torch
from torch.nn import functional as F
from bios.dataset import sha256
from bios.loop_model import ARCHITECTURES, LoopConfig, LoopGPT2RoPE, architecture_counts
from experiments.data import BioTokenStream, QARecords
from experiments.evaluate import greedy_generate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    start=time.monotonic()
    suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_loop_model','tests.test_training'])
    log=io.StringIO()
    result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    (args.output/'tests.log').write_text(log.getvalue())
    if not result.wasSuccessful():raise RuntimeError(log.getvalue())
    tokens=Path('data/generated/tokenized_pilot')
    report=json.loads((tokens/'report.json').read_text())
    bio=BioTokenStream(tokens);qa=QARecords(tokens,'qa_train')
    x,y=bio.batch(2,32,'cpu',np.random.default_rng(4910))
    qx,qy,mask=qa.batch([0,1],512,50256,'cpu')
    checks={}
    for name,(layers,repetitions) in ARCHITECTURES.items():
        torch.manual_seed(101)
        config=LoopConfig(n_layers=layers,repetitions=repetitions)
        model=LoopGPT2RoPE(config)
        optimizer=torch.optim.AdamW(model.parameters(),lr=0.001)
        losses={}
        for phase,a,b,m in [('bio',x,y,None),('qa',qx,qy,mask)]:
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(a,m).flatten(0,1),b.flatten(),ignore_index=-100)
            assert torch.isfinite(loss)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            optimizer.step()
            losses[phase]=dict(loss=float(loss.detach()),gradient_norm=float(norm))
        model.eval()
        generated=greedy_generate(model,[[50256,1,2]],50256,3,'cpu')
        assert len(generated)==1 and 1<=len(generated[0]['ids'])<=3
        checks[name]=dict(counts=architecture_counts(config,report['groups']['biographies']['observed_token_ids']),
                         finite_training_steps=losses,generation_smoke=True)
        print(name,'passed',flush=True)
    sources=['bios/model.py','bios/loop_model.py','experiments/train.py',
             'experiments/architecture_train.py','experiments/architecture_runtime.py','experiments/data.py',
             'experiments/verify_architecture.py','tests/test_loop_model.py','tests/test_training.py']
    summary=dict(status='passed',purpose='CPU software verification only; no research conclusions',
        device='cpu',torch_version=str(torch.__version__),python=platform.python_version(),
        tests_run=result.testsRun,checks=checks,elapsed_seconds=time.monotonic()-start,
        token_report_sha256=sha256(tokens/'report.json'),
        implementation_sha256={name:sha256(Path(name)) for name in sources})
    (args.output/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(dict(status='passed',tests=result.testsRun,report=str(args.output/'report.json'))))


if __name__=='__main__':main()
