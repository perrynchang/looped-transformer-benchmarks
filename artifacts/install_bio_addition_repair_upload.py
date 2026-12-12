
import hashlib,json,os,tarfile
from pathlib import Path
root=Path(os.environ.get('LOOP_CLUSTER_PROJECT', Path(__file__).resolve().parents[1])).resolve()
os.chdir(root)
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
manifest=json.loads(Path('artifacts/bio_addition_repair_upload_manifest.json').read_text())
assert digest(manifest['archive'])==manifest['archive_sha256']
with tarfile.open(manifest['archive']) as tar:
    members=tar.getmembers()
    assert len(members)==len(manifest['files']) and {m.name for m in members}==set(manifest['files'])
    contents={}
    for m in members:
        p=Path(m.name)
        assert m.isfile() and not p.is_absolute() and '..' not in p.parts
        b=tar.extractfile(m).read()
        assert hashlib.sha256(b).hexdigest()==manifest['files'][m.name]
        if p.exists():assert digest(p)==manifest['files'][m.name],('Existing file differs',str(p))
        contents[m.name]=b
inputs=json.loads(contents['docs/bio_addition_repair_inputs.json'])
problems=[]
for name,h in inputs['source_sha256'].items():
    if name in contents:actual=hashlib.sha256(contents[name]).hexdigest()
    elif Path(name).is_file():actual=digest(name)
    else:problems.append({'path':name,'problem':'missing'});continue
    if actual!=h:problems.append({'path':name,'problem':'different','actual':actual,'expected':h})
if problems:
    print(json.dumps({'status':'blocked_before_install','problems':problems},indent=2));raise SystemExit(2)
for arch,c in inputs['checkpoints'].items():
    assert digest(c['path'])==c['sha256'],arch
assert not Path('runs/bio_addition_repair_20261122').exists()
for name,b in contents.items():
    p=Path(name)
    if p.exists():continue
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.upload-tmp');temp.write_bytes(b);temp.replace(p)
record=dict(status='passed',archive_sha256=manifest['archive_sha256'],input_sha256=manifest['input_sha256'],files_installed_or_identical=len(contents),frozen_sources_verified=len(inputs['source_sha256']),original_checkpoints_verified=3)
Path('artifacts/bio_addition_repair_upload_verification.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
