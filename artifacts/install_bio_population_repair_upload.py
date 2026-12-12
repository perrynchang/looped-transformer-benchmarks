"""Install the frozen new study only after validating all staged/current inputs."""
import hashlib
import json
import os
from pathlib import Path
import tarfile

root = Path(os.environ.get('LOOP_CLUSTER_PROJECT', Path(__file__).resolve().parents[1])).resolve()
os.chdir(root)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

manifest = json.loads(Path('artifacts/bio_population_repair_upload_manifest.json').read_text())
assert digest(manifest['archive']) == manifest['archive_sha256']
with tarfile.open(manifest['archive']) as archive:
    members = archive.getmembers()
    assert len(members) == len(manifest['files']) and {m.name for m in members} == set(manifest['files'])
    contents = {}
    for member in members:
        path = Path(member.name)
        assert member.isfile() and not path.is_absolute() and '..' not in path.parts
        value = archive.extractfile(member).read()
        assert hashlib.sha256(value).hexdigest() == manifest['files'][member.name]
        if path.exists():
            assert digest(path) == manifest['files'][member.name], ('Existing file differs', str(path))
        contents[member.name] = value
inputs = json.loads(contents['docs/bio_population_repair_inputs.json'])
problems = []
for name, expected in inputs['source_sha256'].items():
    if name in contents:
        actual = hashlib.sha256(contents[name]).hexdigest()
    elif Path(name).is_file():
        actual = digest(name)
    else:
        problems.append(dict(path=name, problem='missing'))
        continue
    if actual != expected:
        problems.append(dict(path=name, problem='different', actual=actual, expected=expected))
if problems:
    print(json.dumps(dict(status='blocked_before_install', problems=problems), indent=2))
    raise SystemExit(2)
assert digest('runs/bio_addition_repair_20261122/vanilla_6_w384/training/checkpoint_step100000.pt') == inputs['parent_sha256']
assert not Path('runs/bio_population_repair_20261126').exists()
for name, value in contents.items():
    path = Path(name)
    if path.exists():
        continue
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.upload-tmp')
    temporary.write_bytes(value)
    temporary.replace(path)
record = dict(status='passed', archive_sha256=manifest['archive_sha256'],
              input_sha256=manifest['input_sha256'], files_installed_or_identical=len(contents),
              frozen_sources_verified=len(inputs['source_sha256']), parent_checkpoint_verified=True)
Path('artifacts/bio_population_repair_upload_verification.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record, indent=2))
