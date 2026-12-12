"""Package only the new study and its missing diagnostic provenance."""
import json
from pathlib import Path
import tarfile
from experiments.bio_token_repair_spec import NEW, DATA, INPUTS, digest, fingerprints

identities = fingerprints()
extras = (
    'docs/bio_addition_repair_results.json',
    'docs/bio_addition_repair_download_audit_20261126.json',
    'artifacts/bio_addition_repair_review_20261126/lexical_diagnostic.py',
    'artifacts/bio_addition_repair_review_20261126/lexical_diagnostic.json',
    'artifacts/bio_addition_repair_review_20261126/teacher_forced_diagnostic.py',
    'artifacts/bio_addition_repair_review_20261126/teacher_forced_diagnostic.json',
    'artifacts/bio_token_repair_local_tests.log',
)
paths = sorted(set(map(str, (*NEW, INPUTS, *extras, *(p for p in DATA.rglob('*') if p.is_file())))))
archive = Path('artifacts/bio_token_repair_upload.tar.gz')
if archive.exists():
    raise FileExistsError('Do not replace an existing study archive')
with tarfile.open(archive, 'w:gz') as handle:
    for path in paths:
        assert Path(path).is_file(), path
        handle.add(path, arcname=path, recursive=False)
manifest = dict(archive=str(archive), archive_sha256=digest(archive),
                input_sha256=digest(INPUTS), files={p:digest(p) for p in paths},
                frozen_identities=len(identities))
Path('artifacts/bio_token_repair_upload_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
print(json.dumps(dict(files=len(paths),bytes=archive.stat().st_size,archive_sha256=manifest['archive_sha256'])))
