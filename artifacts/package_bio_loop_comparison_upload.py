"""Package the fixed matched comparison and its historical result provenance."""
import json
from pathlib import Path
import tarfile
from experiments.bio_loop_comparison_spec import NEW, DATA, INPUTS, digest, fingerprints

identities=fingerprints()
extras=('docs/bio_population_repair_results.json','docs/bio_population_repair_download_audit_20261129.json',
        'artifacts/bio_loop_comparison_local_tests.log')
paths=sorted(set(map(str,(*NEW,INPUTS,*extras,*(p for p in DATA.rglob('*') if p.is_file())))))
archive=Path('artifacts/bio_loop_comparison_upload.tar.gz')
if archive.exists():
    raise FileExistsError('Do not replace an existing pilot archive')
with tarfile.open(archive,'w:gz') as handle:
    for path in paths:
        assert Path(path).is_file(),path
        handle.add(path,arcname=path,recursive=False)
manifest=dict(archive=str(archive),archive_sha256=digest(archive),input_sha256=digest(INPUTS),
              files={p:digest(p) for p in paths},frozen_identities=len(identities))
Path('artifacts/bio_loop_comparison_upload_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(dict(files=len(paths),bytes=archive.stat().st_size,archive_sha256=manifest['archive_sha256'])))
