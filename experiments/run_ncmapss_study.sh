#!/usr/bin/env bash
# Run inside an isolated remote checkout, after acquiring data/ncmapss.zip.
set -euo pipefail
PYTHON=${PYTHON:-.venv/bin/python}
mkdir -p results/ncmapss data/ncmapss
# gdown writes a .part until complete. Survive disconnects via the caller's nohup.
while [[ ! -f data/ncmapss.zip ]]; do sleep 15; done
"$PYTHON" - <<'PY'
import hashlib, json, pathlib, platform, subprocess, time, zipfile
start = time.perf_counter()
archive = pathlib.Path('data/ncmapss.zip')
with archive.open('rb') as f:
    digest = hashlib.file_digest(f, 'sha256').hexdigest()
with zipfile.ZipFile(archive) as z:
    for i in range(1, 8):
        prefix = f'N-CMAPSS_DS{i:02d}'
        names = [n for n in z.namelist() if pathlib.PurePosixPath(n).name.endswith('.h5')
                 and (pathlib.PurePosixPath(n).stem == prefix
                      or pathlib.PurePosixPath(n).stem.startswith(prefix + '-'))]
        if len(names) != 1:
            raise ValueError(f'expected one {prefix} file, found {names}')
        name = names[0]
        target = pathlib.Path('data/ncmapss') / pathlib.PurePosixPath(name).name
        # Stream to a safe basename. ZipFile verifies each member's CRC at EOF.
        with z.open(name) as source, target.open('wb') as dest:
            import shutil
            shutil.copyfileobj(source, dest)
        print('extracted', target, target.stat().st_size, flush=True)
metadata = dict(archive_sha256=digest, archive_bytes=archive.stat().st_size,
                extraction_seconds=time.perf_counter()-start,
                host=platform.node(), platform=platform.platform(),
                lscpu=subprocess.check_output(['lscpu'], text=True),
                memory=subprocess.check_output(['free', '-k'], text=True),
                packages=subprocess.check_output([__import__('sys').executable, '-m', 'pip', 'freeze'], text=True))
metadata['source_sha256'] = {
    name: hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest()
    for name in ('vehicle_datasets.py', 'common.py', 'experiments/reproduce.py',
                 'experiments/ncmapss_benchmark.py')}
pathlib.Path('results/ncmapss/host.json').write_text(json.dumps(metadata, indent=2)+'\n')
PY
start=$(date +%s)
"$PYTHON" -u experiments/ncmapss_benchmark.py --data data/ncmapss --out results/ncmapss
end=$(date +%s)
printf '{"benchmark_wall_seconds": %s}\n' "$((end - start))" > results/ncmapss/timing.json
