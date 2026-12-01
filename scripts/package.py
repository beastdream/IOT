"""Package source, built dashboard and existing models; exclude credentials and runtime data."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'dist'/'shsms-0.1.0.zip'
DIRECTORIES=['backend','frontend','models','firmware','migrations','scripts','docs','benchmarks']
FILES=['README.md','ARCHITECTURE.md','IMPLEMENTATION_PLAN.md','PROJECT_STATUS.md','.env.example','.gitignore']

def include(path):
    relative=path.relative_to(ROOT)
    if relative.parts[0]=='benchmarks' and path.suffix!='.json': return False
    return (path.is_file() and not any(p in {'node_modules','__pycache__','.git','npm-cache'} for p in relative.parts)
            and path.suffix not in {'.pyc','.tsbuildinfo'} and path.name not in {'config.h','passwords','.env'}
            and 'mqtt-data' not in relative.parts)

def main():
    paths=[ROOT/name for name in FILES]
    for directory in DIRECTORIES: paths.extend(p for p in (ROOT/directory).rglob('*') if include(p))
    if not (ROOT/'frontend/dist/index.html').exists(): raise SystemExit('Build frontend before packaging')
    OUTPUT.parent.mkdir(exist_ok=True)
    manifest={}
    with zipfile.ZipFile(OUTPUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(set(paths)):
            if not include(path): continue
            name=path.relative_to(ROOT).as_posix()
            with path.open('rb') as file: manifest[name]=hashlib.file_digest(file,'sha256').hexdigest()
            archive.write(path,name)
        archive.writestr('PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(OUTPUT) as archive:
        names=archive.namelist()
        assert '.env' not in names
        assert not any('node_modules/' in name or name.startswith('data/') for name in names)
        assert archive.testzip() is None
    print(f'Package verified: {OUTPUT} ({OUTPUT.stat().st_size/1048576:.1f} MiB, {len(manifest)} files)')

if __name__=='__main__': main()
