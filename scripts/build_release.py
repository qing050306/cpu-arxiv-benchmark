"""Build a portable source ZIP with an explicit inclusion list and SHA256 manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect():
    manifest = ROOT / "RELEASE_MANIFEST.json"
    reviewed = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    files = {}
    for name, expected in reviewed.items():
        path = ROOT / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT):
            raise ValueError("Invalid manifest path: " + name)
        data = path.read_bytes()
        if len(data) != expected["bytes"] or digest(data) != expected["sha256"]:
            raise ValueError("File differs from reviewed public manifest: " + name)
        files[name] = data
    files[manifest.name] = manifest.read_bytes()
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'dist/cpu-arxiv-benchmark-1.0.0.zip')
    args = parser.parse_args()
    files = collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in files.items():
            info = zipfile.ZipInfo('cpu-arxiv-benchmark/' + name, date_time=(2026, 11, 3, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP CRC check failed.')
        for name, data in files.items():
            if archive.read('cpu-arxiv-benchmark/' + name) != data:
                raise ValueError('ZIP content differs: ' + name)
    temporary.replace(args.output)
    print(json.dumps({'archive': str(args.output.resolve()), 'files': len(files), 'bytes': args.output.stat().st_size,
                      'sha256': digest(args.output.read_bytes())}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
