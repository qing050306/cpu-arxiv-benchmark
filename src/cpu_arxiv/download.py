"""Download the official dataset and extract only required, verified files."""
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import urllib.request
import zipfile
from .io import file_hash

DATASET_URL = "https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"


def extract_raw(archive, destination, expected_hashes):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Choose a new dataset directory; existing data will not be overwritten.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="arxiv-extract-", dir=destination.parent) as temp:
        stage = Path(temp) / "arxiv"
        (stage / "raw").mkdir(parents=True)
        found = set()
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                normalized = member.filename.replace("\\", "/")
                parts = PurePosixPath(normalized).parts
                if ".." in parts or normalized.startswith("/") or any(":" in p for p in parts):
                    raise ValueError("Unsafe archive member: " + member.filename)
                if len(parts) != 3 or parts[0] != "arxiv" or parts[1] != "raw" or parts[2] not in expected_hashes:
                    continue
                name = parts[2]
                if name in found or member.file_size > 1024 ** 3:
                    raise ValueError("Duplicate or unexpectedly large data file.")
                with source.open(member) as incoming, (stage / "raw" / name).open("wb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
                if file_hash(stage / "raw" / name) != expected_hashes[name]:
                    raise ValueError("Dataset checksum mismatch: " + name)
                found.add(name)
        if found != set(expected_hashes):
            raise ValueError("Archive does not contain the six expected raw data files.")
        # Atomic rename inside the explicitly selected dataset parent.
        stage.rename(destination)
    return destination


def download(destination, config, archive=None):
    if archive:
        return extract_raw(archive, destination, config["raw_sha256"])
    with tempfile.TemporaryDirectory(prefix="cpu-arxiv-download-") as temp:
        archive_path = Path(temp) / "arxiv.zip"
        request = urllib.request.Request(DATASET_URL, headers={"User-Agent": "cpu-arxiv-benchmark/1.0"})
        print("Downloading the official ogbn-arxiv archive...", flush=True)
        with urllib.request.urlopen(request, timeout=120) as response, archive_path.open("wb") as target:
            shutil.copyfileobj(response, target)
        return extract_raw(archive_path, destination, config["raw_sha256"])
