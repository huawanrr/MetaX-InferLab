"""Check frozen weight files by size and, optionally, their recorded digest."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(path, record, full):
    actual = path.stat().st_size
    if actual != record["bytes"]:
        raise ValueError(f"Unexpected size for {path}: got {actual}, expected {record['bytes']}")
    # Small files use Git blob IDs; LFS payloads use SHA-256 hashes over the raw file.
    method = record["algorithm"]
    if not full and path.suffix == ".safetensors":
        return "size"
    if method == "sha256":
        digest = hashlib.sha256()
    elif method == "git-blob-sha1":
        digest = hashlib.sha1(f"blob {actual}\0".encode())
    else:
        raise ValueError(f"Unknown manifest algorithm: {method}")
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != record["digest"]:
        raise ValueError(f"Digest mismatch: {path}")
    return method


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_root", type=Path)
    parser.add_argument("--full", action="store_true", help="Also rehash complete safetensors shards")
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[2] / "configs/models/verified-files.json"
    for model, details in json.loads(manifest.read_text(encoding="utf-8")).items():
        for name, record in details["files"].items():
            result = verify(args.model_root / model / name, record, args.full)
            print(model, name, result, flush=True)


if __name__ == "__main__":
    main()
