"""Build private token windows from a pinned WikiText-2 raw test parquet."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
from urllib.request import urlopen

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATA_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
URL = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REVISION}/{DATA_FILE}"
PARQUET_SHA = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
PREFIX, TARGET, SAMPLES = 128, 128, 16


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tokens_sha(ids):
    return digest(struct.pack(f"<{len(ids)}I", *ids))


def articles(rows):
    heading = None
    body = []
    for index, value in enumerate(rows):
        line = value.strip()
        if not line:
            continue
        words = line.split()
        if words[0] == "=" and words[-1] == "=":
            if len(words) >= 3 and words[1] != "=" and words[-2] != "=":
                if heading is not None:
                    yield heading, index, "\n".join(body)
                heading, body = index, []
        elif heading is not None:
            body.append(line)
    if heading is not None:
        yield heading, len(rows), "\n".join(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="download if parquet is missing")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="private scratch JSON")
    args = parser.parse_args()
    if not args.parquet.exists() and args.download:
        with urlopen(URL, timeout=90) as response:
            data = response.read()
        if digest(data) != PARQUET_SHA:
            raise ValueError("Downloaded parquet SHA-256 differs from the pinned LFS object")
        with args.parquet.open("xb") as file:
            file.write(data)
    if digest(args.parquet.read_bytes()) != PARQUET_SHA:
        raise ValueError("Input must be the pinned WikiText-2 raw test parquet")

    import pyarrow.parquet as parquet
    import tokenizers

    tokenizer_path = args.model_dir / "tokenizer.json"
    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    rows = parquet.read_table(args.parquet, columns=["text"])["text"].to_pylist()
    eligible = []
    width = PREFIX + TARGET
    for first_row, end_row, body in articles(rows):
        ids = tokenizer.encode(body, add_special_tokens=False).ids
        if len(ids) >= width:
            eligible.append((first_row, end_row, digest(body.encode("utf-8")), ids))
    if len(eligible) < SAMPLES:
        raise ValueError("Too few eligible distinct articles")
    windows = []
    for i in range(SAMPLES):
        rank = (2 * i + 1) * len(eligible) // (2 * SAMPLES)
        first_row, end_row, body_sha, ids = eligible[rank]
        seed = digest(f"inferlab-wt2-v1/{body_sha}".encode("ascii"))
        offset = int(seed, 16) % (len(ids) - width + 1)
        window = ids[offset:offset + width]
        windows.append({"sample": i, "eligible_rank": rank, "article_rows": [first_row, end_row],
                        "article_sha256": body_sha, "article_tokens": len(ids), "offset": offset,
                        "window_sha256": tokens_sha(window), "prefix_sha256": tokens_sha(window[:PREFIX]),
                        "target_sha256": tokens_sha(window[PREFIX:]), "token_ids": window})
    manifest = {"source": URL, "revision": REVISION, "parquet_sha256": PARQUET_SHA,
                "dataset_card": f"https://huggingface.co/datasets/Salesforce/wikitext/blob/{REVISION}/README.md",
                "dataset_card_licenses": ["cc-by-sa-3.0", "gfdl"],
                "tokenizer_sha256": digest(tokenizer_path.read_bytes()), "tokenizers_version": tokenizers.__version__,
                "input_rows": len(rows), "eligible_articles": len(eligible),
                "prefix_tokens": PREFIX, "target_tokens": TARGET, "sampling": "stratified-midpoint-v1",
                "special_tokens_added": False}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"manifest": manifest, "samples": windows}, stream)
    print(f"Prepared {len(windows)} private windows from {len(eligible)} eligible articles")


if __name__ == "__main__":
    main()
