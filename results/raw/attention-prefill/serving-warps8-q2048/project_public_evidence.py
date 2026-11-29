"""Build a shareable result projection from privately preserved service originals."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import re
import struct
import tempfile


def digest(content):
    return hashlib.sha256(content).hexdigest()


def token_digest(tokens):
    return digest(struct.pack(f"<{len(tokens)}I", *tokens))


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("private", type=Path)
    cli.add_argument("public", type=Path)
    args = cli.parse_args()
    manifest = json.loads((args.private / "artifact-manifest.json").read_bytes())
    destination = args.public
    if destination.exists():
        raise FileExistsError(destination)
    files = manifest["files"]
    saved = {}
    private = {}
    expected_private = {"long-quality-samples.json", "long-quality-compare.json"}
    if "launcher/long-samples.json" in files:
        expected_private.add("launcher/long-samples.json")
    for role in ("baseline", "warps8_q2048"):
        expected_private.add(f"{role}/long-quality/samples.json.gz")
        for doc in (0, 5, 9, 14):
            for direction in ("request", "response"):
                expected_private.add(f"{role}/long-quality/doc-{doc}/{direction}.http.gz")
    assert expected_private.issubset(files)
    destination.parent.mkdir(parents=True, exist_ok=True)
    public = Path(tempfile.mkdtemp(prefix=destination.name + '.pending-', dir=destination.parent))
    for name, details in files.items():
        source = args.private / name
        content = source.read_bytes()
        assert digest(content) == details["sha256"]
        if name in expected_private:
            private[name] = details
            continue
        if "/long-quality/" in name:
            legal = (
                re.fullmatch(r"(baseline|warps8_q2048)/long-quality/manifest.json", name)
                or re.fullmatch(r"(baseline|warps8_q2048)/long-quality/doc-\d+/(before.prom.gz|after.prom.gz|http-timing.json)", name)
                or re.fullmatch(r"(baseline|warps8_q2048)/long-quality/doc-\d+/(begin|end)/(request.http.gz|response.http.gz|http-timing.json)", name)
            )
            if not legal:
                raise ValueError(f"Review new long-quality artifact before public release: {name}")
        dest = public / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        saved[name] = details

    samples = json.loads((args.private / "long-quality-samples.json").read_bytes())
    for doc in samples["documents"]:
        ids = doc.pop("input_ids")
        assert token_digest(ids) == doc["input_sha256"] and len(ids) == 4096
    write_json(public / "wikitext-input-provenance.json", samples)

    full = json.loads((args.private/"long-quality-compare.json").read_bytes())
    for doc in full["documents"]:
        seqs = doc.pop("greedy_ids")
        lengths = {arm: len(ids) for arm, ids in seqs.items()}
        assert set(lengths.values()) == {64}
        doc["greedy_output_ids_sha256_le_uint32"] = {arm: token_digest(ids) for arm, ids in seqs.items()}
        doc["greedy_output_lengths"] = lengths
        for item in doc["per_token"]:
            item.pop("token_id")
            assert set(item) == {"block","position","baseline_nll","candidate_nll","candidate_minus_baseline_nll"}
    write_json(public / "long-quality-scalar-comparison.json", full)
    index = {
        "remote_run": manifest["remote_run"],
        "revision": manifest["revision"],
        "frozen_sources_at_revision": manifest["frozen_sources_at_revision"],
        "path_mapping": "Relative paths are unchanged; launcher/ contains files from the immediate run parent.",
        "byte_identical_public_files": saved,
        "private_only_files": private,
        "omitted_generated_bytecode": manifest.get("generated_bytecode", {}),
        "public_derivatives": {
            "wikitext-input-provenance.json": "Original sample source, tokenizer, article hashes, offsets, lengths and window hashes with all input token IDs removed.",
            "long-quality-scalar-comparison.json": "Scores and positions, observer data, output token hashes and first divergence from the private comparison. Original gold token IDs and actual generated token sequences are omitted."
        },
        "private_archive_sha256": digest((args.private.parent/"complete.tar.gz").read_bytes()),
        "private_source_manifest_sha256": digest((args.private/"artifact-manifest.json").read_bytes()),
        "public_replay_limits": "Wire replay for timed synthetic performance requests and the eight standard QA results is possible using these public recordings. The four natural-text completions require the private original request and response bytes for full wire replay; a rerun with the pinned source, model and tokenizer yields a new observation."
    }
    write_json(public/"artifact-manifest.json", index)
    public.rename(destination)
    print(len(saved), "byte-identical public records;", len(private), "corpus-specific private records", flush=True)


if __name__ == "__main__":
    main()
