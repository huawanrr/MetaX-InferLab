"""Verify a SHA256-pinned complete tar.gz, retain it privately, publish stage-1 raw evidence and summaries.

The full original must be available for a fresh private HTTP replay. Supply a new
public directory and processed JSON. The preceding study's replay helpers are
loaded from --repo; all outputs are written only after both replay modes agree.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

import replay


def save(path, data):
    path.write_bytes((json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())


def unpack(archive, scratch, digest):
    if not re.fullmatch(r"[a-f0-9]{64}",digest):
        raise ValueError("Expected the complete SHA256 from the source host")
    with archive.open("rb") as stream:
        actual = hashlib.file_digest(stream,"sha256").hexdigest()
    replay.require(actual == digest, "Transfer SHA256 mismatch")
    scratch.mkdir()
    seen = {}
    with tarfile.open(archive,"r:gz") as tar:
        for entry in tar:
            name = PurePosixPath(entry.name)
            replay.require(not name.is_absolute() and ".." not in name.parts and
                           not any("\\" in p or ":" in p for p in name.parts), "Unexpected archive path")
            if entry.isdir():
                continue
            replay.require(entry.isfile() and name not in seen and name.parts, "Unexpected archive member")
            path = scratch.joinpath(*name.parts)
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as out, tar.extractfile(entry) as src:
                shutil.copyfileobj(src,out)
            seen[name] = digest_blob(path.read_bytes())
    roots = [p.parent for p in scratch.rglob("candidate.txt")
             if p.read_text().strip() == replay.TRIAL and (p.parent/"modules/manifest.json").is_file()]
    replay.require(len(roots) == 1, "Expected one stage-1 run")
    parent = roots[0].relative_to(scratch)
    outside = {path.as_posix():info for path,info in seen.items()
               if not path.is_relative_to(PurePosixPath(parent.as_posix()))}
    return roots[0], outside


def digest_blob(data):
    return {"bytes":len(data),"sha256":replay.sha(data)}


def project(root, target, digest, script_dir, repo, outside=None, unpacked=None):
    sse, wire, _ = replay.setup(repo)
    cases = set(wire["WINDOWS"])
    only_private = {"long-quality-compare.json", "long-quality-samples.json"}
    for role in replay.ARMS:
        only_private.add(f"{role}/long-quality/samples.json.gz")
        for doc in cases:
            for side in ("request","response"):
                only_private.add(f"{role}/long-quality/doc-{doc}/{side}.http.gz")
    retained, omitted, bytecode = {}, {}, {}
    target.mkdir()
    for source in sorted(root.rglob("*")):
        if not source.is_file():
            continue
        name = source.relative_to(root).as_posix()
        content = source.read_bytes()
        info = digest_blob(content)
        if source.suffix == ".pyc" or "__pycache__" in source.parts:
            bytecode[name] = info
            continue
        private = name in only_private
        if name.startswith("launcher/") and (source.name.endswith("samples.json") or source.name.endswith("samples.json.gz")):
            private = True
        if name == "artifact-manifest.json":
            private = True
        if private:
            omitted[name] = info
            continue
        if "/long-quality/" in name:
            tail = name.split("/long-quality/",1)[1]
            approved = re.fullmatch(r"manifest\.json|doc-(0|5|9|14)/(before\.prom\.gz|after\.prom\.gz|http-timing\.json|rank-[0-3]\.jsonl\.gz|(begin|end)/(request\.http\.gz|response\.http\.gz|http-timing\.json))",tail)
            replay.require(approved, "Review new natural-text file before projection: "+name)
        replay.require(info["bytes"] < 95_000_000,"Review large public artifact: "+name)
        dest = target/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(content)
        retained[name] = info
    extra = {}
    for archive_path, info in (outside or {}).items():
        path = unpacked / archive_path
        if path.parent == root.parent and path.name in ("driver.log","driver.pid"):
            dest = target/"launcher"/path.name
            dest.parent.mkdir(parents=True,exist_ok=True)
            require_identical = not dest.exists() or dest.read_bytes() == path.read_bytes()
            replay.require(require_identical,"Duplicate external driver log with different bytes")
            shutil.copyfile(path,dest)
            retained[dest.relative_to(target).as_posix()] = info
            extra[archive_path] = {**info,"public":dest.relative_to(target).as_posix()}
        else:
            extra[archive_path] = {**info,"public":None}
    replay.require(only_private.issubset(omitted), "Missing private originals")
    samples = replay.load(root/"long-quality-samples.json")
    for doc in samples["documents"]:
        ids = doc.pop("input_ids")
        replay.require(sse["ids_hash"](ids) == doc["input_sha256"],"Source ID SHA")
    save(target/"wikitext-input-provenance.json",samples)
    comp = replay.load(root/"long-quality-compare.json")
    for doc in comp["documents"]:
        outputs = doc.pop("greedy_ids")
        doc["greedy_output_lengths"] = {a:len(v) for a,v in outputs.items()}
        doc["greedy_output_ids_sha256_le_uint32"] = {a:sse["ids_hash"](v) for a,v in outputs.items()}
        for row in doc["per_token"]:
            row.pop("token_id")
            replay.require(set(row) == {"block","position","baseline_nll","candidate_nll","candidate_minus_baseline_nll"},"Unexpected scalar fields")
    save(target/"long-quality-scalar-comparison.json",comp)
    for src in ("replay.py","project.py"):
        shutil.copyfile(script_dir/src,target/src)
    (target/".gitattributes").write_bytes(b"# Preserve the original recorded bytes when core.autocrlf is enabled.\n* -text\n")
    index = {"private_archive_sha256":digest,"revision":(root/"source-commit.txt").read_text().strip(),
             "byte_identical_public_files":retained, "private_only_files":omitted, "generated_bytecode":bytecode,
             "archive_members_outside_run":extra,
             "public_derivatives":{"wikitext-input-provenance.json":"Pinned source and input digests, with natural token sequences omitted.",
                                   "long-quality-scalar-comparison.json":"Positions and original NLLs, generated lengths and hashes, without original token sequences."}}
    save(target/"artifact-manifest.json",index)
    return index


def run_replay(script, root, repo, output, private=False):
    args = [sys.executable,"-B",str(script),str(root),"--repo",str(repo),"--output",str(output)]
    if private:
        args.append("--private")
    subprocess.run(args,check=True)


def write_readme(target, result):
    perf, quality, long = (result[k] for k in ("performance","fixed_qa","natural_quality"))
    labels = {"baseline":"全局 8 warps 对照",replay.TRIAL:"滑窗 stage 1 候选"}
    order = " → ".join(labels[name] for name in result["runtime"]["arm_order"])
    rows = []
    for n, cells in perf["measured_medians"].items():
        row = [f"{int(n):,}"]
        for metric in ("ttft_ms","wall_ms","tpot_ms"):
            if metric in cells:
                values = cells[metric]
                divisor = 1 if metric == "tpot_ms" else 1000
                row.append(" → ".join(f"{values[k]/divisor:.3f}" for k in replay.NAMES))
                if metric != "tpot_ms":
                    row.append(f"{values['relative_change_of_medians']:+.2%}")
            else:
                row.append("多 token 合并到达")
        rows.append("| "+" | ".join(row)+" |")
    rows = "\n".join(rows)
    qa = " → ".join(f"{v}/8" for v in quality["normalized_correct"])
    nz = long["gate"]["different_gold_nll"]
    div = long["gate"]["different_greedy_documents"]
    scores = long["score_summary"]
    lense = []
    for arm,records in long["launches"].items():
        lense.append(f"- `{arm}`：" + "，".join(
            f"H{v['head_dim']} 的 {v['launches']:,} 次调用为 {v['compiled_num_warps']} warps / {v['compiled_num_stages']} stages"
            for v in records) + "。")
    coverage = "\n".join(lense)
    output = f"""# 31B 四卡服务 · 滑窗 Attention 的流水级数

两臂都使用 Gemma 4 31B IT、BF16、TP4 和全局层 8 warps。候选只把 2,048-token 完整分块中 H256 滑窗层的流水级数从 3 调到 1，两次服务都使用每卡 36 GiB KV 预算。四次池快照的 GPU block 数均为 58,982，抢占计数均为零。[实际启动参数与四卡指纹](runtime-pair.json) · [KV 快照对照](kv-pair.json)

## 同一批请求的时延

每种输入先热身一次，再发送三轮正式请求。表中使用各臂三轮中位数，固定单并发、贪心输出 128 个 token。每对输入与采样参数相同，每次使用独立缓存盐。实际运行顺序为 **{order}**，两臂分别在一次服务进程的生命周期内测完，顺序与时段效应仍在。[现场逐轮配对](performance-compare.json) · [独立重放](independent-replay.json)

| 输入 token | 首 token 时延，对照 → 候选（s） | 变化 | 整次请求，对照 → 候选（s） | 变化 | TPOT，对照 → 候选（ms） |
|---:|---:|---:|---:|---:|---:|
{rows}

16 条性能响应（含热身）逐条解开 SSE 后，八对生成序列的 1,024 个位置中有 {perf['total_matching_generated_positions_including_warmup']:,} 个 ID 相同。每次请求的服务端计数都显示输入全量本地计算，前缀命中、外部 KV 均为零。首 token 时刻来自承载第一个输出 ID 的 SSE 行。整次墙钟以读到 `[DONE]` 后单独的一次单调时钟采样为终点，实测两者最大相隔 {perf['maximum_wall_minus_wire_done_ms']:.6f} ms。[一个正式请求的原始 SSE](baseline/perf/i8192-r1/response.sse.gz) · [到达时间](baseline/perf/i8192-r1/line-arrivals-ms.json)

## 质量与实际分派

八道固定问答的规范化正确数为 {qa}，{quality['exact_output_id_pairs']}/8 对生成 ID 完全相同。另对四篇固定 WikiText 窗口，在每篇两个完整分块的末尾各选 128 个位置。1,024 个参考位置中有 {nz} 个 NLL 不同，平均 NLL 为 {scores['baseline_mean_nll']:.6f} → {scores['candidate_mean_nll']:.6f} nats/token。四篇各续写 64 个 token，其中 {div} 篇出现生成 ID 分叉。此结果描述这些固定样本。[固定八题](quality-compare.json) · [自然文逐位置 NLL](long-quality-scalar-comparison.json) · [语料与 tokenizer 指纹](wikitext-input-provenance.json)

计时期间四个 rank 的观察器均关闭。四篇自然文质量请求各自用 begin/end RPC 包围，32 份原始 JSONL 逐条保留每层实际返回的 Triton 编译元数据。可结合服务进程实际装载的机器码与单算子编译产物逐卡核对。[服务与微基准机器码](../window-stage1-serving-codegen/README.md)

{coverage}

## 复算

仓库根目录运行以下命令。公开记录可重放性能 SSE、固定问答、KV 配置、自然文逐位置标量和每个 rank 的原始 launch。完整自然文 HTTP 已在本地私有原件上另做一次重放，两次得到相同摘要。公开证据保留每篇输入与生成 ID 序列的哈希，原始文件的尺寸与 SHA256 列入清单。[文件清单](artifact-manifest.json) · [控制释放](baseline/release.json) · [候选释放]({replay.TRIAL}/release.json)

```bash
p=results/raw/attention-prefill/serving-window-stage1
tmp=$(mktemp -d)
python3 "$p/replay.py" "$p" --repo . --output "$tmp/replay.json"
cmp "$p/independent-replay.json" "$tmp/replay.json"
```
"""
    (target/"README.md").write_bytes(output.encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--sha256",required=True)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--private-dir",type=Path,required=True)
    p.add_argument("--public-dir",type=Path,required=True)
    p.add_argument("--processed",type=Path,required=True)
    args = p.parse_args()
    script_dir = Path(__file__).resolve().parent
    replay.require(not args.public_dir.exists() and not args.processed.exists(), "Refusing to overwrite prior observations")
    priv, outside = unpack(args.archive,args.private_dir,args.sha256)
    private_result = args.private_dir/"independent-private-replay.json"
    run_replay(script_dir/"replay.py",priv,args.repo,private_result,True)
    args.public_dir.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage1-projection-",dir=args.public_dir.parent) as tmp:
        target = Path(tmp)/"public"
        index = project(priv,target,args.sha256,script_dir,args.repo,outside,args.private_dir)
        public_result = target/"independent-replay.json"
        run_replay(script_dir/"replay.py",target,args.repo,public_result)
        replay.require(private_result.read_bytes() == public_result.read_bytes(),"Public and private replay disagree")
        result = replay.load(private_result)
        write_readme(target,result)
        processed = {**result, "archive":{"private_archive_sha256":args.sha256,
                     "public_original_files":len(index["byte_identical_public_files"]),"private_only_files":len(index["private_only_files"]),
                     "private_natural_http_replayed":True,"public_replay_identical":True}}
        args.processed.parent.mkdir(parents=True,exist_ok=True)
        target.rename(args.public_dir)
        save(args.processed,processed)
    print(priv)
    print(args.public_dir)
    print(args.processed)


if __name__ == "__main__":
    main()
