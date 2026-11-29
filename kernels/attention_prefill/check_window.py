"""Verify every CPU wrapper terminal argument, including tensor identities, on both frozen sources."""
import argparse
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_warps import FIXTURES, arithmetic_ast
from window_prepare import CANDIDATE, MODULE, VARIANTS, verify


def cases(helpers):
    # The historical suite includes a real SW256-shaped full chunk among its fallbacks for H512.
    for name, state, _, _ in helpers["inputs"]():
        yield "historical/"+name, state, name == "SW256"
    tensor = helpers["Tensor"]

    def window(queries, lengths, **extra):
        kw = helpers["make"](queries, lengths)
        shape = (sum(queries),8,256)
        def kv(dtype="bf16", stride=(32768,2048,512,1)):
            return tensor((4097,16,4,256),dtype,strides=stride)
        kw.update(q=tensor(shape),out=tensor(shape),k=kv(),v=kv(),window_size=(1023,0))
        kw.update(extra)
        return kw

    for length in (2048,4096,6144,8192,32768):
        yield f"window/k{length}", window([2048],[length]), True
    for q in (1,7,8,9,31,32,33,1023,1024,1025,2047,2049):
        yield f"window/q{q}",window([q],[max(q,4096)]),False
    for ws in (1023,1025):
        yield f"window/w{ws}",window([2048],[4096],window_size=(ws-1,0)),False
    yield "window/list",window([2048],[4096],window_size=[1023,0]),True
    yield "window/ragged",window([2048,1],[4096,121]),False
    yield "window/RSWA",window([2048],[4096],rswa_prefix_lens=tensor((1,)),rswa_window=128),False
    yield "window/padded-Q",window([2048],[4096],q=tensor((2056,8,256)),out=tensor((2056,8,256))),False
    for key, value in {
        "k":tensor((4097,16,4,256),strides=(32768,1024,512,1)),
        "v":tensor((4097,16,4,256),"f16",strides=(32768,2048,512,1)),
        "q":tensor((2048,8,256),strides=(4096,256,1)),
        "out":tensor((2048,8,256),strides=(4096,256,1)),
        "kv_quant_mode":helpers["Quant"].FP8,
        "use_td":True, "softcap":3., "softmax_scale":.5, "causal":False,
        "mm_prefix_range":tensor((1,2,2)), "qq_bias":tensor((8,8)), "sinks":tensor((8,)),
        "alibi_slopes":tensor((8,)), "chunk_lookback":2, "output_scale":1.,
    }.items():
        yield "window/fallback-"+key,window([2048],[4096],**{key:value}),False
    yield "window/per-seq-causal",window([2048],[4096],causal=tensor((1,))),False


def audit(directory, variant_name=CANDIDATE):
    manifest=verify(directory, variant_name)
    variant = VARIANTS[variant_name]
    control=directory/"baseline"/MODULE
    trial=directory/variant_name/MODULE
    left,kernels=arithmetic_ast(control)
    if left!=arithmetic_ast(trial)[0]:
        raise ValueError("A module declaration outside the launch wrapper changed")
    helpers=runpy.run_path(str(FIXTURES))
    baseline,_=helpers["wrapper"](control)
    candidate,_=helpers["wrapper"](trial)
    rows=[]
    for name,state,expected in cases(helpers):
        a,b=baseline(state),candidate(state)
        if not a or len(a)!=len(b) or expected and len(a)!=1:
            raise ValueError(f"Invalid terminal launch count in {name}")
        for (op,grid,original),(new_op,new_grid,new) in zip(a,b,strict=True):
            args=dict(original)
            if (op,grid)!=(new_op,new_grid):
                raise ValueError(f"{name}: kernel or grid changed")
            if expected:
                if (op!="kernel_unified_attention" or "num_warps" in args or "num_stages" in args or
                        (args["HEAD_SIZE"],args["BLOCK_M"],args["BLOCK_Q"],args["TILE_SIZE"],args["SLIDING_WINDOW"])!=(256,16,8,32,1024)):
                    raise ValueError(f"{name}: incorrect full-window control launch")
                args[variant.parameter] = variant.value
            if new.keys()!=args.keys():
                raise ValueError(f"{name}: keyword set changed unexpectedly")
            for key,value in args.items():
                equal=new[key] is value if isinstance(value,helpers["Tensor"]) else type(value) is type(new[key]) and value==new[key]
                if not equal:
                    raise ValueError(f"{name}: unexpected terminal change in {key}")
        rows.append({"case":name,"window_target":expected,"launches":len(a),"grid":a[0][1],
                     "control_warps_kwarg":a[0][2].get("num_warps"),"candidate_warps_kwarg":b[0][2].get("num_warps")})
        if variant_name != CANDIDATE:
            rows[-1].update(control_stages_kwarg=a[0][2].get("num_stages"),
                            candidate_stages_kwarg=b[0][2].get("num_stages"))
    if not any(not r["window_target"] and r["control_warps_kwarg"]==r["candidate_warps_kwarg"]==8 for r in rows):
        raise ValueError("Historical full H512 W8 control was not exercised")
    return {"source_sha256":manifest["modules"],"unchanged_function_ast_sha256":kernels,
            "cases":len(rows),"target_cases":sum(r["window_target"] for r in rows),"rows":rows,
            "scope":"CPU replay of real wrappers using tensor metadata. Actual compilation, numerical checks and device timings are separate."}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--candidate", choices=VARIANTS, default=CANDIDATE)
    args=parser.parse_args()
    result=audit(args.modules, args.candidate)
    with args.output.open("x",encoding="utf-8",newline="\n") as output:
        json.dump(result,output,indent=2)
        output.write("\n")
    print(f"{result['cases']} CPU wrapper cases, {result['target_cases']} expected window targets")
