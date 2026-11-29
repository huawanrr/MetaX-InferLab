"""Compare CPU execution of three real wrappers, including identity of pointer arguments."""
import ast
import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS


util = runpy.run_path(str(Path(__file__).with_name('kv-blockm-independent.py')))
Tensor, Quant = util['Tensor'], util['Quant']


def wrapper(module):
    structure = ast.parse(module.read_bytes())
    defs = [node for node in structure.body if isinstance(node, ast.FunctionDef)]
    used = [node for node in defs if node.name in ('_is_gemma3_attention', '_get_tile_size', 'unified_attention')]
    kernel = next(node for node in defs if node.name == 'kernel_unified_attention')
    symbols = {'torch': NS(Tensor=Tensor, bfloat16='bf16'), 'KVQuantMode': Quant, 'is_batch_invariant': False,
               'current_platform': NS(is_device_capability_family=lambda _: False, fp8_dtype=lambda: 'fp8'),
               'triton': NS(next_power_of_2=lambda n: 1 << (n-1).bit_length())}
    exec(compile(ast.Module(body=used, type_ignores=[]), str(module), 'exec'), symbols)
    def dispatch(state):
        calls=[]
        class Observe:
            def __init__(self, name):
                self.name = name
            def __getitem__(self, grid):
                return lambda **kwargs: calls.append((self.name, grid, kwargs))
        symbols['kernel_unified_attention'] = Observe('kernel_unified_attention')
        symbols['reduce_segments'] = Observe('reduce_segments')
        symbols['unified_attention'](**state)
        return calls
    return dispatch, hashlib.sha256(ast.dump(kernel).encode()).hexdigest()


def make(queries, ks=None, **extra):
    q = Tensor((sum(queries), 8, 512))
    kv = Tensor((4096, 32, 1, 512), strides=(32768,1024,1024,1))
    kls = ks if ks is not None else [max(4096,n) for n in queries]
    assert len(queries) == len(kls) and all(qn<=kn for qn,kn in zip(queries,kls))
    kw = dict(q=q, k=kv, v=Tensor(kv.shape, strides=kv.strides), out=Tensor(q.shape),
              cu_seqlens_q=Tensor((len(queries)+1,)), max_seqlen_q=max(queries), seqused_k=Tensor((len(queries),)),
              max_seqlen_k=max(kls), softmax_scale=1.0, causal=True, window_size=(-1,-1), block_table=Tensor((len(queries), 1024)),
              softcap=0., q_descale=None, k_descale=Tensor((len(queries),1)), v_descale=Tensor((len(queries),1)), kv_quant_mode=Quant.NONE)
    kw.update(extra)
    return kw


def inputs():
    for qls, ks in [([1],None),([2],None),([17],None),([2047],None),([2048],[2048]),([2048],[8192]),([2048],[32768]),([2049],None),
                    ([1,7,17],None),([1024,1024],None),([1,2047],None),([1,2048],None),([2048,1],None),
                    ([2048,2048],None),([2047,2049],None),([1,3,33,2048],None),([2049,1],None)]:
        yield f'q{qls}' + (f' kv{ks}' if ks else ''), make(qls,ks), max(qls)>1, max(qls)==2048
    # All historical fallback cases are re-exercised at Q=2048 to check exact equality cannot bypass other guards.
    for name, values, active in util['cases']():
        if active or name.startswith('['):
            continue
        if name!='3d':
            values['q']=Tensor((2048,values['q'].shape[1],values['q'].shape[2]), values['q'].dtype)
            values['out']=Tensor((2048,values['q'].shape[1],values['q'].shape[2]), values['out'].dtype)
            for field,size in [('seqused_k',(1,)),('cu_seqlens_q',(2,)),('block_table',(1,1024)),('k_descale',(1,1)),('v_descale',(1,1))]:
                values[field] = Tensor(size)
            values['max_seqlen_q']=2048
        yield name,values,False,False


def audit(directory, broad_dir, destination):
    arms={'baseline':directory/'baseline','blockm32':broad_dir/'blockm32','blockm32_q2048':directory/'blockm32_q2048'}
    paths={k:v/'triton_unified_attention.py' for k,v in arms.items()}
    sources={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()}
    assert sources['baseline']=='940912ee3e65cdd6efd72b327e8be7ffc397eb6bf0db3e8bb78d82d8703d0fb6'
    assert sources['blockm32']=='d3a617a9e8f695bf4c8f8722748088788929ada4548e8c67a7a3f939791b53bd'
    m=json.loads((directory/'manifest.json').read_bytes())
    assert m['modules']=={k:sources[k] for k in ('baseline','blockm32_q2048')}
    dispatch={k:wrapper(v) for k,v in paths.items()}
    kernel_hashes={h for _,h in dispatch.values()}
    assert len(kernel_hashes)==1
    results=[]
    for name, inputs_, broad_on, narrow_on in inputs():
        obs={k:func(inputs_) for k,(func,_) in dispatch.items()}
        b=obs['baseline']; w=obs['blockm32']; n=obs['blockm32_q2048']
        assert (w!=b) == broad_on and (n!=b)==narrow_on and n==(w if narrow_on else b),name
        assert (w!=n)==(broad_on!=narrow_on),name
        states={}
        for arm,v in obs.items():
            if v!=b:
                assert len(v)==len(b)==1 and v[0][0]==b[0][0]
                expected=dict(b[0][2],BLOCK_M=32,BLOCK_Q=4)
                assert expected==v[0][2],name
                assert v[0][1]==(inputs_['q'].shape[0]//4+len(inputs_['seqused_k']),1)
            kp=v[0][2]
            states[arm]={'grid':v[0][1],'block_m':kp['BLOCK_M'],'block_q':kp['BLOCK_Q'],'tile':kp['TILE_SIZE'],
                         'stages':kp.get('num_stages'),'warps_kwarg':kp.get('num_warps'),'is_3d':kp['IS_3D'],'launches':len(v)}
        results.append({'case':name,'broad_active':broad_on,'q2048_active':narrow_on,'launch_state':states})
    summary={'scope':'CPU dispatch of the three actual Python wrappers, shape/stride-only tensors and stubbed MACA capability. Terminal Triton, allocations, compiler and GPU execution omitted. All launch grids, multiplicities, kwargs and pointer identities compared; nondefault mixed cases exercise the wrapper beyond the 2048-total-token serving budget.','sha256':sources,'kernel_function_ast_sha256':kernel_hashes.pop(),'cases':len(results),
             'narrow_active':sum(x['q2048_active'] for x in results),'broad_active':sum(x['broad_active'] for x in results),'rows':results}
    destination.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print({k:v for k,v in summary.items() if k not in ('rows','scope')})


if __name__=='__main__':
    audit(*(Path(x) for x in sys.argv[1:]))
