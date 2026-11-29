"""CPU-only dry dispatch through generated MACA wrappers, omitting Triton execution."""
import ast
from enum import IntEnum
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS


class Quant(IntEnum):
    NONE=0
    FP8=1
    INT8_PER_TOKEN_HEAD=2
    FP8_PER_TOKEN_HEAD=3
    INT4_PER_TOKEN_HEAD=4


class Tensor:
    def __init__(self, shape, dtype="bf16", strides=None):
        self.shape=shape
        self.dtype=dtype
        self.ndim=len(shape)
        self.strides=strides or tuple(math.prod(shape[i+1:]) for i in range(len(shape)))

    def stride(self, index=None):
        return self.strides if index is None else self.strides[index]

    def __len__(self):
        return self.shape[0]

    def element_size(self):
        return {'bf16':2,'f16':2,'f32':4,'fp8':1,'i32':4}[self.dtype]

    def __bool__(self):
        return True


class Intercept:
    def __init__(self,name,events):
        self.name,self.events=name,events

    def __getitem__(self, grid):
        def call(**kwargs):
            self.events.append((self.name,grid,{k:v for k,v in kwargs.items() if not isinstance(v,Tensor)}))
        return call


def execute(src,case):
    events=[]
    scope={'torch':NS(Tensor=Tensor,bfloat16="bf16"),
           'triton':NS(next_power_of_2=lambda x:1<<(x-1).bit_length()),'KVQuantMode':Quant,
           'current_platform':NS(is_device_capability_family=lambda _:False,fp8_dtype=lambda:'fp8'),
           'is_batch_invariant':False,
           'kernel_unified_attention':Intercept('attn',events),
           'reduce_segments':Intercept('reduce',events)}
    funcs=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name in {'_is_gemma3_attention','_get_tile_size','unified_attention'}]
    exec(compile(ast.Module(body=funcs,type_ignores=[]),'<actual wrapper>','exec'),scope)
    scope['unified_attention'](**case)
    return events


def cases():
    def case(qls,page=32,dim=512,heads=1,queryheads=8,window=0,quant=Quant.NONE,seg=False,**over):
        q=Tensor((sum(qls),queryheads,dim))
        kv=Tensor((40,page,heads,dim),strides=(page*heads*dim*2,heads*dim*2,dim*2,1))
        sc=Tensor((len(qls),heads))
        kw=dict(q=q,out=q,k=kv,v=kv,cu_seqlens_q=Tensor((len(qls)+1,)),max_seqlen_q=max(qls),seqused_k=Tensor((len(qls),)),
                max_seqlen_k=32768,softmax_scale=1.0,causal=True,window_size=(window-1,0) if window else (-1,-1),
                block_table=Tensor((len(qls),1024)),softcap=0.0,q_descale=None,k_descale=sc,v_descale=sc,kv_quant_mode=quant)
        if quant in (Quant.INT8_PER_TOKEN_HEAD,Quant.FP8_PER_TOKEN_HEAD):
            kw.update(k_scale_cache=Tensor((40,page,heads)),v_scale_cache=Tensor((40,page,heads)))
        if seg:
            kw.update(softmax_segm_output=q,softmax_segm_max=q,softmax_segm_expsum=q,num_par_softmax_segments=16,seq_threshold_3D=32)
        kw.update(over)
        return kw
    for qls in [[257],[17],[1,7,17],[1,33,17],[2048],[2048,1],[1,1],[2],[3],[4],[5],[8],[9],[63]]:
        yield str(qls),case(qls),max(qls)>1
    for label,kw in [('page16',{'page':16}),('3d',{'seg':True}),('SW256',{'dim':256,'heads':4,'page':16,'window':1024}),
                     ('window512',{'window':64}),('k4',{'heads':4}),('q4',{'queryheads':4}),('td',{'use_td':True}),
                     ('fp8',{'quant':Quant.FP8}),('fp8_pt',{'quant':Quant.FP8_PER_TOKEN_HEAD}),('nocausal',{'causal':False}),
                     ('vector_causal',{'causal':Tensor((3,))}),('mm',{'mm_prefix_range':Tensor((3,2,2))}),
                     ('softcap',{'softcap':30.}),('qq',{'qq_bias':Tensor((32,32))}),('sinks',{'sinks':Tensor((8,))}),
                     ('outscale',{'output_scale':3.0}),('scale',{'softmax_scale':0.125}),('alibi',{'alibi_slopes':Tensor((8,))}),
                     ('rswa',{'rswa_prefix_lens':Tensor((3,)),'rswa_window':32}),
                     ('fp16_q',{'q':Tensor((51,8,512),'f16')}),('fp32_out',{'out':Tensor((51,8,512),'f32')})]:
        qs=[1,1,1] if label=='3d' else [1,33,17]
        yield label,case(qs,**kw),False


if __name__=='__main__':
    p=Path(sys.argv[1]); base=(p/'baseline'/'triton_unified_attention.py').read_bytes()
    cand=(p/'blockm32'/'triton_unified_attention.py').read_bytes()
    sha=lambda x:hashlib.sha256(x).hexdigest()
    manifest=json.loads((p/'manifest.json').read_bytes())
    assert sha(base)==manifest['modules']['baseline'] and sha(cand)==manifest['modules']['blockm32']
    summary=[]
    for label,case,active in cases():
        a=execute(base,case); b=execute(cand,case)
        if active:
            assert len(a)==len(b)==1
            name,grid,kw=a[0];name2,grid2,kw2=b[0]
            assert name==name2 and kw2==dict(kw,BLOCK_M=32,BLOCK_Q=4)
            assert not kw['IS_3D'] and (kw['BLOCK_M'],kw['BLOCK_Q'],kw['TILE_SIZE'],kw.get('num_warps'),kw['num_stages'])==(16,2,16,None,1)
            n=case['q'].shape[0];s=len(case['seqused_k'])
            assert (grid,grid2)==((n//2+s,1),(n//4+s,1))
        else:
            assert a==b,label
            if label=='3d': assert len(a)==2 and a[0][2]['IS_3D'] and a[1][0]=='reduce'
        summary.append({'case':label,'active':active,'grid':a[0][1],'candidate_grid':b[0][1]})
    print(json.dumps({'cases':len(summary),'active':sum(r['active'] for r in summary),'baseline_sha':sha(base),'candidate_sha':sha(cand),'rows':summary}))
