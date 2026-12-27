import torch
from methods.contrastive_decoding.beam_search import beam_search
from methods.contrastive_decoding_v2.beam import sparse_beam_search
from visualization.observed_search import observed_beam_search,observed_sparse_beam_search
from visualization.exporter import Recorder,select_cases,atomic_json
from types import SimpleNamespace
from pathlib import Path

def score(prefix,sparse):
    # deterministic synthetic distributions with EOS, inactive/pruned paths, sparse masks
    v=torch.arange(9,device=prefix.device).float(); c=-(v[None,:]-((prefix.sum(1)%5)+2)[:,None]).abs()
    c[:,1]= 4. if prefix.shape[1]>=4 else -2.
    u=-v.expand_as(c)/3; f=1.25*c-.25*u
    legal=torch.ones(9,dtype=torch.bool); legal[0]=False
    plausible=(c-c.max(1,keepdim=True).values)>=-1.1 if sparse else torch.ones_like(c,dtype=torch.bool)
    if not sparse: legal[:]=True
    allowed=plausible&legal; z=f.masked_fill(~allowed,-torch.inf)
    return SimpleNamespace(cad=z.log_softmax(-1),logits=z,context=c.log_softmax(-1),no_context=u.log_softmax(-1),fused_logprobs=f.log_softmax(-1),context_logits=c,prior_logits=u,fused_logits=f,legal=legal,plausible=plausible,allowed=allowed,fallback=torch.zeros(len(prefix),dtype=torch.bool))

def test_observed():
    for sparse,original,observed in [(False,beam_search,observed_beam_search),(True,sparse_beam_search,observed_sparse_beam_search)]:
        for early in [False,True]:
            for width in [1,3]:
                fn=lambda p:score(p,sparse)
                args=(fn,torch.tensor([[0]]),1,width,8,1.,early,None)
                r=Recorder(); a=original(*args); b=observed(*args,r)
                assert a==b
                assert len(r.frames)==b.steps
                assert list(b.token_ids) in [x['prefix_ids'] for x in r.frames[-1]['finished']]
                assert all(e['status'] in ('finished','live','pruned') for f in r.frames for e in f['expansions'])

def test_selection():
    rows={'a':{'text':'90'},'b':{'text':'800'},'c':{'text':'100'},'d':{'text':'1000'}}
    r=select_cases(rows,{'a','b'},int); assert r==[('c',100),('d',1000)]

def test_json(tmp_path):
    r=Recorder(); observed_sparse_beam_search(lambda p:score(p,True),torch.tensor([[0]]),1,3,8,1.,True,None,r)
    atomic_json(tmp_path/'trace.json',r.frames)
