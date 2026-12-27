"""Export measured mT5 internals for an offline presentation, not an evaluation run."""
from dataclasses import asdict
from pathlib import Path
import hashlib, json, math, random, zipfile
import torch
from .observed_search import observed_beam_search, observed_sparse_beam_search
from .input_selector import hf_budget, select_input, split_sentences

SCHEMA = 'ds201.visualization.v1'
METHODS = [('Baseline',0.,False,None,'IS0'),('Vanilla CAD',.25,False,None,'IS0'),
           ('Stress CAD',2.,False,None,'IS0'),('Guarded stress CAD',2.,True,.1,'IS0'),
           ('Guarded CAD',.25,True,.1,'IS0'),('SG-CAD illustration',.25,True,.1,'IS4a')]

def finite(x):
    x=float(x)
    return x if math.isfinite(x) else None

def atomic_json(path, value):
    path=Path(path); tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',',':')),encoding='utf-8'); tmp.replace(path)

def select_cases(rows, excluded, count_tokens):
    """Fixed seed, first eligible short and long; no prediction/reference-based selection."""
    order=sorted(set(rows)-set(excluded)); random.Random(42).shuffle(order)
    found={}
    for i in order:
        n=count_tokens(rows[i]['text'])
        group='short' if 80 <= n <= 768 else 'long' if 769 <= n <= 2200 else None
        if group and group not in found: found[group]=(i,n)
        if len(found)==2: break
    if len(found)!=2: raise RuntimeError('No eligible short/long demo articles')
    return [found['short'],found['long']]

class Recorder:
    def __init__(self): self.frames=[]
    def __call__(self,step,previous,prev_totals,scores,parents,tokens,totals,eligible,live,live_totals,finished):
        # Only finite expansions are real candidate hypotheses. All decisions are recorded
        # after the original top-k, live and finished selection, not reconstructed later.
        prev=previous.tolist(); live_set={tuple(p):float(v) for p,v in zip(live.tolist(),live_totals.tolist()) if math.isfinite(v)}
        finished_rows=[{'prefix_ids':p,'total':float(t),'sequence_score':float(s)} for p,t,s in finished if math.isfinite(s) and math.isfinite(t)]
        finished_set={tuple(x['prefix_ids']) for x in finished_rows}
        expansions=[]; active=[]
        for j,v in enumerate(prev_totals.tolist()):
            if not math.isfinite(v): continue
            # Per-beam distributions: exact top-8 of each full distribution + considered tokens.
            distributions=[scores.context[j],scores.no_context[j],scores.fused_logprobs[j],scores.cad[j]]
            top=[[(int(i),float(p)) for i,p in zip(a.topk(min(8,a.numel())).indices.tolist(),a.topk(min(8,a.numel())).values.tolist()) if math.isfinite(p)] for a in distributions]
            watch={i for group in top for i,_ in group}
            watch.update(t for p,t,vv in zip(parents.tolist(),tokens.tolist(),totals.tolist()) if p==j and math.isfinite(vv))
            ids=sorted(watch); idx=torch.tensor(ids,device=previous.device,dtype=torch.long)
            fields=[scores.context_logits[j],scores.prior_logits[j],scores.fused_logits[j],*distributions]
            values=torch.stack([a[idx] for a in fields]).cpu().tolist()
            flags=torch.stack([scores.legal[idx],scores.plausible[j,idx],scores.allowed[j,idx]]).cpu().tolist()
            records=[]
            for k,i in enumerate(ids):
                records.append(dict(token_id=i,**{name:finite(values[h][k]) for h,name in enumerate(['context_logit','no_context_logit','fused_logit','context_logprob','no_context_logprob','fused_logprob','guarded_logprob'])},legal=bool(flags[0][k]),plausible=bool(flags[1][k]),kept=bool(flags[2][k])))
            active.append({'beam_index':j,'prefix_ids':prev[j],'total':v,'top_ids':dict(zip(['context','no_context','fused','guarded'],[[i for i,_ in a] for a in top])), 'candidates':records,'allowed_count':int(scores.allowed[j].sum()),'fallback':bool(scores.fallback[j])})
        for rank,(p,t,v,e) in enumerate(zip(parents.tolist(),tokens.tolist(),totals.tolist(),eligible.tolist()),1):
            if not math.isfinite(v): continue
            path=prev[p]+[t]; key=tuple(path)
            expansions.append({'rank':rank,'parent_beam':p,'token_id':t,'prefix_ids':path,'total':v,'eligible_to_finish':bool(e),'status':'finished' if key in finished_set else 'live' if key in live_set else 'pruned'})
        self.frames.append({'step':step,'active':active,'expansions':expansions,'next_live':[{'prefix_ids':list(p),'total':v} for p,v in live_set.items()],'finished':finished_rows})

@torch.inference_mode()
def capture_search(adapter, article, alpha, legal, beta):
    from methods.contrastive_decoding_v2.decoder import CADConfig,make_scorer,decode
    from methods.contrastive_decoding import CADConfig as VConfig,decode as vanilla
    cfg=CADConfig(alpha=alpha,beam_size=3,max_new_tokens=64,early_stopping=True,trace_top_k=5,legal_mask=legal,plausibility_beta=beta,guard_trace_details=True)
    start=torch.tensor([[adapter.decoder_start_token_id]],device=adapter.device)
    observer=Recorder(); score=make_scorer(adapter,article,cfg)
    search=observed_sparse_beam_search if legal or beta is not None else observed_beam_search
    result=search(score,start,adapter.eos_token_id,3,64,1.,True,5,observer)
    oracle=decode(adapter,article,cfg) if legal or beta is not None else vanilla(adapter,article,VConfig(alpha=alpha,beam_size=3,max_new_tokens=64,trace_top_k=5))
    if result.token_ids!=oracle.token_ids or not math.isclose(result.cumulative_logprob,oracle.cumulative_logprob,abs_tol=1e-5,rel_tol=1e-5):
        raise RuntimeError('Observed search differs from production decoder')
    return {'settings':asdict(cfg),'result':asdict(result),'frames':observer.frames,'production_match':True,'prediction':adapter.tokenizer.decode(list(result.token_ids[1:]),skip_special_tokens=True)}

@torch.inference_mode()
def encoder_artifact(adapter, article):
    model=adapter.model; x=adapter.encode_input(article); enc=model.get_encoder()
    out=enc(**x,output_attentions=True,output_hidden_states=True,return_dict=True)
    n=x['input_ids'].shape[1]; k=min(n,40)
    if not out.attentions or out.attentions[0] is None: raise RuntimeError('Encoder attention unavailable')
    emb=model.get_input_embeddings()(x['input_ids'])[0,:k,:32].float().cpu().tolist()
    return {'input_ids':x['input_ids'][0].tolist(),'attention_mask':x['attention_mask'][0].tolist(), 'shown_positions':list(range(k)), 'embedding_dimensions':list(range(32)), 'embedding_slice':emb,'hidden_slice':out.last_hidden_state[0,:k,:32].float().cpu().tolist(), 'attention_slices':[{'layer':l,'head':h,'values':out.attentions[l][0,h,:k,:k].float().cpu().tolist()} for l in sorted({0,len(out.attentions)-1}) for h in range(min(2,out.attentions[l].shape[1]))], 'attention_note':'Exact submatrix; rows are not renormalized after slicing.'}

@torch.inference_mode()
def decoder_artifact(adapter,article,ids):
    model=adapter.model; x=adapter.encode_input(article)
    # Teacher-forced winning prefix; causal decoder attention yields a view of recorded path,
    # not a claim that attention is a causal explanation of model behavior.
    prefix=torch.tensor([list(ids[:-1])],device=adapter.device)
    o=model(**x,decoder_input_ids=prefix,use_cache=False,output_attentions=True,output_hidden_states=True,return_dict=True)
    if not o.cross_attentions or o.cross_attentions[0] is None: raise RuntimeError('Decoder cross attention unavailable')
    k=min(prefix.shape[1],40)
    return {'prefix_ids':prefix[0].tolist(),'predicted_next_ids':list(ids[1:]),'query_positions':list(range(k)), 'encoder_positions':list(range(x['input_ids'].shape[1])), 'cross_attention':[{'layer':l,'head':h,'values':o.cross_attentions[l][0,h,:k,:].float().cpu().tolist()} for l in sorted({0,len(o.cross_attentions)-1}) for h in range(min(2,o.cross_attentions[l].shape[1]))], 'decoder_self_attention':[{'layer':l,'head':0,'values':o.decoder_attentions[l][0,0,:k,:k].float().cpu().tolist()} for l in sorted({0,len(o.decoder_attentions)-1})], 'hidden_slice':o.decoder_hidden_states[-1][0,:k,:32].float().cpu().tolist()}

def run_export(checkpoint,pilot_dir,output):
    from huggingface_hub import hf_hub_download
    from scripts.mt5.i39_cad import read_config,prepare_gpu,load_checkpoint,baseline_config,runtime_info
    from methods.contrastive_decoding.validation import load_pilot,index_jsonl,file_sha256
    from methods.contrastive_decoding.mt5_adapter import T5CADAdapter
    config=read_config(); prepare_gpu(config); out=Path(output); out.mkdir(parents=True,exist_ok=True)
    ds=config['dataset']; files=tuple(Path(hf_hub_download(ds['id'],'validation.jsonl',repo_type='dataset',revision=ds[key])) for key in ('baseline_revision','group_revision'))
    pilot,_,audit=load_pilot(ds,Path(pilot_dir),files); excluded={r['id'] for r in pilot}
    rows=index_jsonl(files[1],('text','summary','source'))
    manifest={'schema':SCHEMA,'status':'RUNNING','dataset_audit':audit,'checkpoint_sha256':config['model']['checkpoint_zip_sha256'],'source_sha256':{str(p.relative_to(Path(__file__).resolve().parents[1])):file_sha256(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))},'runtime':runtime_info(),'selection':'seed42, sorted nonpilot validation IDs; first 80–768 and 769–2200 token articles; no quality selection','cases':[],'methods':[dict(name=n,alpha=a,legal_mask=l,beta=b,input_method=i) for n,a,l,b,i in METHODS],'scope':'presentation only; no tuning, no test, no factuality scores','beam_scope':'all finite top-2*beam considered expansions, active/finished snapshots; not all vocabulary edges','attention_scope':'exact measured slices, not full tensors; attention is not causal attribution'}
    atomic_json(out/'manifest.json',manifest)
    try:
        with load_checkpoint(config,Path(checkpoint)) as (model,tok):
            adapter=T5CADAdapter(model,tok,768,''); budget=hf_budget(tok)
            # Actual vocabulary mapping (avoid invented token names, including unused output IDs).
            vocab={i:t for t,i in tok.get_vocab().items()}
            for idx,(sid,n) in enumerate(select_cases(rows,excluded,budget.count),1):
                print(f'Case {idx}/2: {n} source tokens',flush=True)
                row=rows[sid]; article=row['text']; selected,info=select_input(article,budget,768,'IS4a')
                case={'case_id':f'case_{idx:02d}','dataset_id':sid,'source':row['source'],'article':article,'reference':row['summary'],'source_tokens':n,'input_selection':{'method':'IS4a','selected_text':selected,'info':info,'sentences':split_sentences(article),'note':'selected sentence indices may include clipped sentences; exact input IDs below'},'encoder':{},'runs':{}}
                for key,text in [('IS0',article),('IS4a',selected),('empty',None)]:
                    art=encoder_artifact(adapter,text); art['effective_text']=tok.decode(art['input_ids'],skip_special_tokens=True); case['encoder'][key]=art
                for name,a,legal,beta,key in METHODS:
                    text=article if key=='IS0' else selected
                    print(f'  {name}',flush=True); run=capture_search(adapter,text,a,legal,beta); run['input_method']=key
                    if name=='Baseline':
                        with torch.inference_mode(): hf=model.generate(**adapter.encode_input(text),generation_config=baseline_config(config,3))[0].tolist()
                        if hf!=list(run['result']['token_ids']): raise RuntimeError('Baseline raw IDs differ from HF generate')
                        run['hf_match']=True
                    run['decoder']=decoder_artifact(adapter,text,run['result']['token_ids']); run['no_context_decoder']=decoder_artifact(adapter,None,run['result']['token_ids']); case['runs'][name]=run
                # Only IDs occurring in stored data; no 250k vocabulary dump.
                used=set()
                def gather(obj):
                    if isinstance(obj,dict):
                        for k,v in obj.items():
                            if k=='token_id': used.add(v)
                            elif k.endswith('_ids') and isinstance(v,(list,tuple)) and all(isinstance(i,int) for i in v): used.update(v)
                            else: gather(v)
                    elif isinstance(obj,(list,tuple)):
                        for v in obj: gather(v)
                gather(case); case['token_labels']={str(i):vocab.get(i,f'[unused ID {i}]') for i in sorted(used)}
                path=out/(case['case_id']+'.json'); atomic_json(path,case); manifest['cases'].append({'file':path.name,'sha256':file_sha256(path),'dataset_id':sid,'source_tokens':n}); atomic_json(out/'manifest.json',manifest)
        manifest['status']='COMPLETE'; atomic_json(out/'manifest.json',manifest)
        dest=out.parent/'TV2_I46H_VISUALIZATION_TRACES.zip'; tmp=dest.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for name in ['manifest.json']+[r['file'] for r in manifest['cases']]: z.write(out/name,name)
        tmp.replace(dest); print(f'COMPLETE: {dest}',flush=True); return dest
    except Exception as e:
        manifest.update(status='FAIL',error=f'{type(e).__name__}: {e}'); atomic_json(out/'manifest.json',manifest); raise
