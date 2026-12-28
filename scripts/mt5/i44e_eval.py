"""Merge verified I42D and I44E outputs; paired validation-only evaluation."""
import json, csv, hashlib, unicodedata
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from evaluation.metrics import score_rows, summarize, bootstrap
from methods.contrastive_decoding.validation import file_sha256, index_jsonl, id_order_sha256

METHOD='CAD_LOW_010'
PRED=f'pilot/predictions_val_{METHOD}.jsonl'

def require(condition, message):
    if not condition: raise ValueError(message)

def read(p): return json.loads(p.read_text(encoding='utf-8'))

def write_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');t.replace(p)

def write_jsonl(p,rows):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in rows),encoding='utf-8');t.replace(p)

def check_run(path, n):
    m=read(path/'pilot/pilot_manifest.json');p=read(path/'preflight/preflight.json')
    require(m['status']=='COMPLETE' and p['status']=='PASS' and m['identity']==p['identity'],'Incomplete run or preflight mismatch')
    require(m['preflight_sha256']==file_sha256(path/'preflight/preflight.json'),'Preflight SHA mismatch')
    require(m['methods'][METHOD]['rows']==n and m['methods'][METHOD]['predictions_sha256']==file_sha256(path/PRED),'Prediction SHA/count mismatch')
    d=index_jsonl(path/PRED,('reference','prediction','source'))
    require(len(d)==n and all(r['alpha']==.1 and r['method']==METHOD and r['split']=='validation' and isinstance(r['token_ids'],list) for r in d.values()),'Invalid CAD records')
    return m,d

def verify_compatible(old,new):
    a=old['identity'];b=new['identity']
    require(a['code_sha256']==b['code_sha256'],'Decoder code differs')
    require(a['runtime']==b['runtime'],f"Runtime differs from I42D; do not mix runs. Expected {a['runtime']}; observed {b['runtime']}")
    ac=a['config'];bc=b['config']
    require({k:v for k,v in ac.items() if k!='dataset'}=={k:v for k,v in bc.items() if k!='dataset'},'Model/generation/config differs')
    subset={'pilot_rows','pilot_id_order_sha256','baseline_pilot_sha256'}
    require({k:v for k,v in ac['dataset'].items() if k not in subset}=={k:v for k,v in bc['dataset'].items() if k not in subset},'Dataset revision differs')

def load_arms(inputs, project):
    cohorts=read(inputs/'cohorts.json');ids=cohorts['full_validation']
    base=index_jsonl(inputs/'baseline_full.jsonl',('reference','prediction','source'))
    require(len(ids)==len(set(ids))==3000 and list(base)==ids and file_sha256(inputs/'baseline_full.jsonl')=='6576d7504fbd832a83f3ce2a61306947ed6f7369a12c4cc10802557fac13177b','I32 baseline mismatch')
    om,old=check_run(inputs/'i42d',300);nm,new=check_run(project,2700);verify_compatible(om,nm)
    require(list(old)==cohorts['i42d'] and list(new)==cohorts['new_2700'] and not set(old)&set(new) and set(old)|set(new)==set(ids),'Merge ID mismatch')
    require(len(set(cohorts['i42d']+cohorts['original_pilot']+cohorts['demo']))==602 and set(cohorts['untouched_by_cad_development'])==set(ids)-set(cohorts['i42d']+cohorts['original_pilot']+cohorts['demo']) and len(cohorts['untouched_by_cad_development'])==2398,'Cohort mismatch')
    reuse=read(project/'reuse_check.json')
    checks=reuse.get('checks',[])
    require(reuse['status']=='PASS' and reuse.get('identity')==nm['identity'] and len({x['id'] for x in checks})==len(checks)==12 and all(x['id'] in old and x['exact_token_ids_and_text'] for x in checks),'Reuse check missing or incompatible')
    merged={i:(old[i] if i in old else new[i]) for i in ids}
    require(all((base[i]['reference'],base[i]['source'])==(merged[i]['reference'],merged[i]['source']) for i in ids),'Reference/source mismatch')
    return cohorts,base,merged

def delta_stats(a):
    a=np.asarray(a,dtype=float);mean,lo,hi=bootstrap(a,n_iter=10000,seed=42)
    return {'delta':mean,'ci95':[lo,hi],'wins':int((a>1e-9).sum()),'ties':int((abs(a)<=1e-9).sum()),'losses':int((a< -1e-9).sum())}

def groups(cohorts):
    return {k:cohorts[k] for k in ('full_validation','new_2700','untouched_by_cad_development','i42d','original_pilot','demo')}

def evaluate_rouge(inputs,project):
    cohorts,b,n=load_arms(inputs,project);ids=cohorts['full_validation']
    bp=score_rows(list(b.values()));np_=score_rows(list(n.values()));result={'split':'validation','alpha':.1,'n':3000,'reused_i42d':300,'new_predictions':2700,'groups':{},'factuality':'not evaluated','latency_note':'Historical baseline and CAD runs are separate sessions; not a controlled benchmark.','scope_note':'Untouched by CAD development only; this validation set was used during original model selection. Never test.'}
    for k,sub in groups(cohorts).items():
        r={'n':len(sub),'baseline':summarize([b[i] for i in sub],bp),'low_alpha':summarize([n[i] for i in sub],np_),'contrasts':{}}
        for m in ('rouge1','rouge2','rougeL'):
            r['contrasts'][m]=delta_stats([100*(np_[i][m]-bp[i][m]) for i in sub])
        result['groups'][k]=r
    g=result['groups']['untouched_by_cad_development']['contrasts']['rougeL'];result['proposed_gate_rouge']=g['delta']>=.2 and g['ci95'][0]>0
    write_jsonl(project/'predictions_val_CAD_LOW_010_full.jsonl',[n[i] for i in ids]);write_json(project/'rouge.json',result)
    write_json(project/'merge_audit.json',{'status':'COMPLETE','n':len(ids),'full_id_order_sha256':id_order_sha256(ids),'merged_sha256':file_sha256(project/'predictions_val_CAD_LOW_010_full.jsonl'),'baseline_sha256':file_sha256(inputs/'baseline_full.jsonl'),'reused_i42d':300,'new':2700,'cohort_sizes':{k:len(v) for k,v in groups(cohorts).items()}})
    return result

def evaluate_bert(inputs,project):
    import gc, torch
    from bert_score import BERTScorer
    from importlib.metadata import version
    require(version('bert-score')=='0.3.13','BERTScore package mismatch')
    cohorts,b,n=load_arms(inputs,project);ids=cohorts['full_validation'];gc.collect();torch.cuda.empty_cache()
    scorer=BERTScorer(model_type='bert-base-multilingual-cased',num_layers=9,batch_size=32,idf=False,rescale_with_baseline=False,use_fast_tokenizer=False,device='cuda:0')
    norm=lambda s:unicodedata.normalize('NFC',s.strip())
    # Re-score both complete arms in the same environment; no new generation.
    ref=[norm(b[i]['reference']) for i in ids]
    def scores(arm):
        _,_,f=scorer.score([norm(arm[i]['prediction']) for i in ids],ref,batch_size=32,verbose=True)
        a=np.asarray(f.detach().cpu(),dtype=float)*100
        require(a.shape==(3000,) and np.isfinite(a).all(),'Invalid BERT scores');return a
    a,c=scores(b),scores(n);ix={i:j for j,i in enumerate(ids)}
    historical=read(inputs/'i42d/bertscore.json');require(scorer.hash==historical['hash'],'BERTScore hash differs from I42D')
    hist={r['id']:r for r in read(inputs/'i42d/bertscore_per_sample.json')}
    require(set(hist)==set(cohorts['i42d']),'Historical BERTScore IDs differ')
    drift=max(max(abs(a[ix[i]]-hist[i]['baseline']),abs(c[ix[i]]-hist[i]['low_alpha'])) for i in hist)
    result={'status':'COMPLETE','model':'bert-base-multilingual-cased','layer':9,'hash':scorer.hash,'package_version':version('bert-score'),'idf':False,'rescale_with_baseline':False,'use_fast_tokenizer':False,'historical_max_abs_difference_points':float(drift),'note':'Both full arms recomputed together. Historical values are diagnostic only.','groups':{},'factuality':'not evaluated'}
    for k,sub in groups(cohorts).items():
        indices=[ix[i] for i in sub];x,y=a[indices],c[indices];result['groups'][k]={'n':len(sub),'baseline':float(x.mean()),'low_alpha':float(y.mean()),**delta_stats(y-x)}
    result['proposed_gate_automatic']=read(project/'rouge.json')['proposed_gate_rouge'] and result['groups']['untouched_by_cad_development']['delta']>=0
    write_json(project/'bertscore_per_sample.json',[{'id':i,'baseline':float(x),'low_alpha':float(y)} for i,x,y in zip(ids,a,c)])
    write_json(project/'bertscore.json',result);return result

def package(inputs,project,destination,include_bert=False):
    # Only publish a complete merged ROUGE run. Include original evidence for reused predictions.
    require(read(project/'merge_audit.json')['status']=='COMPLETE','Merge incomplete')
    paths={name:inputs/name for name in ('baseline_full.jsonl','cohorts.json','i32_generation_manifest.json')}
    for p in (inputs/'i42d').rglob('*'):
        if p.is_file():paths[str(p.relative_to(inputs))]=p
    for name in ('reuse_check.json','preflight/preflight.json','pilot/pilot_manifest.json','pilot/truncation.csv',PRED,'predictions_val_CAD_LOW_010_full.jsonl','merge_audit.json','rouge.json','bert_status.json'):
        p=project/name
        if p.is_file(): paths[name]=p
    if include_bert:
        require(read(project/'bert_status.json')['status']=='COMPLETE','BERT not complete')
        for name in ('bertscore.json','bertscore_per_sample.json'):paths[name]=project/name
    t=destination.with_suffix('.tmp')
    with ZipFile(t,'w',ZIP_DEFLATED) as z:
        for name,p in paths.items():z.write(p,name)
        z.writestr('SHA256SUMS.json',json.dumps({n:file_sha256(p) for n,p in paths.items()},indent=2))
    with ZipFile(t) as z:require(z.testzip() is None,'ZIP CRC failure')
    t.replace(destination)
