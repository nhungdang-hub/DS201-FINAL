"""Evaluation of frozen low-alpha CAD against I32 Beam 3 on a disjoint validation subset."""
import json, math, unicodedata
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from evaluation.metrics import score_rows, bootstrap, summarize
from methods.contrastive_decoding.validation import file_sha256, index_jsonl, id_order_sha256

METHOD = 'CAD_LOW_010'

def write_json(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)

def load_arms(inputs, project):
    ids=json.loads((inputs/'pilot_ids.json').read_text(encoding='utf-8'))
    base=index_jsonl(inputs/'baseline_pilot.jsonl',('reference','source','prediction'))
    final=project/'pilot'/f'predictions_val_{METHOD}.jsonl'
    new=index_jsonl(final,('reference','source','prediction'))
    m=json.loads((project/'pilot/pilot_manifest.json').read_text(encoding='utf-8'))
    p=json.loads((project/'preflight/preflight.json').read_text(encoding='utf-8'))
    d=m['identity']['config']['dataset']
    if m['status']!='COMPLETE' or p['status']!='PASS' or p['identity']!=m['identity'] or m['preflight_sha256']!=file_sha256(project/'preflight/preflight.json') or m['methods'][METHOD]['predictions_sha256']!=file_sha256(final):raise ValueError('Incomplete or mismatched run')
    if len(ids)!=300 or len(set(ids))!=300 or set(base)!=set(ids) or list(new)!=ids or id_order_sha256(ids)!=d['pilot_id_order_sha256'] or file_sha256(inputs/'baseline_pilot.jsonl')!=d['baseline_pilot_sha256']:raise ValueError('ID mismatch')
    for i in ids:
        r=new[i]; b=base[i]
        if (r['reference'],r['source'])!=(b['reference'],b['source']) or r['alpha']!=.1 or r['method']!=METHOD or r['split']!='validation':raise ValueError('Metadata mismatch')
    return ids,base,new

def evaluate_rouge(inputs,project):
    ids,b,n=load_arms(inputs,project)
    bp=score_rows([b[i] for i in ids]); np_=score_rows([n[i] for i in ids]); result={'n':len(ids),'split':'validation','baseline':summarize(list(b.values()),bp),'low_alpha':summarize(list(n.values()),np_),'contrasts':{}}
    for metric in ('rouge1','rouge2','rougeL'):
        a=np.array([100*(np_[i][metric]-bp[i][metric]) for i in ids]); mean,lo,hi=bootstrap(a,n_iter=10000,seed=42)
        result['contrasts'][metric]={'delta':mean,'ci95':[lo,hi],'wins':int((a>1e-9).sum()),'ties':int((abs(a)<=1e-9).sum()),'losses':int((a< -1e-9).sum())}
    result['gate_rouge']=result['contrasts']['rougeL']['delta']>=.2 and result['contrasts']['rougeL']['ci95'][0]>0
    result['latency_note']='Baseline and CAD timing measured in separate sessions; not a controlled benchmark.'
    write_json(project/'rouge.json',result);return result

def evaluate_bert(inputs,project):
    import gc, torch
    from bert_score import BERTScorer
    from importlib.metadata import version
    ids,b,n=load_arms(inputs,project)
    if version('bert-score')!='0.3.13':raise ValueError('bert-score version mismatch')
    gc.collect();torch.cuda.empty_cache()
    scorer=BERTScorer(model_type='bert-base-multilingual-cased',num_layers=9,batch_size=32,idf=False,rescale_with_baseline=False,use_fast_tokenizer=False)
    norm=lambda s:unicodedata.normalize('NFC',s.strip())
    refs=[norm(b[i]['reference']) for i in ids]
    def scores(arm):
        _,_,f=scorer.score([norm(arm[i]['prediction']) for i in ids],refs)
        return np.asarray(f.detach().cpu(),dtype=float)*100
    a,c=scores(b),scores(n)
    if a.shape!=(300,) or c.shape!=(300,) or not np.isfinite(a).all() or not np.isfinite(c).all():raise ValueError('Invalid BERTScore')
    delta,lo,hi=bootstrap(c-a,n_iter=10000,seed=42)
    r=json.loads((project/'rouge.json').read_text()); result={'status':'COMPLETE','baseline':float(a.mean()),'low_alpha':float(c.mean()),'delta':delta,'ci95':[lo,hi],'hash':scorer.hash,'model':'bert-base-multilingual-cased','layer':9,'gate_bert':delta>=0,'gate_automatic':r['gate_rouge'] and delta>=0,'factuality':'not evaluated','interpretation':'Automatic metric gate only; not evidence of factuality or final method approval.'}
    write_json(project/'bertscore_per_sample.json',[{'id':i,'baseline':float(x),'low_alpha':float(y)} for i,x,y in zip(ids,a,c)])
    write_json(project/'bertscore.json',result); return result

def package(inputs,project,destination):
    paths={'sampling_manifest.json':inputs/'sampling_manifest.json','baseline_pilot.jsonl':inputs/'baseline_pilot.jsonl','pilot_ids.json':inputs/'pilot_ids.json'}
    for name in ['preflight/preflight.json','pilot/pilot_manifest.json','pilot/truncation.csv',f'pilot/predictions_val_{METHOD}.jsonl','rouge.json','bertscore.json','bertscore_per_sample.json','bert_status.json']:
        p=project/name
        if p.is_file():paths[name]=p
    temp=destination.with_suffix('.tmp')
    with ZipFile(temp,'w',ZIP_DEFLATED) as z:
        for name,p in paths.items():z.write(p,name)
        z.writestr('SHA256SUMS.json',json.dumps({name:file_sha256(p) for name,p in paths.items()},indent=2))
    with ZipFile(temp) as z:
        if z.testzip():raise ValueError('ZIP CRC failure')
    temp.replace(destination)
