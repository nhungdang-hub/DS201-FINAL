"""Paired pilot diagnostics; no factuality forms, no test split, no GPU."""
import argparse, csv, hashlib, json, re, zipfile
from pathlib import Path
from collections import Counter
import numpy as np

def sha(b): return hashlib.sha256(b).hexdigest()
def rows(z,n):
    a=[json.loads(x) for x in z.read(n).decode('utf-8').splitlines() if x.strip()]
    d={x['id']:x for x in a}; assert len(d)==len(a); return d

def ci(d):
    d=np.asarray(d); n=len(d); rng=np.random.default_rng(42)
    b=d[rng.integers(0,n,size=(10000,n))].mean(axis=1)
    return [float(d.mean()),*map(float,np.percentile(b,[2.5,97.5]))]

def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    names={'input':'TV2_I44B_ABLATION_INPUTS.zip','joint':'TV2_I44C_ABLATION_RESULTS.zip','cad':'TV2_I42_CAD_PILOT_VERIFIED.zip','guard':'TV2_I42C_GUARDED_CAD_PILOT_RESULTS.zip'}
    zs={k:zipfile.ZipFile(root/v) for k,v in names.items()}; a,b,c,g=[zs[k] for k in names]
    for z in zs.values(): assert z.testzip() is None
    manifest=json.loads(a.read('SHA256_MANIFEST.json')); assert all(sha(a.read(n))==v for n,v in manifest.items())
    sums=[l.split(maxsplit=1) for l in b.read('SHA256SUMS.txt').decode().splitlines() if l.strip()]; assert all(sha(b.read(n))==h for h,n in sums)
    assert json.loads(b.read('manifest.json'))['identity']['bundle_sha256']==sha((root/names['input']).read_bytes())
    ids=json.loads(a.read('inputs/pilot_ids.json')); assert len(ids)==len(set(ids))==300
    D={'Baseline':rows(a,'inputs/baseline_pilot.jsonl'),'IS1b':rows(a,'inputs/IS1b.jsonl'),'CAD1':rows(a,'inputs/CAD1.jsonl'),'Joint':rows(b,'predictions_val_IS1b_CAD1.jsonl')}
    for n in ['CAD0','CAD1','CAD2','CAD3','CAD4']:
        d=rows(c,'pilot/predictions_val_'+n+'.jsonl')
        if n=='CAD1': assert d==D[n]
        D[n]=d
    for n in ['G01','G02','G03','G04','G05']: D[n]=rows(g,'predictions_val_'+n+'.jsonl')
    sel=rows(a,'inputs/selection_IS1b.jsonl'); T=np.array([sel[i]['source_tokens'] for i in ids]); src=np.array([D['Baseline'][i]['source'] for i in ids]); trunc=T>768
    assert all(set(d)==set(ids) for d in D.values()); assert all(d[i]['reference']==D['Baseline'][i]['reference'] and d[i]['source']==D['Baseline'][i]['source'] for d in D.values() for i in ids)
    assert all(D['Joint'][i]['token_ids']==D['CAD1'][i]['token_ids'] for i in np.array(ids)[~trunc]); assert all(D['IS1b'][i]['prediction']==D['Baseline'][i]['prediction'] for i in np.array(ids)[~trunc])
    pre=json.loads(b.read('preflight.json')); assert pre['status']=='PASS' and pre['selection_matches']==300 and len(pre['checks'])==8 and all(all(x[k] for k in ['selected_native_title_match','selected_alpha0_ids_match','original_CAD1_ids_match']) for x in pre['checks'])
    ns={'__name__':'metrics'}; exec(compile(a.read('code/evaluation/metrics.py'),'metrics.py','exec'),ns); tok=ns['tokens']; score=ns['score_rows']
    R={m:{k:np.array([100*v[i][k] for i in ids]) for k in ['rouge1','rouge2','rougeL']} for m,d in D.items() for v in [score([d[i] for i in ids])]}
    ref=json.loads(a.read('inputs/bertscore_reference.json')); ref['Joint']=json.loads(b.read('bertscore_joint_per_sample.json')); B={m:np.array([v[i] for i in ids]) for m,v in ref.items()}; arms=['Baseline','IS1b','CAD1','Joint']; original=json.loads(b.read('ablation_bertscore.json'))['all']['means']
    for m in arms:
        k='IS1b_CAD1' if m=='Joint' else m
        assert all(abs(R[m][metric].mean()-original[k][metric])<1e-9 for metric in R[m]); assert abs(B[m].mean()-original[k]['bertscore'])<1e-9
    L={m:R[m]['rougeL'] for m in D}; delta={m:L[m]-L['Baseline'] for m in D}
    def count(d): return [int(np.sum(d>1e-8)),int(np.sum(abs(d)<=1e-8)),int(np.sum(d< -1e-8))]
    groups={'All':np.ones(300,dtype=bool),'<=768':~trunc,'769-1024':(T>768)&(T<=1024),'>1024':T>1024,'Truncated':trunc,**{s:src==s for s in sorted(set(src))}}
    group_rows=[]
    for name,mask in groups.items():
        for m in ['IS1b','CAD1','Joint','G02','G04']:
            v=delta[m][mask]; group_rows.append({'group':name,'n':len(v),'method':m,'baseline_RL':float(L['Baseline'][mask].mean()),'method_RL':float(L[m][mask].mean()),'delta_RL':ci(v)[0],'ci_low':ci(v)[1],'ci_high':ci(v)[2],'win':count(v)[0],'tie':count(v)[1],'loss':count(v)[2]})
    def csvout(name,rr):
        with (out/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    csvout('stratified_effects.csv',group_rows)
    method_rows=[]
    for m,d in D.items():
        p=[tok(d[i]['prediction']) for i in ids]; r=[tok(d[i]['reference']) for i in ids]; v=delta[m]; method_rows.append({'method':m,'rougeL':float(L[m].mean()),'delta_RL':float(v.mean()),'ci_low':ci(v)[1],'ci_high':ci(v)[2],'win':count(v)[0],'tie':count(v)[1],'loss':count(v)[2],'changed_headlines':sum(d[i]['prediction']!=D['Baseline'][i]['prediction'] for i in ids),'mean_words_regex':float(np.mean(list(map(len,p)))),'mean_ref_words_regex':float(np.mean(list(map(len,r)))),'empty':sum(not x for x in p),'repeated_bigram':sum(any(k>1 for k in Counter(zip(x,x[1:])).values()) for x in p),'hit_max_len':sum(bool(d[i].get('hit_max_len')) for i in ids),'mean_latency_ms_recorded':float(np.mean([d[i]['inference_time_ms'] for i in ids]))})
    csvout('method_diagnostics.csv',method_rows)
    # Reference-based oracle is diagnostic only; deployable gating NOT inferred from it.
    pair=L['CAD1']-L['Baseline']; joint=L['Joint']-L['IS1b']; interaction=joint-pair
    contrasts={k:ci(v) for k,v in {'IS_minus_base':delta['IS1b'],'CAD_minus_base':pair,'joint_minus_base':delta['Joint'],'joint_minus_IS':joint,'joint_minus_CAD':L['Joint']-L['CAD1'],'interaction':interaction,'BERT_joint_minus_base':B['Joint']-B['Baseline'],'BERT_interaction':B['Joint']-B['IS1b']-B['CAD1']+B['Baseline'],'guard_G04_minus_CAD1':L['G04']-L['CAD1']}.items()}
    oracle=float(np.maximum(pair,0).mean()); identical={m:sum(D[m][i]['prediction']==D['Baseline'][i]['prediction'] for i in ids) for m in D};
    # descriptive correlation, not a trained gate; no features from reference used.
    base_len=np.array([len(tok(D['Baseline'][i]['prediction'])) for i in ids]); cov={name:float(np.corrcoef(x,pair)[0,1]) for name,x in [('source_tokens',T),('baseline_word_count',base_len)]}
    # Check joint BERTScore repeated outputs only, recorded FP tolerance.
    eq=[i for i in range(300) if D['Joint'][ids[i]]['prediction']==D['CAD1'][ids[i]]['prediction']]
    equal_bert=float(np.max(abs(B['Joint'][eq]-B['CAD1'][eq])))
    audit={'status':'PASS','n':300,'source_zip_sha256':{k:sha((root/v).read_bytes()) for k,v in names.items()},'input_hashes_verified':len(manifest),'result_hashes_verified':len(sums),'preflight_checks':24,'nontruncated_token_id_matches':int((~trunc).sum()),'same_prediction_bert_max_abs':equal_bert,'rouge_recomputed':True,'bertscore_aggregated_not_recomputed':True,'contrasts':contrasts,'identical_to_baseline':identical,'cad1_oracle_gain_not_deployable':oracle,'descriptive_correlations_CAD1_delta':cov,'joint_win_tie_loss':count(delta['Joint']),'cad1_win_tie_loss':count(pair),'cad1_IS_interaction_truncated':ci(interaction[trunc]),'notes':['All analyses exploratory on development pilot; no independent confirmation.','Output repetition is surface proxy, not factuality.','No factuality forms or answer key read.','Latency recorded across runs, not controlled new benchmark.']}
    (out/'I44D_AUDIT.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(audit,indent=2)); print('\nMETHODS');print('\n'.join(str(r) for r in method_rows));print('\nGROUPS');print('\n'.join(str(r) for r in group_rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.inputs,a.output)
