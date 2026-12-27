import zipfile,json,hashlib,csv,sys,types,pathlib,statistics
import numpy as np
import argparse
ap=argparse.ArgumentParser(description='Verify archived DS201 mT5 experiment inventory locally')
ap.add_argument('--artifacts', type=pathlib.Path, required=True)
ap.add_argument('--output', type=pathlib.Path, required=True)
a=ap.parse_args()
p=a.artifacts; out=a.output; out.mkdir(parents=True, exist_ok=True)
def z(n):return zipfile.ZipFile(p/n)
def j(a,n):return json.loads(a.read(n))
def rows(a,n):return [json.loads(x) for x in a.read(n).splitlines() if x.strip()]
def sha(b):return hashlib.sha256(b).hexdigest()
a=z('TV2_I32_VALIDATION_RESULTS.zip'); b=z('TV2_I42_CAD_PILOT_VERIFIED.zip'); c=z('TV2_I43_IS_PILOT_RESULTS.zip'); d=z('TV2_I42C_GUARDED_CAD_PILOT_RESULTS.zip'); e=z('TV2_I42E_BERTSCORE_HANDOFF.zip'); f=z('TV2_I42E_BERT_FACT_INPUTS.zip'); h=z('TV2_I46H_VISUALIZATION_TRACES.zip'); u=z('tv2_common_decoding_v4.zip')
m=types.ModuleType('metrics');exec(compile(u.read('evaluation/metrics.py'),'metrics.py','exec'),m.__dict__)
ids=j(c,'metadata/pilot_ids.json');assert len(set(ids))==300
base=rows(c,'outputs/mt5/baseline_pilot.jsonl');full={k:rows(a,f'outputs/mt5/predictions_val_beam{k}.jsonl') for k in [1,3,5]}
ref={x['id']:x for x in full[3]};assert len(ref)==3000
assert [x['id'] for x in base]==ids
assert all(all(x[k]==ref[x['id']][k] for k in ['reference','prediction','source']) for x in base)
assert j(b,'pilot_ids.json')==ids and j(d,'pilot_ids.json')==ids
spec={'Baseline':(c,'outputs/mt5/baseline_pilot.jsonl','I32 subset','IS0',0,False,None)}
for k in [1,3,5]:assert len(full[k])==len({x['id'] for x in full[k]})==3000 and all(x['reference']==ref[x['id']]['reference'] and x['source']==ref[x['id']]['source'] for x in full[k])
for name in ['IS1a','IS1b','IS2','IS3','IS4a','IS4b']:spec[name]=(c,f'outputs/mt5/predictions_val_{name}.jsonl','I43',name,0,False,None)
for i,alpha in enumerate([0,.25,.5,1,2]):spec[f'CAD{i}']=(b,f'pilot/predictions_val_CAD{i}.jsonl','I42','IS0',alpha,False,None)
for name,cfg in j(d,'pilot_manifest.json')['methods'].items():
 v=cfg['condition'];spec[name]=(d,f'predictions_val_{name}.jsonl','I42C','IS0',v['alpha'],v['legal_mask'],v['plausibility_beta'])
bs=j(e,'bertscore.json');bsper=j(e,'bertscore_per_sample.json'); assert set(bs)==set(spec)==set(bsper)
# Same exact per-ID data, not just normalized reference.
baseidx={x['id']:x for x in base};order=list(ids);baseper=m.score_rows(base)
res=[]; allrows={}; fullres=[]
for name,(arc,fn,stage,ism,alpha,legal,beta) in spec.items():
 rr=rows(arc,fn);idx={x['id']:x for x in rr}; assert len(rr)==len(idx)==300 and set(idx)==set(ids)
 assert all(idx[i]['reference']==baseidx[i]['reference'] and idx[i]['source']==baseidx[i]['source'] for i in ids)
 assert arc.read(fn)==f.read(f'predictions/predictions_{name}.jsonl'),name
 assert set(bsper[name])==set(ids) and abs(statistics.mean(bsper[name].values())-bs[name]['bertscore'])<1e-7
 per=m.score_rows(rr); delta,lo,hi=m.bootstrap(np.array([100*(per[i]['rougeL']-baseper[i]['rougeL']) for i in order])); r={k:100*statistics.mean(v[k] for v in per.values()) for k in ('rouge1','rouge2','rougeL')}
 r.update(method=name,stage=stage,split='validation_pilot',n=300,input_selection=ism,alpha=alpha,legal_mask=legal,beta=beta,delta_rougeL=delta,ci95_low=lo,ci95_high=hi,bertscore=bs[name]['bertscore'],mean_ms=statistics.mean(x['inference_time_ms'] for x in rr),same_headline_as_baseline=sum(idx[i]['prediction']==baseidx[i]['prediction'] for i in ids),source_zip=pathlib.Path(arc.filename).name,source_member=fn,predictions_sha256=sha(arc.read(fn)))
 res.append(r);allrows[name]=idx
for k,rr in full.items():
 per=m.score_rows(rr);fullres.append({'beam':k,**m.summarize(rr,per),'sha256':sha(a.read(f'outputs/mt5/predictions_val_beam{k}.jsonl'))})
# Guard comparison same predictions not same raw IDs unless evidence exists.
pairs={f'{x}_vs_{y}':sum(allrows[x][i]['prediction']==allrows[y][i]['prediction'] for i in ids) for x,y in [('G03','CAD1'),('G04','CAD1'),('G05','CAD2')]}
for name in ['CAD0','G01']:assert allrows[name].keys()==baseidx.keys() and next(x for x in res if x['method']==name)['same_headline_as_baseline']==300
for arc in [a,b,c,d,e,f,h,u]:assert arc.testzip() is None
hm=j(h,'manifest.json');assert all(sha(h.read(x['file']))==x['sha256'] and x['dataset_id'] not in ids for x in hm['cases'])
# Only aggregate counts from unblinded-free review sheet; no answer key access.
with open(p/'TV2_I42E_phieu_factuality.csv',encoding='utf-8-sig',newline='') as fh:
 rev=list(csv.DictReader(fh)); fields=list(rev[0]); scored=sum(str(x.get('factuality_1_5','')).strip() in ['1','2','3','4','5'] for x in rev)
for fn,data in [('pilot_inventory.csv',res),('full_validation_baseline.csv',fullres)]:
 with (out/fn).open('w',encoding='utf-8-sig',newline='') as fh:
  w=csv.DictWriter(fh,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
result={'status':'INVENTORY_COMPLETE_WITH_BLOCKERS','pilot_methods':17,'pilot_rows_including_reused_baseline':5100,'new_pilot_predictions':4800,'full_validation_predictions':9000,'unique_full_validation_ids':3000,'pilot_ids':300,'pairwise_reference_source_identity':'PASS','bertscore_input_bytes_match':17,'bertscore_means_recomputed':17,'guard_pair_same_headline':pairs,'factuality_sheet_rows':len(rev),'factuality_sheet_scored':scored,'test_result_zip_available':False,'demo_trace_cases':2,'demo_trace_runs':12,'remote_head_observed':'9327177ad90febee962ea7850ea3ebb7ed45922e','source_missing_remote':['methods/','evaluation/','experiments/','outputs/'],'source_archives':{pathlib.Path(x.filename).name:sha(pathlib.Path(x.filename).read_bytes()) for x in [a,b,c,d,e,f,h,u]},'pilot':res,'full_validation':fullres}
(out/'I44A_AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('PASS',len(res),len(rev),scored,pairs)
for r in res:print(r['method'],round(r['rougeL'],4),round(r['delta_rougeL'],4),[round(r[k],4) for k in ['ci95_low','ci95_high']],round(r['bertscore'],4),r['same_headline_as_baseline'])
print('full',[(x['beam'],x['rougeL']) for x in fullres])
