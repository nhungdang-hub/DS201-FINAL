import json, hashlib, zipfile, pathlib, types, csv, ast
import numpy as np
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--inputs',type=pathlib.Path,required=True)
parser.add_argument('--output',type=pathlib.Path,required=True)
args=parser.parse_args()
P=args.inputs; O=args.output; O.mkdir(parents=True,exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def fsha(p):return sha(p.read_bytes())
def j(z,n):return json.loads(z.read(n))
def rows(z,n):return [json.loads(l) for l in z.read(n).splitlines() if l.strip()]
def write(n,obj): (O/n).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
inputs=['TV2_I32_VALIDATION_RESULTS.zip','TV2_I44E_FULL_VALIDATION_RESULTS.zip','TV2_I48A_SOURCE_INTEGRATION.zip','DS201_TV2_I36_Test_COLAB.ipynb']
with zipfile.ZipFile(P/inputs[2]) as z:
 code=z.read('overlay/evaluation/metrics.py'); m=types.ModuleType('metrics');exec(compile(code,'metrics.py','exec'),m.__dict__)
with zipfile.ZipFile(P/inputs[0]) as z, zipfile.ZipFile(P/inputs[1]) as e:
 assert z.testzip() is None and e.testzip() is None
 hashes=j(e,'SHA256SUMS.json'); assert set(hashes)==set(e.namelist())-{'SHA256SUMS.json'} and all(sha(e.read(k))==v for k,v in hashes.items())
 manifest=j(z,'metadata/generation_manifest.json');gen=j(z,'outputs/mt5/generation_config_val_beam3.json'); summary={}; idref=None
 for k in [1,3,5]:
  n=f'outputs/mt5/predictions_val_beam{k}.jsonl';r=rows(z,n);assert len(r)==len({x['id'] for x in r})==3000;assert sha(z.read(n))==manifest['audit']['beams'][str(k)]['prediction_sha256']; a=[(x['id'],x['reference'],x['source']) for x in r];assert idref is None or idref==a;idref=a
  summary[k]=m.summarize(r,m.score_rows(r))
 assert sha(z.read('outputs/mt5/predictions_val_beam3.jsonl'))==sha(e.read('baseline_full.jsonl'))
 chosen=m.choose_beam({k:v['rougeL'] for k,v in summary.items()},.2);assert chosen==3
 b=rows(e,'baseline_full.jsonl');c=rows(e,'predictions_val_CAD_LOW_010_full.jsonl'); assert len(b)==len(c)==3000 and [(x['id'],x['reference'],x['source']) for x in b]==[(x['id'],x['reference'],x['source']) for x in c]
 ids=[x['id'] for x in b];coh=j(e,'cohorts.json');assert coh['full_validation']==ids; assert len(set(coh['i42d']+coh['original_pilot']+coh['demo']))==602 and set(coh['untouched_by_cad_development'])==set(ids)-set(coh['i42d']+coh['original_pilot']+coh['demo'])
 r=j(e,'rouge.json');bs=j(e,'bertscore.json'); bp=m.score_rows(b); cp=m.score_rows(c); br={x['id']:x for x in j(e,'bertscore_per_sample.json')};assert set(br)==set(ids)
 results={}
 for group in ['full_validation','untouched_by_cad_development','new_2700','i42d','original_pilot']:
  sub=coh[group];d=np.array([100*(cp[i]['rougeL']-bp[i]['rougeL']) for i in sub]); stats=m.bootstrap(d,10000,42); ref=r['groups'][group]['contrasts']['rougeL'];assert np.allclose(stats,[ref['delta'],*ref['ci95']],atol=1e-10)
  d2=np.array([br[i]['low_alpha']-br[i]['baseline'] for i in sub]); bst=m.bootstrap(d2,10000,42); brref=bs['groups'][group];assert np.allclose(bst,[brref['delta'],*brref['ci95']],atol=1e-10)
  results[group]={'n':len(sub),'rougeL_baseline':r['groups'][group]['baseline']['rougeL'],'rougeL_cad':r['groups'][group]['low_alpha']['rougeL'],'rougeL_delta':stats[0],'rougeL_ci95':list(stats[1:]),'bertscore_baseline':brref['baseline'],'bertscore_cad':brref['low_alpha'],'bertscore_delta':bst[0],'bertscore_ci95':list(bst[1:])}
 assert j(e,'bert_status.json')['status']=='COMPLETE';assert j(e,'preflight/preflight.json')['status']=='PASS';assert j(e,'reuse_check.json')['status']=='PASS';assert j(e,'pilot/pilot_manifest.json')['status']=='COMPLETE'
 nb=json.loads((P/inputs[3]).read_text());out_count=sum(len(x.get('outputs',[])) for x in nb['cells']); assert out_count==0
 assert gen['num_beams']==3 and gen['max_new_tokens']==64 and gen['early_stopping'] is True
 audit={'status':'PASS_PREPARATION_ONLY','remote_head_recorded_at_i45a':'cd7d1ac973f8d5daedff445e09a1c1bc7671c7ac','input_sha256':{x:fsha(P/x) for x in inputs},'checks':{'I32_three_beam_records_and_hashes':'PASS','I44E_manifest_files_verified':len(hashes),'I44E_baseline_byte_match':'PASS','I44E_3000_pairs':'PASS','cohort_exclusions':'PASS','ROUGE_L_bootstrap_recomputed_groups':len(results),'BERTScore_bootstrap_from_saved_scores_groups':len(results),'model_weights_loaded':False,'test_predictions_read':False,'I36_notebook_saved_outputs':out_count,'GPU_run':False},'beam_validation':{str(k):v for k,v in summary.items()},'cohort_results':results,'limitations':['No direct Google Drive access. Absence of mounted test ZIP does not establish that I36 never ran.','BERTScore aggregation and bootstrap checked, BERT encoder not rerun.','Factuality not read; alpha=0.10 not rated.','I36 old notebook archives interrupted partial predictions and starts over; no explicit test-revision equality check.']}
 write('I45A_AUDIT.json',audit)
 frozen={'status':'PROPOSED_FREEZE_PENDING_GROUP_CONFIRMATION','model':manifest['model'],'tokenizer':manifest['tokenizer'],'input_selection':'IS0_native_right_truncation','method':'HF_native_beam_search','cad_enabled':False,'alpha':0,'guard_enabled':False,'generation_config':gen,'inference':{'precision':'fp32','batch_size':1,'seed':42,'warmup_samples':5,'transformers':'4.57.6','sentencepiece':'0.2.2','datasets':'3.6.0','timing_scope':'tokenize + generate + decode; excludes file I/O'},'dataset':{'id':'hnhung/DS201','baseline_revision':manifest['dataset']['revision'],'group_revision':'42856650cd0293317bae6345b7574950a92ba929','split':'test','expected_rows':3000,'required_check':'exact id/text/summary/source equality across both revisions; if different stop and reconcile with group before inference','test_id_order_sha256':None},'selection':{'rule_beam_delta':.2,'chosen_beam':chosen,'validation_rougeL':{str(k):v['rougeL'] for k,v in summary.items()},'cad_low_alpha_untouched_validation':results['untouched_by_cad_development'],'gate':{'rougeL_delta_min':.2,'ci_lower_gt_zero':True,'bertscore_delta_min':0,'passed':False},'human_factuality':'pending; old rubric CAD alpha=0.25 cannot establish alpha=0.10 factuality'},'test_policy':{'scope':'baseline final candidate only, subject to group agreement; original protocol also requests prespecified ablation on test, any reduction must be documented','reuse_first':True,'no_test_tuning':True,'no_new_training':True,'official_evaluator_sha256':sha(code),'bootstrap_seed':42,'bootstrap_iterations':10000}}
 write('I45A_FREEZE_CONFIG.json',frozen)
 print('Audit PASS',len(hashes),chosen,results['untouched_by_cad_development'])
