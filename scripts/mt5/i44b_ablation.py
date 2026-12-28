"""Fixed validation-pilot 2x2 ablation; only the joint arm is new."""
import csv, hashlib, json, math, statistics, time
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from methods.contrastive_decoding.validation import file_sha256, index_jsonl, id_order_sha256
from evaluation.metrics import score_rows, bootstrap, summarize

METHOD = 'IS1b_CAD1'
NAMES = ('Baseline','IS1b','CAD1',METHOD)
FILES = ('baseline_pilot.jsonl','IS1b.jsonl','CAD1.jsonl')


def write_json(path, value):
    atomic(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def atomic(path, text):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(text, encoding='utf-8'); tmp.replace(path)


def write_rows(path, rows):
    atomic(path, ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in rows))


def validate_inputs(inputs):
    ids = json.loads((inputs/'pilot_ids.json').read_text(encoding='utf-8'))
    if len(ids)!=300 or len(set(ids))!=300 or id_order_sha256(ids)!='4cf130e2766f3b757a0ddedd64a6a60de2b5187a98caf8b3df0e865c2b501fd4':
        raise ValueError('Pilot IDs/order mismatch')
    arms = {n:index_jsonl(inputs/f, ('reference','prediction','source')) for n,f in zip(NAMES,FILES)}
    selections = index_jsonl(inputs/'selection_IS1b.jsonl', ())
    with (inputs/'truncation.csv').open(encoding='utf-8') as f:
        flags = list(csv.DictReader(f))
    cut={r['id']:r['truncated']=='true' for r in flags}
    lengths={r['id']:int(r['input_tokens']) for r in flags}
    if len(flags)!=300 or any(r['truncated'] not in ('true','false') for r in flags) or set(cut)!=set(ids) or sum(cut.values())!=264:
        raise ValueError('Truncation mismatch')
    if any(set(r)!=set(ids) for r in (*arms.values(),selections)):
        raise ValueError('Historical arm IDs mismatch')
    for i in ids:
        r=arms['Baseline'][i]; s=selections[i]; c=arms['CAD1'][i]
        if any((a[i]['reference'],a[i]['source'])!=(r['reference'],r['source']) for a in arms.values()):raise ValueError('Metadata mismatch')
        if c['method']!='CAD1' or c['alpha']!=.25 or c['split']!='validation':raise ValueError('CAD config mismatch')
        if s['config']!={'head_ratio':.7} or s['baseline_truncated']!=cut[i] or s['source_tokens']!=lengths[i] or s['effective_tokens']>768:raise ValueError('IS evidence mismatch')
        if not cut[i] and arms['IS1b'][i]['prediction']!=r['prediction']:raise ValueError('Short article historical mismatch')
    return ids, arms, selections, cut


def validate_progress(rows, ids, arms, selections, cut):
    if len(rows)>len(ids) or [r['id'] for r in rows]!=ids[:len(rows)]:raise ValueError('Resume IDs/order mismatch')
    for r in rows:
        i=r['id']; b=arms['Baseline'][i]; c=arms['CAD1'][i]
        if (r['reference'],r['source'])!=(b['reference'],b['source']) or r['method']!=METHOD or r['alpha']!=.25 or r['split']!='validation' or r['input_selection']!='IS1b':raise ValueError('Resume metadata mismatch')
        if r['selection']!={k:v for k,v in selections[i].items() if k not in ('id','selection_time_ms')}:raise ValueError('Resume selection mismatch')
        if not cut[i] and (r['token_ids']!=c['token_ids'] or r['prediction']!=c['prediction']):raise ValueError('Short article CAD identity mismatch')
        if not isinstance(r['prediction'],str) or not math.isfinite(r['inference_time_ms']) or r['inference_time_ms']<0:raise ValueError('Resume record invalid')


def metrics_table(ids, arms, cut, metric_arrays=None):
    per={n:score_rows([arms[n][i] for i in ids]) for n in NAMES}
    scores={n:{m:np.array([100*per[n][i][m] for i in ids]) for m in ('rouge1','rouge2','rougeL')} for n in NAMES}
    if metric_arrays is not None:
        for n in NAMES:scores[n]['bertscore']=np.array([metric_arrays[n][i] for i in ids])
    groups={'all':np.ones(len(ids),dtype=bool),'truncated':np.array([cut[i] for i in ids]),'not_truncated':np.array([not cut[i] for i in ids])}
    result={}
    for group,mask in groups.items():
        out={'n':int(mask.sum()),'means':{},'paired_contrasts':{}}
        for n in NAMES:out['means'][n]={m:float(v[mask].mean()) for m,v in scores[n].items()}
        for m in scores['Baseline']:
            a,b,c,d=[scores[n][m][mask] for n in NAMES]
            out['paired_contrasts'][m]={k:list(bootstrap(v)) for k,v in {'IS_minus_base':b-a,'CAD_minus_base':c-a,'joint_minus_base':d-a,'joint_minus_IS':d-b,'joint_minus_CAD':d-c,'interaction':d-b-c+a}.items()}
        result[group]=out
    return result


def package(output, destination):
    temp=destination.with_suffix('.tmp')
    files=['manifest.json','preflight.json','predictions_val_IS1b_CAD1.jsonl','ablation_rouge.json','ablation_bertscore.json','bertscore_joint_per_sample.json','bert_status.json']
    with ZipFile(temp,'w',ZIP_DEFLATED) as z:
        included=[]
        for f in files:
            p=output/f
            if p.is_file():z.write(p,f);included.append(f)
        z.writestr('SHA256SUMS.txt',''.join(f'{file_sha256(output/f)}  {f}\n' for f in included))
    with ZipFile(temp) as z:
        if z.testzip():raise ValueError('ZIP CRC failure')
    temp.replace(destination)


def run(inputs, archive, output, package_hash):
    import torch
    from scripts.mt5.i39_cad import read_config, prepare_gpu, runtime_info, load_checkpoint, build_adapter, cad_config, baseline_config, decode_text
    from methods.contrastive_decoding import decode
    from methods.contrastive_decoding.validation import load_pilot
    from methods.input_selection.input_selector import hf_budget, select_input
    config=read_config(); prepare_gpu(config)
    if 'T4' not in torch.cuda.get_device_name(0):raise RuntimeError('Use T4 GPU for comparable inference')
    ids, arms, selections, cut=validate_inputs(inputs)
    rows, _, audit=load_pilot(config['dataset'],inputs)
    if [r['id'] for r in rows]!=ids:raise ValueError('Dataset IDs/order mismatch')
    if file_sha256(archive)!=config['model']['checkpoint_zip_sha256']:raise ValueError('Checkpoint mismatch')
    identity={'bundle_sha256':package_hash,'config':config,'runtime':runtime_info(),'dataset_audit':audit,'method':METHOD,'head_ratio':.7,'alpha':.25}
    output.mkdir(parents=True,exist_ok=True); manifest_path=output/'manifest.json'; partial=output/'progress.jsonl'; final=output/'predictions_val_IS1b_CAD1.jsonl'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest['identity']!=identity:raise ValueError('Resume identity mismatch; preserve old output and use a separate run directory')
    else:
        if partial.exists() or final.exists():raise ValueError('Orphan predictions without manifest')
        manifest={'status':'RUNNING','identity':identity,'new_arm':METHOD};write_json(manifest_path,manifest)
    progress=[json.loads(l) for l in (final if final.exists() else partial).read_text(encoding='utf-8').splitlines()] if final.exists() or partial.exists() else []
    validate_progress(progress,ids,arms,selections,cut)
    if final.exists() and len(progress)!=300:raise ValueError('Incomplete final file')
    if len(progress)<300:
        with load_checkpoint(config,archive) as (model,tokenizer), torch.inference_mode():
            adapter=build_adapter(config,model,tokenizer); budget=hf_budget(tokenizer)
            def select(row):
                i=row['id']; chosen,info=select_input(row['text'],budget,768,'IS1b')
                expected={k:v for k,v in selections[i].items() if k not in ('id','selection_time_ms')}
                if info!=expected or (not cut[i] and chosen!=row['text']) or budget.count(chosen)>768:raise ValueError('Selector mismatch: '+i)
                return chosen,info
            # Verify selection metadata on all 300 without model generation.
            for row in rows:select(row)
            print('Selection audit: 300/300',flush=True)
            prior=adapter.encode_input(None)
            if prior['input_ids'].tolist()!=[[1]] or prior['attention_mask'].tolist()!=[[1]]:raise ValueError('No-context branch mismatch')
            pre={'status':'RUNNING','selection_matches':300,'checks':[]};write_json(output/'preflight.json',pre)
            chosen_rows=[r for r in rows if not cut[r['id']]][:4]+[r for r in rows if cut[r['id']]][:4]
            for row in chosen_rows:
                i=row['id']; selected,_=select(row)
                hf=model.generate(**adapter.encode_input(selected),generation_config=baseline_config(config,3))[0].tolist()
                zero=list(decode(adapter,selected,cad_config(config,0)).token_ids)
                raw=list(decode(adapter,row['text'],cad_config(config,.25)).token_ids)
                checks={'id':i,'truncated':cut[i],'selected_native_title_match':decode_text(tokenizer,hf)==arms['IS1b'][i]['prediction'],'selected_alpha0_ids_match':zero==hf,'original_CAD1_ids_match':raw==arms['CAD1'][i]['token_ids']}
                pre['checks'].append(checks);write_json(output/'preflight.json',pre)
                if not all(checks[k] for k in ('selected_native_title_match','selected_alpha0_ids_match','original_CAD1_ids_match')):
                    pre['status']='FAIL';write_json(output/'preflight.json',pre);raise RuntimeError('Preflight failed: '+i)
            pre['status']='PASS';write_json(output/'preflight.json',pre);print('Preflight PASS: 8 rows / 24 checks',flush=True)
            settings=cad_config(config,.25)
            for row in rows[:5]:decode(adapter,select(row)[0],settings)
            for row in rows[len(progress):]:
                i=row['id'];torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                chosen,info=select(row);result=decode(adapter,chosen,settings);pred=decode_text(tokenizer,result.token_ids);torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
                record={'id':i,'reference':row['summary'],'source':row['source'],'prediction':pred,'model':'mt5','method':METHOD,'input_selection':'IS1b','alpha':.25,'split':'validation','selection':info,'selected_text_sha256':hashlib.sha256(chosen.encode()).hexdigest(),'token_ids':list(result.token_ids),'generated_tokens':sum(t not in {0,1} for t in result.token_ids[1:]),'hit_max_len':result.stop_reason=='max_new_tokens','stop_reason':result.stop_reason,'sequence_score':result.sequence_score,'inference_time_ms':elapsed,'peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20}
                if not cut[i] and (record['token_ids']!=arms['CAD1'][i]['token_ids'] or pred!=arms['CAD1'][i]['prediction']):raise RuntimeError('Short-article invariant failed: '+i)
                progress.append(record)
                if len(progress)%5==0 or len(progress)==300:
                    write_rows(partial,progress);print(f'{METHOD}: {len(progress)}/300',flush=True)
    validate_progress(progress,ids,arms,selections,cut)
    if len(progress)!=300:raise ValueError('Incomplete joint arm')
    if not final.exists():
        if not partial.exists():raise ValueError('Missing progress file')
        partial.replace(final)
    arms[METHOD]={r['id']:r for r in progress}
    result=metrics_table(ids,arms,cut)
    result['summary']=summarize(progress,score_rows(progress));result['latency_scope']='selection + tokenization + CAD generation + decode; historical arms measured separately'
    write_json(output/'ablation_rouge.json',result)
    manifest.update(status='COMPLETE_ROUGE',rows=300,prediction_sha256=file_sha256(final),short_CAD1_exact=36,preflight_sha256=file_sha256(output/'preflight.json'))
    write_json(manifest_path,manifest)
    print('COMPLETE_ROUGE: 300/300',flush=True)
    return result


def run_bert(inputs, output):
    import gc, unicodedata, torch
    from bert_score import BERTScorer
    from importlib.metadata import version
    if version('bert-score')!='0.3.13':raise RuntimeError('Wrong bert-score version')
    ids,arms,selections,cut=validate_inputs(inputs)
    final=output/'predictions_val_IS1b_CAD1.jsonl'; manifest=json.loads((output/'manifest.json').read_text())
    if manifest['status']!='COMPLETE_ROUGE' or file_sha256(final)!=manifest['prediction_sha256']:raise ValueError('Run generation first')
    rows=[json.loads(l) for l in final.read_text(encoding='utf-8').splitlines()];validate_progress(rows,ids,arms,selections,cut)
    arms[METHOD]={r['id']:r for r in rows}
    saved=json.loads((inputs/'bertscore_reference.json').read_text(encoding='utf-8'))
    if any(set(saved[n])!=set(ids) for n in NAMES[:3]):raise ValueError('Saved BERTScore IDs mismatch')
    gc.collect();torch.cuda.empty_cache()
    scorer=BERTScorer(model_type='bert-base-multilingual-cased',num_layers=9,batch_size=32,idf=False,rescale_with_baseline=False,use_fast_tokenizer=False)
    def score(n, subset):
        norm=lambda s:unicodedata.normalize('NFC',s.strip())
        _,_,f=scorer.score([norm(arms[n][i]['prediction']) for i in subset],[norm(arms[n][i]['reference']) for i in subset])
        return dict(zip(subset,(100*f.detach().cpu().numpy()).tolist()))
    # Earlier evaluator did not pin the weight revision. Sample parity is a guard, not a proof of revision identity.
    control=ids[:12];errors={n:max(abs(v-saved[n][i]) for i,v in score(n,control).items()) for n in NAMES[:3]}
    status={'status':'PASS' if max(errors.values())<=.05 else 'FAIL','control_n_per_arm':12,'max_abs_error_points':errors,'tolerance_points':.05,'model':'bert-base-multilingual-cased','layer':9,'hash':scorer.hash,'historical_weight_revision':'not recorded'}
    write_json(output/'bert_status.json',status)
    if status['status']!='PASS':raise RuntimeError('BERTScore parity failed; ROUGE results remain valid')
    saved[METHOD]=score(METHOD,ids);write_json(output/'bertscore_joint_per_sample.json',saved[METHOD]);write_json(output/'ablation_bertscore.json',metrics_table(ids,arms,cut,saved));print('BERTScore COMPLETE: 300 new scores',flush=True)
