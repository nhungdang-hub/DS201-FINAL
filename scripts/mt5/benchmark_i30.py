import sys, json, hashlib, time, zipfile, csv, gc, statistics, tempfile, math
from pathlib import Path
import torch
import numpy as np
from models.mt5.offline import deployment, local_dataset
from models.mt5.kaggle import deny_network

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*2**20),b''): h.update(block)
    return h.hexdigest()

bundle, model_zip, out = map(Path, sys.argv[1:])
expected=json.loads((out/'benchmark_input_manifest.json').read_text())
assert digest(model_zip)=='467c349cfe30f38194978642d08487f25da54f22a1f0e3652eb304cbf404f8f1', 'Wrong exported model ZIP'
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'BF16 GPU required'
with deny_network(), tempfile.TemporaryDirectory(prefix='i30_bench_',dir='/tmp') as tmp:
    bundle,identity=deployment(bundle)
    val=local_dataset(bundle/'dataset',identity['dataset']['splits'])['validation']
    assert len(val)==3000
    by_id={r['id']:r for r in val}
    assert len(by_id)==3000
    ids=expected['ordered_ids']
    assert len(ids)==len(set(ids))==520 and all(i in by_id for i in ids)
    rows=[{k:by_id[i][k] for k in ('id','text','summary','source')} for i in ids]
    canonical=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode('utf-8')
    actual=hashlib.sha256(canonical).hexdigest()
    assert actual==expected['sha256'], f'TV1 exact input differs: {actual}; STOP before GPU benchmark'
    print('TV1 input SHA256 PASS:',actual,flush=True)
    root=Path(tmp)/'TV2_FINAL_MODEL'
    with zipfile.ZipFile(model_zip) as z:
        # The entire ZIP was hash-verified before extraction.
        for name in z.namelist():
            if name.startswith('TV2_FINAL_MODEL/best_model/') or name in ('TV2_FINAL_MODEL/inference.py','TV2_FINAL_MODEL/config.json','TV2_FINAL_MODEL/predictions.jsonl','TV2_FINAL_MODEL/export_verification.json'):
                z.extract(name,tmp)
    cfg=json.loads((root/'config.json').read_text())
    ver=json.loads((root/'export_verification.json').read_text())
    assert ver['status']=='PASS' and ver['token_ids_equal'] and ver['stored_predictions_equal']
    assert cfg['seed']==42 and cfg['data']['max_source_length']==768 and cfg['generation']['num_beams']==4 and cfg['generation']['max_new_tokens']==64
    prior={r['id']:r for r in map(json.loads,(root/'predictions.jsonl').read_text(encoding='utf-8').splitlines())}
    assert len(prior)==3000 and all(prior[r['id']]['reference']==r['summary'] for r in rows)
    sys.path.insert(0,str(root))
    from inference import load
    torch.cuda.init(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model,tok=load(str(root/'best_model'),'cuda')
    assert model.device.type=='cuda'
    model.eval()
    print('GPU:',torch.cuda.get_device_name(0),'| warmup 20 + measured 500 | Beam 4, BF16',flush=True)
    @torch.inference_mode()
    def predict(text):
        torch.cuda.synchronize()
        t0=time.perf_counter()
        inputs={k:v.to(model.device) for k,v in tok([text],max_length=768,truncation=True,padding=True,return_tensors='pt',add_special_tokens=True).items()}
        torch.cuda.synchronize()
        t1=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            generated=model.generate(**inputs,num_beams=4,max_new_tokens=64,do_sample=False,length_penalty=1.0)
        torch.cuda.synchronize()
        t2=time.perf_counter()
        pred=tok.batch_decode(generated.cpu(),skip_special_tokens=True)[0]
        return pred,(t2-t1)*1000,(time.perf_counter()-t0)*1000
    records=[]
    wall=time.perf_counter()
    for i,row in enumerate(rows):
        pred,ms,e2e=predict(row['text'])
        assert math.isfinite(ms) and math.isfinite(e2e) and ms>0 and e2e>=ms
        records.append(dict(id=row['id'],reference=row['summary'],prediction=pred,source=row['source'],inference_time_ms=ms,end_to_end_ms=e2e,warmup=i<20,matches_i29_prediction=pred==prior[row['id']]['prediction']))
        if (i+1)==20 or (i+1)%100==0: print(f'{i+1}/520 complete',flush=True)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-wall
    peak=dict(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__))
    measured=records[20:]
    assert len(measured)==500
    lat=np.array([r['inference_time_ms'] for r in measured]); e2e=np.array([r['end_to_end_ms'] for r in measured])
    summary=dict(run='length_768_seed_42',beam=4,batch_size=1,warmup=20,n=500,latency_mean_ms=float(lat.mean()),latency_median_ms=float(np.median(lat)),latency_p95_ms=float(np.percentile(lat,95)),**peak,scope='synchronized model.generate only; PyTorch peak allocated/reserved from before model load through all 520 inferences',precision='bf16_autocast_fp32_weights',input_length=768,max_new_tokens=64,end_to_end_mean_ms=float(e2e.mean()),end_to_end_median_ms=float(np.median(e2e)),end_to_end_p95_ms=float(np.percentile(e2e,95)),benchmark_input_sha256=actual,benchmark_input_exact_match=True,checkpoint_sha256=cfg['checkpoint_sha256'],model_zip_sha256=digest(model_zip),parameters=sum(p.numel() for p in model.parameters()),stored_predictions_matches=sum(r['matches_i29_prediction'] for r in records),elapsed_seconds=elapsed,test_evaluated=False,hardware_matches_tv1=False,timing_scope_tv1_exact_match='unverified: TV1 internal evaluator absent from supplied ZIP')
    dest=out/'benchmark'/'length_768_seed_42';dest.mkdir(parents=True,exist_ok=True)
    (dest/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
    (dest/'peak.json').write_text(json.dumps(peak,indent=2),encoding='utf-8')
    (out/'benchmark_summary.json').write_text(json.dumps([summary],indent=2),encoding='utf-8')
    with (out/'benchmark_summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary));w.writeheader();w.writerow(summary)
    print(json.dumps(summary,indent=2),flush=True)
    print('I30 BENCHMARK PASS',flush=True)
