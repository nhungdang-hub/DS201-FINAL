"""Recompute the final test comparison from published predictions (CPU only)."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


def main(root):
    root = Path(root)
    def read(path): return json.loads((root / path).read_text(encoding='utf-8'))
    def digest(path): return hashlib.sha256((root / path).read_bytes()).hexdigest()
    mp = 'evaluation/metrics.py'
    assert digest(mp) == '097a8f031634ed6aeff55a7f7306504d627ca788f646aa983653a03d3f4f8150'
    spec = importlib.util.spec_from_file_location('group_metrics', root / mp)
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    out = 'outputs/mt5/'
    rep = 'reports/mt5/experiments/'
    b, c = rep+'i45b/metadata/', rep+'i45c/metadata/'
    bpath, cpath = out+'predictions_test_beam3.jsonl', out+'predictions_test_IS1b.jsonl'
    a = metrics.load_predictions(root/bpath); z = metrics.load_predictions(root/cpath)
    ids = [r['id'] for r in a]
    assert len(ids)==len(set(ids))==len(z)==3000
    assert [(r['id'],r['reference'],r['source']) for r in a]==[(r['id'],r['reference'],r['source']) for r in z]
    assert digest(bpath)==read(b+'test_audit.json')['prediction_sha256']
    assert digest(cpath)==read(c+'test_audit.json')['prediction_sha256']
    assert read(b+'dataset_manifest.json')==read(c+'dataset_manifest.json')
    assert hashlib.sha256('\n'.join(ids).encode()).hexdigest()==read(b+'dataset_manifest.json')['test_id_sha256']
    rb,rc=read(out+'run_config_test_beam3.json'),read(out+'run_config_test_IS1b.json')
    for k in ('checkpoint_zip_sha256','generation_config','dataset','freeze_sha256','precision','batch_size'):
        assert rb[k]==rc[k],k
    assert rb['generation_config']['num_beams']==3 and rb['generation_config']['max_new_tokens']==64
    assert rc['is_config']['method']=='IS1b' and rc['is_config']['head_ratio']==0.7 and not rc['is_config']['cad_enabled']
    with (root/(c+'truncation_test.csv')).open(encoding='utf-8',newline='') as f: tr=list(csv.DictReader(f))
    assert [r['id'] for r in tr]==ids
    assert all(int(r['truncated'])==int(int(r['input_tokens'])>768) for r in tr)
    sel=read(c+'selection_test_IS1b.json')
    assert [r['id'] for r in sel]==ids
    for r,t in zip(sel,tr):
        assert r['source_tokens']==int(t['input_tokens']) and r['selected_tokens']<=768
        assert r['baseline_truncated']==bool(int(t['truncated']))
    short=[r['id'] for r in tr if int(r['truncated'])==0]; long=[r['id'] for r in tr if int(r['truncated'])==1]
    assert len(short)==365 and len(long)==2635
    am={r['id']:r for r in a}; zm={r['id']:r for r in z}
    assert all(am[i]['prediction']==zm[i]['prediction'] for i in short)
    pa,pz=metrics.score_rows(a),metrics.score_rows(z)
    for rows,per,file in [(a,pa,'test_metrics_beam3.json'),(z,pz,'test_metrics_IS1b.json')]:
        actual=metrics.summarize(rows,per); recorded=read(out+file)
        for k in ('rouge1','rouge2','rougeL','n_samples','avg_inference_time_ms','median_inference_time_ms','p95_inference_time_ms'):
            assert actual[k]==recorded[k], (file,k,actual[k],recorded[k])
    bert=read(c+'bertscore_per_sample.json'); assert set(bert['baseline'])==set(bert['IS1b'])==set(ids)
    assert abs(np.mean(list(bert['baseline'].values()))-read(b+'bertscore.json')['bertscore'])<1e-5
    pr,pb=read(c+'paired_rouge.json'),read(c+'paired_bertscore.json')
    n=0
    for group,subset in [('all',ids),('baseline_truncated',long),('baseline_not_truncated',short)]:
        subset=sorted(subset,key=str)
        for k in ('rouge1','rouge2','rougeL','bertscore'):
            if k=='bertscore': x,y=[np.array([bert[m][i] for i in subset]) for m in ('baseline','IS1b')]; rec=pb[group]
            else: x,y=[np.array([p[i][k]*100 for i in subset]) for p in (pa,pz)]; rec=pr[group][k]
            d=y-x; mean,lo,hi=metrics.bootstrap(d,10000,42)
            assert rec['n']==len(subset)
            for key,value in [('baseline',x.mean()),('IS1b',y.mean()),('delta',mean),('ci95_low',lo),('ci95_high',hi)]:
                assert np.isclose(rec[key],value,atol=1e-9,rtol=0), (group,k,key,rec[key],value)
            for key,value in [('improved',(d>1e-10).sum()),('equal',(abs(d)<=1e-10).sum()),('decreased',(d< -1e-10).sum())]:
                assert rec[key]==value
            n+=1
    result={'status':'PASS','test_predictions':6000,'matched_ids':3000,'nontruncated_identity':365,'selected_token_budget_pass':3000,'paired_comparisons_recomputed':n,'rouge':'recomputed','bertscore':'reaggregated from saved scores; encoder not rerun','dataset_identity':'saved manifests checked; no redownload','latency':'recorded in separate sessions'}
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);args=parser.parse_args();main(args.repo)
