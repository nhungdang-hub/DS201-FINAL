"""Frozen decoder orchestration; new 2700 rows only."""
from pathlib import Path
import torch
from scripts.mt5.i39_cad import (prepare_gpu,load_checkpoint,build_adapter,cad_config,decode_text,run_identity,run_preflight,run_pilot,write_json)
from methods.contrastive_decoding import decode
from methods.contrastive_decoding.validation import load_pilot,index_jsonl,file_sha256
from scripts.mt5.i44e_eval import read,require,verify_compatible,PRED

@torch.inference_mode()
def run(config, checkpoint, inputs, project):
    project.mkdir(parents=True,exist_ok=True)
    prepare_gpu(config)
    rows,baseline,audit=load_pilot(config['dataset'],inputs)
    identity=run_identity(config,audit)
    old=read(inputs/'i42d/pilot/pilot_manifest.json')
    verify_compatible(old,{'identity':identity})
    # Refuse to overwrite a partial run with different runtime/configuration.
    manifest=project/'pilot/pilot_manifest.json';prepath=project/'preflight/preflight.json'
    if manifest.exists():
        m=read(manifest);require(m['identity']==identity,'Existing run identity differs; preserve old progress')
        require(prepath.is_file() and m['preflight_sha256']==file_sha256(prepath),'Resume preflight mismatch')
    # Verify exact positive-alpha token IDs on the 12 previously chosen preflight examples.
    oldpre=read(inputs/'i42d/preflight/preflight.json')
    selected=list(dict.fromkeys(r['id'] for r in oldpre['comparisons'] if r['beam_size']==3))
    require(len(selected)==12,'Expected 12 I42D replay cases')
    oldrows,_,_=load_pilot(old['identity']['config']['dataset'],inputs/'i42d')
    rowmap={r['id']:r for r in oldrows};prior=index_jsonl(inputs/'i42d'/PRED,('reference','prediction','source'))
    report={'status':'RUNNING','checks':[],'identity':identity,'prior_code_sha256':old['identity']['code_sha256']}
    write_json(project/'reuse_check.json',report)
    with load_checkpoint(config,checkpoint) as (model,tokenizer):
        adapter=build_adapter(config,model,tokenizer)
        for i in selected:
            got=decode(adapter,rowmap[i]['text'],cad_config(config,.1))
            exact=list(got.token_ids)==prior[i]['token_ids'] and decode_text(tokenizer,got.token_ids)==prior[i]['prediction']
            report['checks'].append({'id':i,'exact_token_ids_and_text':exact})
            if not exact:
                report['status']='FAIL';write_json(project/'reuse_check.json',report);raise RuntimeError('I42D positive-alpha reproduction mismatch')
    del adapter, model, tokenizer
    torch.cuda.empty_cache()
    report['status']='PASS';write_json(project/'reuse_check.json',report);print('I42D reuse check: 12/12 PASS',flush=True)
    if prepath.exists() and read(prepath).get('status')=='PASS':
        pre=read(prepath);require(pre['identity']==identity,'Existing preflight identity differs')
    else:
        require(not manifest.exists(),'Cannot replace preflight associated with existing run')
        pre=run_preflight(config,checkpoint,inputs,project/'preflight')
    require(pre['status']=='PASS' and len(pre['comparisons'])==24,'Preflight failed')
    print('Preflight: 24/24 PASS',flush=True)
    if manifest.exists() and read(manifest)['status']=='COMPLETE':
        m=read(manifest);require(m['methods']['CAD_LOW_010']['predictions_sha256']==file_sha256(project/PRED),'Completed file checksum mismatch');return m
    return run_pilot(config,checkpoint,inputs,project/'pilot',prepath)
