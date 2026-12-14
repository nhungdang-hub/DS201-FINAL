import json, random, platform, os, sys
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import torch
import yaml


BEAM_COUNTS = (1, 3, 4, 5)


def load_config(path):
    c=yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    assert c['model']['id']=='google/mt5-small'
    assert c['model']['revision']=='73fb5dbe4756edadc8fbe8c769b0a109493acf7a'
    t=c['training']; d=c['data']; g=c['generation']
    if min(t['batch_size'],t['gradient_accumulation_steps'],t['max_epochs'],d['max_source_length'],d['max_target_length'],g['max_new_tokens'])<1: raise ValueError('Invalid positive configuration')
    if g['num_beams'] not in BEAM_COUNTS: raise ValueError('Invalid beams')
    return c


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def atomic_save(payload,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp')
    torch.save(payload,tmp); os.replace(tmp,path)


def write_json(payload,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8'); os.replace(tmp,path)


def environment():
    pkgs={}
    for p in ('torch','transformers','sentencepiece','protobuf','huggingface-hub','tokenizers','datasets','accelerate','numpy','PyYAML','matplotlib','rouge-score'):
        try: pkgs[p]=version(p)
        except PackageNotFoundError: pkgs[p]=None
    return dict(python=sys.version,platform=platform.platform(),packages=pkgs,cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)


def subset(rows,n,seed):
    if n is None:return rows
    if not 0<n<=len(rows):raise ValueError('Invalid subset size')
    indices=sorted(random.Random(seed).sample(range(len(rows)),n))
    return rows.select(indices) if hasattr(rows,'select') else [rows[i] for i in indices]


def device_for(name):
    if name=='auto':return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def precision_for(mode,device):
    if mode=='auto': mode='bf16' if device.type=='cuda' and torch.cuda.is_bf16_supported() else 'fp32'
    if mode not in ('fp32','bf16','fp16'):raise ValueError(mode)
    if mode!='fp32' and device.type!='cuda':raise ValueError('Mixed precision requires CUDA in this pipeline')
    if mode=='bf16' and not torch.cuda.is_bf16_supported():raise ValueError('BF16 unsupported')
    return mode


def autocast(mode,device):
    return torch.autocast(device_type=device.type,dtype=torch.bfloat16 if mode=='bf16' else torch.float16,enabled=mode!='fp32')
