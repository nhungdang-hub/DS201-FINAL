"""Single-device transparent training; exact token-weighted accumulation; epoch resume."""
import argparse, math, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .tokenizer import Collator, load_tokenizer
from .model import load_model, verify
from .metrics import rouge_scores
from .utils import (load_config, seed_everything, rng_state, restore_rng, atomic_save,
                    write_json, environment, subset, device_for, precision_for, autocast)


def forward(model, batch, device):
    return model(**{k:batch[k].to(device) for k in ('input_ids','attention_mask','labels')},use_cache=False)


def windows(loader, size):
    group=[]
    for batch in loader:
        group.append(batch)
        if len(group)==size: yield group; group=[]
    if group: yield group


def train_epoch(model, loader, optimizer, scheduler, scaler, device, mode, accumulation, clip):
    model.train(); loss_sum=tokens=updates=0; norms=[]
    for group in windows(loader,accumulation):
        counts=[int(b['labels'].ne(-100).sum()) for b in group]
        total=sum(counts)
        if not total or min(counts)<=0: raise ValueError('Empty target')
        optimizer.zero_grad(set_to_none=True)
        for batch,n in zip(group,counts):
            with autocast(mode,device): out=forward(model,batch,device)
            if not torch.isfinite(out.loss): raise FloatingPointError('Nonfinite training loss')
            scaler.scale(out.loss*(n/total)).backward()
            loss_sum+=float(out.loss.detach())*n; tokens+=n
        scaler.unscale_(optimizer)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True)
        scaler.step(optimizer); scaler.update(); scheduler.step()
        norms.append(float(norm)); updates+=1
    if not tokens: raise ValueError('Empty training loader')
    return dict(train_loss=loss_sum/tokens,optimizer_updates=updates,gradient_norm_mean=sum(norms)/updates,
                gradient_norm_max=max(norms),learning_rate=optimizer.param_groups[0]['lr'])


@torch.inference_mode()
def validate(model,loader,tok,device,mode,generation):
    model.eval(); total=tokens=0; preds=[]; refs=[]
    for batch in loader:
        n=int(batch['labels'].ne(-100).sum())
        with autocast(mode,device):
            out=forward(model,batch,device)
            if not torch.isfinite(out.loss):raise FloatingPointError('Nonfinite validation loss')
            total+=float(out.loss)*n; tokens+=n
            ids=model.generate(input_ids=batch['input_ids'].to(device),attention_mask=batch['attention_mask'].to(device),
                               **generation_kwargs(generation))
        preds.extend(tok.batch_decode(ids.cpu(),skip_special_tokens=True)); refs.extend(r['summary'] for r in batch['rows'])
    if not tokens: raise ValueError('Empty validation loader')
    return dict(validation_loss=total/tokens,**rouge_scores(preds,refs))


def generation_kwargs(g):
    return dict(max_new_tokens=g['max_new_tokens'],num_beams=g['num_beams'],do_sample=False,
                length_penalty=g['length_penalty'])


def make_scheduler(optimizer, steps, warmup_ratio):
    warmup=int(steps*warmup_ratio)
    def factor(step):
        if warmup and step<warmup:return step/max(1,warmup)
        return max(0.,(steps-step)/max(1,steps-warmup))
    return torch.optim.lr_scheduler.LambdaLR(optimizer,factor)


def make_optimizer(model, t):
    decay=[]; no_decay=[]
    for name,p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim<2 or name.endswith('.bias') else decay).append(p)
    return torch.optim.AdamW([{'params':decay,'weight_decay':t['weight_decay']},
                             {'params':no_decay,'weight_decay':0.}],lr=t['learning_rate'])


def save_state(path,model,optimizer,scheduler,scaler,state,config):
    atomic_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                     scaler=scaler.state_dict(),state=state,config=config,rng=rng_state()),path)


def restore_state(path,model,optimizer,scheduler,scaler,config):
    # Trusted local checkpoint only: contains Python/NumPy RNG state.
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if ck['config']!=config:raise ValueError('Resume requires identical config (including epoch budget)')
    model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler']); restore_rng(ck['rng'])
    return ck['state']


def curves(history,root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for filename,keys,ylabel in [('loss_curve.png',['train_loss','validation_loss'],'Token-weighted CE'),('rouge_curve.png',['rouge1','rouge2','rougeL'],'ROUGE F1')]:
        fig,ax=plt.subplots()
        for k in keys:ax.plot([x['epoch'] for x in history],[x[k] for x in history],label=k)
        ax.set(xlabel='Epoch',ylabel=ylabel);ax.legend();fig.tight_layout();fig.savefig(root/filename,dpi=150);plt.close(fig)


def fit(model,tok,train_rows,val_rows,config,root,resume=False,stop_after_epoch=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    t=config['training']; d=config['data']; seed=config['seed']; device=device_for(t['device']); mode=precision_for(t['precision'],device)
    model.to(device); collate=Collator(tok,d['max_source_length'],d['max_target_length'])
    optimizer=make_optimizer(model,t)
    micro_steps=math.ceil(len(train_rows)/t['batch_size']); steps=math.ceil(micro_steps/t['gradient_accumulation_steps'])*t['max_epochs']
    scheduler=make_scheduler(optimizer,steps,t['warmup_ratio']); scaler=torch.amp.GradScaler('cuda',enabled=mode=='fp16')
    state=dict(epoch=0,best=-1.,bad_epochs=0,history=[],global_step=0)
    if resume:state=restore_state(root/'last.pt',model,optimizer,scheduler,scaler,config)
    elif (root/'last.pt').exists():raise FileExistsError('Existing run: use --resume or new directory')
    write_json(dict(config=config,environment=environment(),resolved_precision=mode,device=str(device),train_records=len(train_rows),validation_records=len(val_rows),planned_updates=steps),root/'run.json')
    val_loader=DataLoader(val_rows,batch_size=t['eval_batch_size'],collate_fn=collate,num_workers=0)
    for epoch in range(state['epoch']+1,t['max_epochs']+1):
        if state['bad_epochs']>=t['early_stopping_patience'] or (stop_after_epoch is not None and epoch>stop_after_epoch):break
        generator=torch.Generator().manual_seed(seed+epoch)
        loader=DataLoader(train_rows,batch_size=t['batch_size'],shuffle=True,generator=generator,collate_fn=collate,num_workers=0)
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device);torch.cuda.synchronize(device)
        start=time.perf_counter()
        train_info=train_epoch(model,loader,optimizer,scheduler,scaler,device,mode,t['gradient_accumulation_steps'],t['gradient_clip'])
        val_info=validate(model,val_loader,tok,device,mode,config['generation'])
        if device.type=='cuda':torch.cuda.synchronize(device)
        row=dict(epoch=epoch,**train_info,**val_info,seconds=time.perf_counter()-start,
                 peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)
        state['epoch']=epoch;state['history'].append(row);state['global_step']+=train_info['optimizer_updates']
        improved=val_info['rougeL']>state['best']
        if improved:state['best']=val_info['rougeL'];state['bad_epochs']=0
        else:state['bad_epochs']+=1
        if improved:save_state(root/'best.pt',model,optimizer,scheduler,scaler,state,config)
        save_state(root/'last.pt',model,optimizer,scheduler,scaler,state,config)
        write_json(state,root/'history.json'); curves(state['history'],root);print(row,flush=True)
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--resume',action='store_true');p.add_argument('--allow-full',action='store_true');p.add_argument('--stop-after-epoch',type=int);a=p.parse_args()
    c=load_config(a.config);d=c['data'];seed_everything(c['seed'])
    if d['train_samples'] is None and not a.allow_full: p.error('Full run requires --allow-full')
    from .data import load_data, REVISION, DATASET_ID
    if (DATASET_ID,REVISION)!=(d['dataset_id'],d['revision']):raise ValueError('I01 revision mismatch')
    ds=load_data(); train_rows=subset(ds['train'],d['train_samples'],c['seed']);val_rows=train_rows if d['memorization'] else subset(ds['validation'],d['validation_samples'],c['seed'])
    tok=load_tokenizer(c['model']['id'],c['model']['revision']);model=load_model(c['model']['id'],c['model']['revision']);write_json(verify(model,tok),Path(a.output_dir)/'model.json')
    fit(model,tok,train_rows,val_rows,c,a.output_dir,a.resume,a.stop_after_epoch)

if __name__=='__main__':main()
