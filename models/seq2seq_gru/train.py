from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import JsonlHeadlineDataset, Seq2SeqCollator
from .metrics import rouge_scores
from .model import Seq2SeqGRU
from .tokenizer import SentencePieceTokenizer
from .utils import file_sha256, load_config, restore_checkpoint, save_checkpoint, seed_everything


def _write_training_curves(history: list[dict], output_dir: Path) -> None:
    """Write plots only from metrics produced by an actual training run."""
    if not history:
        return
    import matplotlib.pyplot as plt
    figures=output_dir/"figures";figures.mkdir(exist_ok=True)
    epochs=[row["epoch"]+1 for row in history]
    fig,ax=plt.subplots();ax.plot(epochs,[row["train_loss"] for row in history],label="train")
    ax.plot(epochs,[row["validation_loss"] for row in history],label="validation")
    ax.set(xlabel="Epoch",ylabel="Token-weighted loss");ax.legend();fig.tight_layout();fig.savefig(figures/"loss_curve.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots();ax.plot(epochs,[row["rougeL"] for row in history],label="validation ROUGE-L")
    ax.set(xlabel="Epoch",ylabel="ROUGE-L F1 (0–1)");ax.legend();fig.tight_layout();fig.savefig(figures/"rouge_curve.png",dpi=150);plt.close(fig)


def build_model(config: dict, tok: SentencePieceTokenizer) -> Seq2SeqGRU:
    m=config["model"]
    return Seq2SeqGRU(tok.vocab_size,m["embedding_dim"],m["hidden_size"],m["num_layers"],
                      m["dropout"],m["attention_dim"],m["use_attention"],tok.pad_id,tok.bos_id,tok.eos_id)


def _loader(path, tok, config, shuffle, limit=None):
    data=config["data"]; training=config["training"]
    return DataLoader(JsonlHeadlineDataset(path,limit),batch_size=training["batch_size"],shuffle=shuffle,
        num_workers=training.get("num_workers",0),collate_fn=Seq2SeqCollator(tok,data["max_source_length"],data["max_target_length"]))


def _move(batch, device):
    return {k:(v.to(device) if torch.is_tensor(v) else v) for k,v in batch.items()}


@torch.no_grad()
def validate(model, loader, criterion, tok, device, generation, max_generate=None):
    model.eval(); loss_sum=tokens=0; predictions=[]; references=[]
    for batch in loader:
        batch=_move(batch,device); logits,_=model(batch["source_ids"],batch["source_lengths"],batch["source_mask"],batch["decoder_input_ids"],1.0)
        labels=batch["labels"]; valid=labels.ne(tok.pad_id).sum().item()
        loss=criterion(logits.reshape(-1,logits.size(-1)),labels.reshape(-1)); loss_sum+=loss.item()*valid; tokens+=valid
        if max_generate is None or len(predictions)<max_generate:
            out=model.generate(batch["source_ids"],batch["source_lengths"],batch["source_mask"],generation["max_new_tokens"],generation.get("beam_size",1))
            take=len(out.sequences) if max_generate is None else min(len(out.sequences),max_generate-len(predictions))
            predictions.extend(tok.decode(x.tolist()) for x in out.sequences[:take]); references.extend(batch["references"][:take])
    return loss_sum/max(tokens,1),rouge_scores(predictions,references)


def train(config_path: Path, train_path: Path, validation_path: Path, tokenizer_path: Path,
          output_dir: Path, resume: Path|None=None, max_train_samples=None, max_val_samples=None):
    config=load_config(config_path); seed_everything(config["seed"])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); tok=SentencePieceTokenizer(tokenizer_path)
    model=build_model(config,tok).to(device); criterion=nn.CrossEntropyLoss(ignore_index=tok.pad_id)
    optimizer=torch.optim.Adam(model.parameters(),lr=config["training"]["learning_rate"])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",patience=2,factor=.5)
    amp_enabled=device.type=="cuda" and config["training"].get("amp",True)
    scaler=torch.amp.GradScaler("cuda",enabled=amp_enabled)
    train_loader=_loader(train_path,tok,config,True,max_train_samples); val_loader=_loader(validation_path,tok,config,False,max_val_samples)
    start=0; best=-1.0; bad=0; history=[]
    if resume:
        state=restore_checkpoint(resume,model,optimizer,scheduler,scaler,device)
        if state["tokenizer_sha256"]!=tok.checksum(): raise ValueError("Tokenizer checksum mismatch")
        start=state["epoch"]+1; best=state["best_metric"]; bad=state["bad_epochs"]; history=state["history"]
    output_dir.mkdir(parents=True,exist_ok=True); shutil.copy2(config_path,output_dir/"config.yaml")
    dataset_version={"train_sha256":file_sha256(train_path),"validation_sha256":file_sha256(validation_path)}
    started=time.perf_counter(); accumulation=config["training"].get("gradient_accumulation_steps",1)
    for epoch in range(start,config["training"]["max_epochs"]):
        model.train(); optimizer.zero_grad(set_to_none=True); total=tokens=0
        for step,batch in enumerate(tqdm(train_loader,desc=f"epoch {epoch+1}"),1):
            batch=_move(batch,device)
            with torch.amp.autocast(device_type=device.type,enabled=amp_enabled):
                logits,_=model(batch["source_ids"],batch["source_lengths"],batch["source_mask"],batch["decoder_input_ids"],config["training"]["teacher_forcing_ratio"])
                valid=batch["labels"].ne(tok.pad_id).sum(); loss=criterion(logits.reshape(-1,logits.size(-1)),batch["labels"].reshape(-1))
            if not torch.isfinite(loss): raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            scaler.scale(loss/accumulation).backward(); total+=loss.item()*valid.item(); tokens+=valid.item()
            if step%accumulation==0 or step==len(train_loader):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),config["training"]["gradient_clip"])
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        val_loss,scores=validate(model,val_loader,criterion,tok,device,config["generation"],config["training"].get("validation_generation_samples"))
        metric=scores["rougeL"]; scheduler.step(metric); improved=metric>best
        best=max(best,metric); bad=0 if improved else bad+1
        record={"epoch":epoch,"train_loss":total/max(tokens,1),"validation_loss":val_loss,**scores,
                "learning_rate":optimizer.param_groups[0]["lr"],"elapsed_seconds":time.perf_counter()-started}
        history.append(record); (output_dir/"training_history.json").write_text(json.dumps(history,indent=2)+"\n",encoding="utf-8")
        (output_dir/"validation_metrics.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
        _write_training_curves(history,output_dir)
        kwargs=dict(model=model,optimizer=optimizer,scheduler=scheduler,scaler=scaler,epoch=epoch,best_metric=best,
                    bad_epochs=bad,history=history,config=config,tokenizer_sha256=tok.checksum(),dataset_version=dataset_version)
        save_checkpoint(output_dir/"last.pt",**kwargs)
        if improved: save_checkpoint(output_dir/"best.pt",**kwargs)
        if bad>=config["training"]["early_stopping_patience"]: break
    info={"parameters":model.parameter_count(),"device":str(device),"training_seconds":time.perf_counter()-started,
          "trained_epochs":len(history)-start,"best_validation_rougeL":best}
    (output_dir/"model_info.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    return info


def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",type=Path,required=True);p.add_argument("--train",type=Path,required=True);p.add_argument("--validation",type=Path,required=True);p.add_argument("--tokenizer",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--resume",type=Path);p.add_argument("--max-train-samples",type=int);p.add_argument("--max-val-samples",type=int)
    a=p.parse_args(); print(json.dumps(train(a.config,a.train,a.validation,a.tokenizer,a.output_dir,a.resume,a.max_train_samples,a.max_val_samples),indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
