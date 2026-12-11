from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import JsonlHeadlineDataset, Seq2SeqCollator
from .metrics import lead_one, rouge_scores
from .tokenizer import SentencePieceTokenizer
from .train import build_model
from .utils import load_config, restore_checkpoint


def evaluate(config_path:Path,checkpoint:Path,tokenizer_path:Path,data_path:Path,output_dir:Path,
             num_beams:int=1,max_samples:int|None=None)->dict:
    config=load_config(config_path);tok=SentencePieceTokenizer(tokenizer_path);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=build_model(config,tok).to(device);state=restore_checkpoint(checkpoint,model,map_location=device)
    if state["tokenizer_sha256"]!=tok.checksum():raise ValueError("Tokenizer checksum mismatch")
    model.eval();collate=Seq2SeqCollator(tok,config["data"]["max_source_length"],config["data"]["max_target_length"])
    loader=DataLoader(JsonlHeadlineDataset(data_path,max_samples),batch_size=config["training"]["batch_size"],shuffle=False,collate_fn=collate)
    predictions=[];references=[];lead=[];rows=[];times=[];warmed_up=False;heatmap=None
    with torch.inference_mode():
        for batch in loader:
            src=batch["source_ids"].to(device);lengths=batch["source_lengths"].to(device);mask=batch["source_mask"].to(device)
            if not warmed_up:
                model.generate(src,lengths,mask,config["generation"]["max_new_tokens"],num_beams,config["generation"].get("length_penalty",1.0))
                if device.type=="cuda":torch.cuda.synchronize()
                warmed_up=True
            if device.type=="cuda":torch.cuda.synchronize()
            start=time.perf_counter();out=model.generate(src,lengths,mask,config["generation"]["max_new_tokens"],num_beams,config["generation"].get("length_penalty",1.0))
            if device.type=="cuda":torch.cuda.synchronize()
            per=(time.perf_counter()-start)*1000/len(batch["ids"])
            for i,identity in enumerate(batch["ids"]):
                pred=tok.decode(out.sequences[i].tolist());ref=batch["references"][i]
                predictions.append(pred);references.append(ref);times.append(per)
                rows.append({"id":identity,"reference":ref,"prediction":pred,"source":batch["sources"][i],"inference_time_ms":per})
            if heatmap is None and out.attention is not None:
                heatmap=(out.attention[0].detach().cpu(),src[0].detach().cpu(),out.sequences[0].detach().cpu())
    # Lead-1 is read separately to keep generation batches compact.
    dataset=JsonlHeadlineDataset(data_path,max_samples);lead=[lead_one(dataset[i]["text"]) for i in range(len(dataset))]
    metrics={**rouge_scores(predictions,references),"lead1":rouge_scores(lead,references),
             "parameters":model.parameter_count(),"inference_time_ms_mean":statistics.mean(times),
             "generated_words_mean":statistics.mean(len(x.split()) for x in predictions),
             "records":len(predictions),"num_beams":num_beams,"batch_size":config["training"]["batch_size"],
             "device":str(device),"hardware":(torch.cuda.get_device_name(device) if device.type=="cuda" else platform.processor())}
    output_dir.mkdir(parents=True,exist_ok=True)
    with (output_dir/"predictions.jsonl").open("w",encoding="utf-8") as h:
        for row in rows:h.write(json.dumps(row,ensure_ascii=False)+"\n")
    (output_dir/"test_metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if heatmap is not None:
        import matplotlib.pyplot as plt
        attention,source_ids,generated_ids=heatmap
        source_count=int(source_ids.ne(tok.pad_id).sum())
        target_count=min(attention.size(0),int(generated_ids.ne(tok.pad_id).sum()))
        matrix=attention[:target_count,:source_count].numpy()
        source_pieces=[tok.processor.id_to_piece(int(i)) for i in source_ids[:source_count]]
        target_pieces=[tok.processor.id_to_piece(int(i)) for i in generated_ids[:target_count]]
        figure_width=max(8,min(24,source_count*.18));figure_height=max(4,min(14,target_count*.35))
        fig,ax=plt.subplots(figsize=(figure_width,figure_height));ax.imshow(matrix,aspect="auto",cmap="viridis")
        ax.set_xticks(range(source_count),source_pieces,rotation=90,fontsize=6);ax.set_yticks(range(target_count),target_pieces,fontsize=7)
        ax.set_xlabel("Source pieces");ax.set_ylabel("Generated pieces");fig.tight_layout()
        figures=output_dir/"figures";figures.mkdir(exist_ok=True);fig.savefig(figures/"attention_heatmap.png",dpi=150);plt.close(fig)
    return metrics


def main():
    p=argparse.ArgumentParser();p.add_argument("--config",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--tokenizer",type=Path,required=True);p.add_argument("--data",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--num-beams",type=int,default=1);p.add_argument("--max-samples",type=int)
    a=p.parse_args();print(json.dumps(evaluate(a.config,a.checkpoint,a.tokenizer,a.data,a.output_dir,a.num_beams,a.max_samples),indent=2));return 0
if __name__=="__main__":raise SystemExit(main())
