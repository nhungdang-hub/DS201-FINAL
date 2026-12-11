from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from models.seq2seq_gru.attention import BahdanauAttention
from models.seq2seq_gru.dataset import JsonlHeadlineDataset, Seq2SeqCollator
from models.seq2seq_gru.inference import HeadlineGenerator
from models.seq2seq_gru.model import Seq2SeqGRU
from models.seq2seq_gru.scale_dataset import _sample, _source_quotas
from models.seq2seq_gru.tokenizer import SentencePieceTokenizer, train_tokenizer
from models.seq2seq_gru.utils import restore_checkpoint, save_checkpoint, seed_everything


@pytest.fixture(scope="session")
def assets(tmp_path_factory):
    root=tmp_path_factory.mktemp("tv1");data=root/"train.jsonl"
    rows=[{"id":f"id{i}","text":f"Nội dung bài báo số {i} nói về giáo dục và công nghệ Việt Nam.","summary":f"Tiêu đề bài báo {i}","source":"test"} for i in range(8)]
    data.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
    model=train_tokenizer(data,root/"tokenizer",64)
    return root,data,SentencePieceTokenizer(model),rows


def test_tokenizer_specials_and_roundtrip(assets):
    _,_,tok,rows=assets;assert (tok.pad_id,tok.unk_id,tok.bos_id,tok.eos_id)==(0,1,2,3)
    text=rows[0]["text"];assert tok.decode(tok.encode(text,add_bos=True,add_eos=True))==text


def test_dataset_collation_and_shift(assets):
    _,path,tok,rows=assets;ds=JsonlHeadlineDataset(path);batch=Seq2SeqCollator(tok,12,8)([ds[0],ds[1],ds[2]])
    assert batch["source_ids"].shape[0]==3 and batch["source_mask"].dtype==torch.bool
    assert torch.equal(batch["source_mask"],batch["source_ids"].ne(tok.pad_id))
    assert torch.all(batch["decoder_input_ids"][:,0].eq(tok.bos_id));assert any(tok.eos_id in x.tolist() for x in batch["labels"])
    assert [ds[i]["id"] for i in range(3)]==[r["id"] for r in rows[:3]]


def test_attention_mask_and_sum():
    att=BahdanauAttention(8,6);enc=torch.randn(2,5,8);q=torch.randn(2,8);mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,0]],dtype=torch.bool)
    context,w=att(q,enc,mask);assert context.shape==(2,8) and w.shape==(2,5)
    assert torch.all(w[~mask]==0);assert torch.allclose(w.sum(-1),torch.ones(2),atol=1e-6)


@pytest.mark.parametrize("attention",[False,True])
def test_forward_loss_gradient_and_generation(assets,attention):
    _,path,tok,_=assets;batch=Seq2SeqCollator(tok,20,10)([JsonlHeadlineDataset(path)[0],JsonlHeadlineDataset(path)[1]])
    model=Seq2SeqGRU(tok.vocab_size,16,24,1,.0,12,attention,tok.pad_id,tok.bos_id,tok.eos_id)
    logits,weights=model(batch["source_ids"],batch["source_lengths"],batch["source_mask"],batch["decoder_input_ids"])
    assert logits.shape[:2]==batch["labels"].shape and logits.shape[-1]==tok.vocab_size
    if attention: assert weights.shape[:2]==batch["labels"].shape
    loss=nn.CrossEntropyLoss(ignore_index=tok.pad_id)(logits.flatten(0,1),batch["labels"].flatten());loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    greedy=model.generate(batch["source_ids"],batch["source_lengths"],batch["source_mask"],5,1).sequences
    beam1=model.generate(batch["source_ids"],batch["source_lengths"],batch["source_mask"],5,1).sequences
    assert torch.equal(greedy,beam1);beam=model.generate(batch["source_ids"][:1],batch["source_lengths"][:1],batch["source_mask"][:1],5,3).sequences
    assert beam.shape[0]==1


def test_checkpoint_roundtrip(assets,tmp_path):
    _,_,tok,_=assets;seed_everything(42);model=Seq2SeqGRU(tok.vocab_size,8,12,1,0,8,False);opt=torch.optim.Adam(model.parameters())
    path=tmp_path/"last.pt";save_checkpoint(path,model=model,optimizer=opt,scheduler=None,scaler=None,epoch=2,best_metric=.3,bad_epochs=1,history=[{"epoch":2}],config={},tokenizer_sha256=tok.checksum(),dataset_version={"v":"test"})
    clone=Seq2SeqGRU(tok.vocab_size,8,12,1,0,8,False);state=restore_checkpoint(path,clone,opt)
    assert state["epoch"]==2 and state["bad_epochs"]==1
    assert all(torch.equal(a,b) for a,b in zip(model.state_dict().values(),clone.state_dict().values()))


def test_file_inference_preserves_ids(tmp_path):
    input_path=tmp_path/"input.jsonl";output_path=tmp_path/"predictions.jsonl"
    input_path.write_text(json.dumps({"id":"article-1","text":"Nội dung thử nghiệm"},ensure_ascii=False)+"\n",encoding="utf-8")
    service=HeadlineGenerator.__new__(HeadlineGenerator)
    service.generate_headline=lambda text,max_new_tokens=63,num_beams=1: f"title:{text}"
    rows=service.generate_file(input_path,output_path,num_beams=3)
    assert rows==[{"id":"article-1","prediction":"title:Nội dung thử nghiệm"}]
    assert json.loads(output_path.read_text(encoding="utf-8"))["id"]=="article-1"


def test_scaled_sampling_is_exact_stratified_and_deterministic():
    rows=[{"id":f"a-{i}","source":"a"} for i in range(7)]+[
        {"id":f"b-{i}","source":"b"} for i in range(3)]
    assert _source_quotas(rows,5)=={"a":4,"b":1}
    first,stats=_sample(rows,5,"train",42);second,_=_sample(rows,5,"train",42)
    assert [row["id"] for row in first]==[row["id"] for row in second]
    assert len(first)==5 and stats["source_counts"]=={"a":4,"b":1}
