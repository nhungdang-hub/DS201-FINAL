"""Offline plumbing tests and optional official randomly initialized tiny mT5 test."""
import copy, random
from types import SimpleNamespace
from pathlib import Path
import pytest
import torch
from torch import nn
from models.mt5.tokenizer import Collator,shift_labels
from models.mt5.metrics import rouge_scores,UnicodeTokenizer
from models.mt5.train import train_epoch,make_scheduler,make_optimizer,save_state,restore_state,fit
from models.mt5.utils import load_config,seed_everything,subset,precision_for


class FakeTokenizer:
    """Test double, NOT SentencePiece or pretrained mT5."""
    def __call__(self,texts=None,*,text_target=None,max_length,padding,truncation,return_tensors,add_special_tokens):
        seqs=[[3+ord(c)%20 for c in text][:max_length-1]+[1] for text in (texts if texts is not None else text_target)]
        n=max(map(len,seqs));ids=torch.tensor([s+[0]*(n-len(s)) for s in seqs]);return {'input_ids':ids,'attention_mask':ids.ne(0).long()}
    def batch_decode(self,ids,skip_special_tokens=True):return [' '.join(str(int(x)) for x in row if x>2) for row in ids]


class TinyDouble(nn.Module):
    """Local test double: verifies loop mechanics only, not mT5 architecture."""
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(24,8);self.head=nn.Linear(8,24)
    def forward(self,input_ids,attention_mask,labels,use_cache=False):
        x=self.emb(input_ids);ctx=(x*attention_mask.unsqueeze(-1)).sum(1)/attention_mask.sum(1,keepdim=True);logits=self.head(ctx[:,None,:]+self.emb(shift_labels(labels)))
        return SimpleNamespace(loss=nn.functional.cross_entropy(logits.flatten(0,1),labels.flatten(),ignore_index=-100),logits=logits)
    def generate(self,input_ids,attention_mask,max_new_tokens,num_beams,do_sample,length_penalty):
        ctx=(self.emb(input_ids)*attention_mask.unsqueeze(-1)).sum(1)/attention_mask.sum(1,keepdim=True)
        return self.head(ctx).argmax(-1)[:,None]


@pytest.fixture
def rows():return [dict(id=str(i),text=t,summary=s,source='dantri') for i,(t,s) in enumerate([('Hà Nội','A'),('Báo mới dài','Tiêu đề'),('C','C'),('Dài hơn','Tin')])]


def test_collation_leakage_and_shift(rows):
    collate=Collator(FakeTokenizer(),8,5);b=collate(rows[:2]);changed=copy.deepcopy(rows[:2]);changed[0].update(summary='other',source='vnexpress',id='new');c=collate(changed)
    assert torch.equal(b['input_ids'],c['input_ids']) and torch.equal(b['attention_mask'],c['attention_mask'])
    assert b['input_ids'].shape==(2,8) and b['labels'].shape==(2,5)
    assert torch.equal(b['attention_mask'],b['input_ids'].ne(0).long())
    assert b['labels'][0].tolist()[-3:]==[-100]*3
    assert b['labels'][0,1]==1 and b['labels'][1,-1]==1
    shifted=shift_labels(b['labels']);assert shifted[:,0].eq(0).all() and not shifted.eq(-100).any()
    assert shifted[0].tolist()==[0,b['labels'][0,0].item(),1,0,0]


def test_unicode_rouge():
    assert UnicodeTokenizer().tokenize('HÀ Nội!')==['hà','nội','!']
    assert rouge_scores(['Hà Nội'],['Hà Nội'])==dict(rouge1=1.,rouge2=1.,rougeL=1.)
    assert rouge_scores(['ha noi'],['hà nội'])['rougeL']==0
    assert rouge_scores(['a b'],['a c'])==dict(rouge1=.5,rouge2=0.,rougeL=.5)
    with pytest.raises(ValueError):rouge_scores(['a'],[])


def test_rouge_parity_library():
    scorer=pytest.importorskip('rouge_score.rouge_scorer').RougeScorer(['rouge1','rouge2','rougeL'],use_stemmer=False,tokenizer=UnicodeTokenizer())
    for a,b in [('Hà Nội, Việt Nam','Hà Nội!'),('','a'),('a a b','b a a'),('a','a')]:
        assert rouge_scores([a],[b])==pytest.approx({k:v.fmeasure for k,v in scorer.score(b,a).items()})


def test_token_weighted_accumulation(rows):
    seed_everything(42);m=TinyDouble();other=copy.deepcopy(m);collate=Collator(FakeTokenizer());b1=collate(rows[:1]);b2=collate(rows[1:3]);full=collate(rows[:3]);dev=torch.device('cpu')
    opt=torch.optim.SGD(m.parameters(),lr=.1);opt2=torch.optim.SGD(other.parameters(),lr=.1)
    sch=make_scheduler(opt,1,0);sch2=make_scheduler(opt2,1,0)
    a=train_epoch(m,[b1,b2],opt,sch,torch.amp.GradScaler('cuda',enabled=False),dev,'fp32',4,100.)
    b=train_epoch(other,[full],opt2,sch2,torch.amp.GradScaler('cuda',enabled=False),dev,'fp32',1,100.)
    assert a['optimizer_updates']==1 and a['train_loss']==pytest.approx(b['train_loss'],rel=1e-6)
    for x,y in zip(m.parameters(),other.parameters()):assert torch.allclose(x,y,atol=1e-6)


def test_checkpoint_rng_optimizer_scheduler(rows,tmp_path):
    seed_everything(42);m=TinyDouble();t=dict(weight_decay=.01,learning_rate=.01);o=make_optimizer(m,t);s=make_scheduler(o,4,0);sc=torch.amp.GradScaler('cuda',enabled=False);b=Collator(FakeTokenizer())(rows)
    train_epoch(m,[b],o,s,sc,torch.device('cpu'),'fp32',1,1.)
    save_state(tmp_path/'last.pt',m,o,s,sc,{'epoch':1},t);expected=(random.random(),torch.rand(3));m2=TinyDouble();o2=make_optimizer(m2,t);s2=make_scheduler(o2,4,0)
    assert restore_state(tmp_path/'last.pt',m2,o2,s2,sc,t)=={'epoch':1}
    assert random.random()==expected[0] and torch.equal(torch.rand(3),expected[1]);assert s.state_dict()==s2.state_dict();assert o2.state
    for x,y in zip(m.parameters(),m2.parameters()):assert torch.equal(x,y)
    for mm,oo,ss in [(m,o,s),(m2,o2,s2)]:train_epoch(mm,[b],oo,ss,sc,torch.device('cpu'),'fp32',1,1.)
    for x,y in zip(m.parameters(),m2.parameters()):assert torch.equal(x,y)
    with pytest.raises(ValueError):restore_state(tmp_path/'last.pt',m2,o2,s2,sc,{**t,'learning_rate':.02})


def test_fit_artifacts_and_epoch_resume(rows,tmp_path,monkeypatch):
    from models.mt5 import train as mod
    c=load_config(Path(__file__).resolve().parents[2]/'configs/mt5/smoke.yaml');c['training'].update(max_epochs=2,batch_size=2,eval_batch_size=2,device='cpu',precision='fp32');seed_everything(42);m=TinyDouble();tok=FakeTokenizer()
    original=mod.curves
    def stop_after_saved(history,root):
        original(history,root)
        if len(history)==1:raise InterruptedError('simulated interruption after checkpoint')
    monkeypatch.setattr(mod,'curves',stop_after_saved)
    with pytest.raises(InterruptedError):fit(m,tok,rows,rows,c,tmp_path)
    monkeypatch.setattr(mod,'curves',original)
    final=fit(TinyDouble(),tok,rows,rows,c,tmp_path,resume=True)
    assert final['epoch']==2 and final['global_step']==2 and len(final['history'])==2
    for name in ('best.pt','last.pt','history.json','loss_curve.png','rouge_curve.png','run.json'):assert (tmp_path/name).is_file()
    seed_everything(42);uninterrupted=fit(TinyDouble(),tok,rows,rows,c,tmp_path/'control')
    for a,b in zip(final['history'],uninterrupted['history']):assert a['train_loss']==b['train_loss'] and a['rougeL']==b['rougeL']


def test_subset_config_precision(rows):
    assert subset(rows,2,42)==subset(rows,2,42);assert len(rows)==4
    with pytest.raises(ValueError):subset(rows,5,42)
    assert precision_for('auto',torch.device('cpu'))=='fp32'
    with pytest.raises(ValueError):precision_for('fp16',torch.device('cpu'))
    c=load_config(Path(__file__).resolve().parents[2]/'configs/mt5/baseline.yaml');assert c['training']['batch_size']*c['training']['gradient_accumulation_steps']==16


def test_official_tiny_mt5(rows):
    hf=pytest.importorskip('transformers');from models.mt5.model import inspect_batch
    m=hf.MT5ForConditionalGeneration(hf.MT5Config(vocab_size=24,d_model=16,d_kv=4,d_ff=32,num_layers=1,num_decoder_layers=1,num_heads=2,pad_token_id=0,eos_token_id=1,decoder_start_token_id=0,tie_word_embeddings=False))
    b=Collator(FakeTokenizer(),8,5)(rows[:2]);report=inspect_batch(m,b,torch.device('cpu'))
    assert report['logits']==[2,5,24] and report['encoder']==[2,8,16]
    for beams in (1,3,5):assert m.generate(input_ids=b['input_ids'],attention_mask=b['attention_mask'],max_new_tokens=3,num_beams=beams).shape[0]==2


def test_nonfinite_loss_stops(rows):
    class Bad(TinyDouble):
        def forward(self,**kw):return SimpleNamespace(loss=torch.tensor(float('nan'),requires_grad=True))
    m=Bad();o=torch.optim.SGD(m.parameters(),lr=.1);s=make_scheduler(o,1,0)
    with pytest.raises(FloatingPointError):train_epoch(m,[Collator(FakeTokenizer())(rows)],o,s,torch.amp.GradScaler('cuda',enabled=False),torch.device('cpu'),'fp32',1,1.)


def test_inference_batch_timing(rows):
    from models.mt5.inference import HeadlineGenerator
    gen=HeadlineGenerator.__new__(HeadlineGenerator);gen.model=TinyDouble().eval();gen.tok=FakeTokenizer();gen.collator=Collator(gen.tok);gen.device=torch.device('cpu');gen.mode='fp32';gen.warmed=set();gen.config={'generation':dict(max_new_tokens=4,num_beams=1,length_penalty=1.)}
    for beam in (1,3,5):
        out,ms=gen.generate([r['text'] for r in rows],beam);assert len(out)==4 and ms>=0
    assert gen.warmed=={1,3,5}
