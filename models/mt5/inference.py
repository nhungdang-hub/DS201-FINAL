"""Load checkpoint once; batch generation without labels or metadata."""
import argparse,json,time
from pathlib import Path
import torch
from .tokenizer import load_tokenizer,Collator
from .model import load_model,verify
from .utils import device_for,precision_for,autocast


class HeadlineGenerator:
    def __init__(self,checkpoint,device='auto',precision='auto'):
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        self.config=ck['config'];m=self.config['model'];d=self.config['data']
        self.tok=load_tokenizer(m['id'],m['revision']);self.model=load_model(m['id'],m['revision']);verify(self.model,self.tok)
        self.model.load_state_dict(ck['model']);del ck
        self.device=device_for(device);self.mode=precision_for(precision,self.device);self.model.to(self.device).eval()
        self.collator=Collator(self.tok,d['max_source_length'],d['max_target_length'])
        self.warmed=set()

    @torch.inference_mode()
    def generate(self,texts,num_beams=None):
        from .train import generation_kwargs
        if not texts:raise ValueError('Empty input')
        g=dict(self.config['generation'])
        if num_beams is not None:g['num_beams']=num_beams
        if g['num_beams'] not in (1,3,5):raise ValueError('Beams must be 1, 3, or 5')
        inputs={k:v.to(self.device) for k,v in self.collator.sources(texts).items()}
        def sync():
            if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        def run():
            with autocast(self.mode,self.device):return self.model.generate(**inputs,**generation_kwargs(g))
        if g['num_beams'] not in self.warmed:run();sync();self.warmed.add(g['num_beams'])
        sync();start=time.perf_counter();ids=run();sync();ms=(time.perf_counter()-start)*1000/len(texts)
        return self.tok.batch_decode(ids.cpu(),skip_special_tokens=True),ms


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--input',required=True,help='JSONL: id,text; optional source');p.add_argument('--output',required=True);p.add_argument('--batch-size',type=int,default=1);p.add_argument('--num-beams',type=int,choices=[1,3,5],default=1);a=p.parse_args()
    if a.batch_size<1:p.error('positive batch size required')
    generator=HeadlineGenerator(a.checkpoint);rows=[json.loads(x) for x in Path(a.input).read_text(encoding='utf-8').splitlines() if x.strip()];out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf-8') as f:
        for i in range(0,len(rows),a.batch_size):
            batch=rows[i:i+a.batch_size];pred,ms=generator.generate([r['text'] for r in batch],a.num_beams)
            for r,s in zip(batch,pred):f.write(json.dumps(dict(id=r['id'],reference=r.get('summary'),prediction=s,source=r.get('source'),inference_time_ms=ms),ensure_ascii=False)+'\n')

if __name__=='__main__':main()
