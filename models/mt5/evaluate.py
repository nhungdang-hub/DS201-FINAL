"""Validation by default; test requires explicit final evaluation acknowledgement."""
import argparse,json,statistics
from pathlib import Path
from .inference import HeadlineGenerator
from .metrics import rouge_scores
from .utils import write_json,environment,subset


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--split',choices=['validation','test'],default='validation');p.add_argument('--final-test',action='store_true');p.add_argument('--batch-size',type=int,default=1);p.add_argument('--num-beams',type=int,choices=[1,3,5],default=1);p.add_argument('--max-samples',type=int);a=p.parse_args()
    if a.split=='test' and (not a.final_test or a.max_samples is not None):p.error('Test only after freezing settings, using all test records')
    if a.batch_size<1:p.error('positive batch size required')
    from .data import load_data
    gen=HeadlineGenerator(a.checkpoint);rows=subset(load_data()[a.split],a.max_samples,gen.config['seed']);root=Path(a.output_dir);root.mkdir(parents=True,exist_ok=True)
    predictions=[];references=[];times=[]
    with (root/'predictions.jsonl').open('w',encoding='utf-8') as f:
        for i in range(0,len(rows),a.batch_size):
            batch=[rows[j] for j in range(i,min(i+a.batch_size,len(rows)))];pred,ms=gen.generate([r['text'] for r in batch],a.num_beams)
            for r,s in zip(batch,pred):
                predictions.append(s);references.append(r['summary']);times.append(ms)
                f.write(json.dumps(dict(id=r['id'],reference=r['summary'],prediction=s,source=r['source'],inference_time_ms=ms),ensure_ascii=False)+'\n')
    report=dict(**rouge_scores(predictions,references),split=a.split,records=len(rows),num_beams=a.num_beams,batch_size=a.batch_size,device=str(gen.device),precision=gen.mode,environment=environment(),inference_time_ms_mean=statistics.mean(times),timing='one untimed warmup; synchronized model.generate only; batch latency divided by batch size; excludes tokenization, transfer and decoding')
    write_json(report,root/'metrics.json');print(report)

if __name__=='__main__':main()
