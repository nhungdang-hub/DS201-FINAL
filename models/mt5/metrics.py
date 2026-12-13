"""TV1-compatible Unicode tokenizer and macro-average ROUGE F1."""
import re
from collections import Counter

class UnicodeTokenizer:
    def tokenize(self, text):
        return re.findall(r'\w+|[^\w\s]', text.casefold(), flags=re.UNICODE)


def _f(overlap, n, m):
    return 2*overlap/(n+m) if n and m else 0.0


def _lcs(a,b):
    row=[0]*(len(b)+1)
    for x in a:
        prev=0
        for j,y in enumerate(b,1):
            old=row[j]; row[j]=prev+1 if x==y else max(row[j],row[j-1]); prev=old
    return row[-1]


def rouge_scores(predictions, references):
    p,r=list(predictions),list(references)
    if len(p)!=len(r) or not p: raise ValueError('Expected nonempty aligned pairs')
    tok=UnicodeTokenizer(); totals=dict(rouge1=0.,rouge2=0.,rougeL=0.)
    for pred,ref in zip(p,r):
        a,b=tok.tokenize(pred),tok.tokenize(ref)
        for n in (1,2):
            x=Counter(zip(*(a[i:] for i in range(n)))); y=Counter(zip(*(b[i:] for i in range(n))))
            totals[f'rouge{n}']+=_f(sum((x&y).values()),sum(x.values()),sum(y.values()))
        totals['rougeL']+=_f(_lcs(a,b),len(a),len(b))
    return {k:v/len(p) for k,v in totals.items()}
