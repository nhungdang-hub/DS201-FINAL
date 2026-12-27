"""Reusable, deterministic, reference-free input selection for DS201.

TokenBudget callbacks MUST use the model's exact input formatting and tokenizer:
count(text) includes task prefix/special tokens, without truncation or padding.
encode_content/decode_content are raw article-only IDs (no prefix/special tokens).
IS0 returns the original article (the native model truncates it). For IS1–IS4,
short articles are returned byte-for-byte; long articles fit the verified budget.
No model weights, dataset references, or target titles are used.
"""
from dataclasses import dataclass
from typing import Callable, Sequence
import re
import numpy as np

VERSION = "ds201-is-v1.0"
METHODS = {
    "IS0": ("baseline", {}),
    "IS1a": ("head_tail", {"head_ratio": .5}),
    "IS1b": ("head_tail", {"head_ratio": .7}),
    "IS2": ("tfidf", {}),
    "IS3": ("textrank", {}),
    "IS4a": ("lead_salience", {"lead_ratio": .25}),
    "IS4b": ("lead_salience", {"lead_ratio": .5}),
}

@dataclass(frozen=True)
class TokenBudget:
    count: Callable[[str], int]
    encode_content: Callable[[str], Sequence[int]]
    decode_content: Callable[[Sequence[int]], str]

def hf_budget(tokenizer, format_input=lambda s: s, add_special_tokens=True):
    """For mT5/ViT5: pass EXACT inference format_input/prefix and special-token policy.
    This adapter assumes native truncation is disabled for counting.
    """
    return TokenBudget(
        count=lambda text: len(tokenizer(format_input(text), add_special_tokens=add_special_tokens,
                                        truncation=False, padding=False)["input_ids"]),
        encode_content=lambda text: tokenizer.encode(text, add_special_tokens=False, truncation=False),
        decode_content=lambda ids: tokenizer.decode(list(ids), skip_special_tokens=False,
                                                     clean_up_tokenization_spaces=False),
    )

def split_sentences(text):
    """Deterministic lightweight VI sentence splitter; not a linguistic gold segmenter.
    Protect common abbreviations, decimal punctuation, and preserve order.
    """
    # Split paragraph boundaries and terminal punctuation followed by whitespace.
    # Do not split immediately after an abbreviation (e.g. TP., TS., PGS.).
    parts = re.split(r'(?:\r?\n)+|(?<=[.!?…])\s+', text.strip())
    out = []
    abbreviations = {'tp.', 'ts.', 'ths.', 'pgs.', 'gs.', 'bs.', 'mr.', 'ms.', 'dr.', 'st.'}
    pending = ""
    for part in parts:
        if not part.strip():
            continue
        pending = (pending + " " + part.strip()).strip()
        last = pending.split()[-1].lower()
        if last in abbreviations or re.fullmatch(r'[A-Za-zÀ-ỹ]\.', last):
            continue
        out.append(pending)
        pending = ""
    if pending: out.append(pending)
    return out

def _rank(sentences, method):
    if not sentences: return []
    if len(sentences)==1: return [0]
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    try:
        # Fit only within this article, never across validation/test or on targets.
        mat = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b", sublinear_tf=True).fit_transform(sentences)
    except ValueError:  # empty vocabulary, e.g. punctuation-only article
        return list(range(len(sentences)))
    if method == "tfidf":
        # Centrality against document centroid (L2-normalized sentence vectors).
        center = np.asarray(mat.mean(axis=0))
        score = np.asarray(mat @ center.T).ravel()
    elif method == "textrank":
        sim = cosine_similarity(mat)
        np.fill_diagonal(sim, 0.0)
        n = len(sentences)
        deg = sim.sum(axis=1, keepdims=True)
        trans = np.divide(sim, deg, out=np.full_like(sim, 1.0/n), where=deg>0)
        score = np.full(n,1.0/n)
        for _ in range(100):
            nxt = .15/n + .85 * (trans.T @ score)
            if np.abs(nxt-score).sum()<1e-10:
                score=nxt;break
            score=nxt
    else:
        raise ValueError(method)
    return sorted(range(len(sentences)), key=lambda i:(-float(score[i]), i))

def _clip(text, budget, max_tokens):
    """Find a token-prefix that fits after decode/re-encode. Never return over budget."""
    ids = list(budget.encode_content(text))
    # Decrement rather than assuming tokenizer round-trip is exact/monotonic.
    n = min(len(ids), max_tokens)
    while n>0:
        s = budget.decode_content(ids[:n])
        if budget.count(s)<=max_tokens and s.strip(): return s
        n-=1
    return ""

def _head_tail(text,budget,limit,ratio):
    if not 0 < ratio < 1: raise ValueError("head_ratio must be in (0,1)")
    ids=list(budget.encode_content(text))
    capacity=min(len(ids), max(0,limit-budget.count("")))
    # Encode/decode of two spans can change segment boundaries. Recount exact input.
    for n in range(capacity,0,-1):
        h=max(1,int(n*ratio)); t=n-h
        candidate=budget.decode_content(ids[:h])
        if t: candidate += " " + budget.decode_content(ids[-t:])
        if candidate.strip() and budget.count(candidate)<=limit:
            return candidate
    return _clip(text,budget,limit)

def _compose(entries):
    return " ".join(s for _,s in sorted(entries.items()) if s)

def _ranked_selection(sentences,budget,limit,rank_method,lead_ratio=None):
    if not sentences: return "",[]
    selected={}
    start=0
    if lead_ratio is not None:
        if not 0<lead_ratio<1: raise ValueError("lead_ratio must be in (0,1)")
        reserve=budget.count("")+int(max(0,limit-budget.count(""))*lead_ratio)
        for i,s in enumerate(sentences):
            proposed={**selected,i:s}
            if budget.count(_compose(proposed))<=reserve:
                selected=proposed;start=i+1
            else:
                # Guarantee lead representation for a very long first sentence.
                if not selected:
                    clip=_clip(s,budget,reserve)
                    if clip: selected[i]=clip;start=i+1
                break
    rest=sentences[start:]
    order=[start+i for i in _rank(rest,rank_method)]
    for i in order:
        proposed={**selected,i:sentences[i]}
        if budget.count(_compose(proposed))<=limit:
            selected=proposed
    # If no whole sentence could fit, use a prefix of highest-ranked sentence.
    if not selected and order:
        clip=_clip(sentences[order[0]],budget,limit)
        if clip: selected[order[0]]=clip
    # If the lead was the only chosen part and no full sentence could fit,
    # optionally supplement with a clipped ranked sentence; enforce exact budget.
    if lead_ratio is not None and len(selected)==1:
        for i in order:
            if i in selected: continue
            ids=list(budget.encode_content(sentences[i]))
            for n in range(min(len(ids),limit),0,-1):
                t=budget.decode_content(ids[:n])
                proposed={**selected,i:t}
                if t.strip() and budget.count(_compose(proposed))<=limit:
                    selected=proposed;break
            if i in selected: break
    return _compose(selected), sorted(selected)

def select_input(article, tokenizer, max_input_tokens, method, config=None):
    """Return (selected_text, selection_info). tokenizer must be TokenBudget.
    method accepts either IS ID (IS1a...) or canonical algorithm name.
    For selected text, apply exactly the original model's formatter after selection.
    """
    if not isinstance(article,str): raise TypeError("article must be a string")
    if not isinstance(tokenizer,TokenBudget): raise TypeError("pass TokenBudget or hf_budget(...)")
    if not isinstance(max_input_tokens,int) or max_input_tokens<=tokenizer.count(""):
        raise ValueError("invalid input budget")
    budget=tokenizer
    defaults={}
    if method in METHODS:
        method,defaults=METHODS[method]
    opts={**defaults,**(config or {})}
    allowed={"baseline","head_tail","tfidf","textrank","lead_salience"}
    if method not in allowed: raise ValueError(method)
    original=budget.count(article)
    selected_indices=[]
    applied=original>max_input_tokens and method!="baseline"
    if not applied:
        chosen=article
    elif method=="head_tail":
        chosen=_head_tail(article,budget,max_input_tokens,float(opts.get("head_ratio",.5)))
    else:
        sent=split_sentences(article)
        rank_method=method if method!="lead_salience" else str(opts.get("salience","tfidf"))
        chosen,selected_indices=_ranked_selection(sent,budget,max_input_tokens,rank_method,
                              float(opts.get("lead_ratio",.25)) if method=="lead_salience" else None)
        if not chosen.strip(): chosen=_clip(article,budget,max_input_tokens)
    final=budget.count(chosen)
    if applied and (not chosen.strip() or final>max_input_tokens):
        raise RuntimeError("selection did not produce nonempty budget-compliant input")
    info={"version":VERSION,"method":method,"config":opts,"source_tokens":int(original),
          "selected_tokens":int(final),"effective_tokens":int(min(final,max_input_tokens)),
          "baseline_truncated":bool(original>max_input_tokens),"selection_applied":bool(applied),
          "selected_sentence_indices":selected_indices}
    return chosen,info
