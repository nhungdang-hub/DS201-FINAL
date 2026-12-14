"""Official HF mT5; no reimplementation of the pretrained architecture."""
import torch
from .tokenizer import MODEL_ID, REVISION, shift_labels


def load_model(path=MODEL_ID, revision=REVISION, *, local_files_only=False):
    from transformers import MT5ForConditionalGeneration
    if local_files_only:
        from pathlib import Path
        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError(f"Missing local pretrained directory: {path}")
    kwargs = {'revision': revision} if path == MODEL_ID else {}
    if local_files_only:
        kwargs['local_files_only'] = True
    model = MT5ForConditionalGeneration.from_pretrained(path, **kwargs)
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def describe(model):
    c = model.config
    keys = ('vocab_size','d_model','d_kv','d_ff','num_layers','num_decoder_layers','num_heads',
            'feed_forward_proj','tie_word_embeddings','dropout_rate','layer_norm_epsilon',
            'pad_token_id','eos_token_id','decoder_start_token_id','relative_attention_num_buckets')
    return {'config': {k:getattr(c,k,None) for k in keys},
            'total_parameters':sum(p.numel() for p in model.parameters()),
            'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}


def verify(model, tok):
    c = model.config
    expected = dict(vocab_size=250112,d_model=512,d_kv=64,d_ff=1024,num_layers=8,
                    num_decoder_layers=8,num_heads=6,pad_token_id=0,eos_token_id=1,
                    decoder_start_token_id=0,tie_word_embeddings=False,feed_forward_proj='gated-gelu')
    wrong = {k:(getattr(c,k,None),v) for k,v in expected.items() if getattr(c,k,None)!=v}
    if wrong or len(tok)>c.vocab_size:
        raise ValueError(f'Unexpected checkpoint configuration: {wrong}')
    info = describe(model)
    if info['total_parameters'] != info['trainable_parameters']:
        raise ValueError('Expected full fine-tuning')
    return info


def inspect_batch(model, batch, device, mode="fp32"):
    from .utils import autocast
    model.train(); model.zero_grad(set_to_none=True)
    inputs = {k:batch[k].to(device) for k in ('input_ids','attention_mask','labels')}
    shifted = shift_labels(inputs['labels'])
    assert torch.equal(model.prepare_decoder_input_ids_from_labels(inputs['labels']), shifted)
    with autocast(mode, device):
        out = model(**inputs, output_hidden_states=True, use_cache=False)
    if mode == "bf16" and out.logits.dtype != torch.bfloat16:
        raise RuntimeError(f"Expected BF16 logits, got {out.logits.dtype}")
    ce = torch.nn.functional.cross_entropy(out.logits.float().flatten(0,1),inputs['labels'].flatten(),ignore_index=-100)
    assert torch.allclose(out.loss.float(),ce,rtol=1e-4,atol=1e-5)
    assert torch.isfinite(ce)
    ce.backward()
    grads = {}
    for name,p in model.named_parameters():
        if p.grad is not None:
            if not torch.isfinite(p.grad).all(): raise FloatingPointError(name)
            if name.startswith(('encoder.block.0.','decoder.block.0.','shared.','lm_head.')):
                grads[name] = float(p.grad.norm())
    if not any(v>0 for k,v in grads.items() if k.startswith('encoder.')): raise RuntimeError('No encoder gradient')
    report = {'source':list(inputs['input_ids'].shape),'labels':list(inputs['labels'].shape),
              'decoder_inputs':list(shifted.shape),'encoder':list(out.encoder_last_hidden_state.shape),
              'decoder':list(out.decoder_hidden_states[-1].shape),'logits':list(out.logits.shape),
              'loss':float(ce.detach()),'gradient_norms':grads,'logits_dtype':str(out.logits.dtype)}
    model.zero_grad(set_to_none=True); model.eval()
    with torch.no_grad(), autocast(mode, device):
        generated=model.generate(input_ids=inputs['input_ids'],attention_mask=inputs['attention_mask'],max_new_tokens=8)
    report['generated_ids']=generated.cpu().tolist()
    return report
