import csv, gc, hashlib, json, shutil, sys, tempfile, zipfile
from importlib.metadata import version
from pathlib import Path
import torch
from models.mt5.offline import deployment, local_dataset, digest
from models.mt5.kaggle import deny_network, load_assets
from models.mt5.checkpoints import read_checkpoint
from models.mt5.tokenizer import Collator
from models.mt5.train import generation_kwargs
from models.mt5.utils import autocast

checkpoint, bundle, metadata, dest = map(Path,sys.argv[1:])
assert digest(checkpoint) == "e2c3fdd92babab6c26bfbf7445f7b19af5a53bdcea1e2f25424150dd9741d2df"
assert shutil.disk_usage(dest.parent).free > 2*2**30
assert not dest.exists(), f"Already exists: {dest}; verify existing file before rerunning"
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()

with deny_network(), tempfile.TemporaryDirectory(prefix="i24_export_",dir="/tmp") as tmp:
    root = Path(tmp)/"TV2_FINAL_MODEL"
    shutil.copytree(metadata,root)
    cfg_out = json.loads((root/"config.json").read_text())
    report = json.loads((root/"validation_metrics.json").read_text())
    assert digest(root/"predictions.jsonl") == report["prediction_sha256"]
    predictions = {r["id"]:r for r in map(json.loads,(root/"predictions.jsonl").read_text().splitlines())}
    assert len(predictions)==3000
    bundle, identity = deployment(bundle)
    ck = read_checkpoint(checkpoint)
    cfg = ck["config"]
    assert ck["kind"] == "best" and ck["state"]["epoch"] == 5
    assert all(ck["identity"][k] == v for k,v in identity.items())
    assert cfg["data"]["max_source_length"] == 768 and cfg["training"]["learning_rate"] == 3e-4
    assert all(cfg[k]==cfg_out[k] for k in ("data","model","seed","training"))
    model,tok,info = load_assets(bundle)
    model.load_state_dict(ck["model"],strict=True); model.eval()
    model.save_pretrained(root/"best_model",safe_serialization=True)
    tok.save_pretrained(root/"best_model")
    del ck
    ds=local_dataset(bundle/"dataset",identity["dataset"]["splits"])["validation"]
    assert len(ds)==3000 and {r["id"]:r["summary"] for r in ds}=={i:r["reference"] for i,r in predictions.items()}
    model.to("cuda")
    collator=Collator(tok,768,64)
    original=[]
    probe=[ds[i] for i in range(8)]
    g={**cfg["generation"],"num_beams":4}
    with torch.inference_mode(),autocast("bf16",torch.device("cuda")):
        for row in probe:
            inputs={k:v.to(model.device) for k,v in collator.sources([row["text"]]).items()}
            original.append(model.generate(**inputs,**generation_kwargs(g)).cpu())
    del model,tok,collator,inputs
    gc.collect();torch.cuda.empty_cache()
    sys.path.insert(0,str(root))
    from inference import load,generate_ids,generate_headline
    restored,tok=load(str(root/"best_model"),"cuda")
    verification=[]
    for row,ids in zip(probe,original):
        actual=generate_ids(restored,tok,row["text"])
        assert torch.equal(ids,actual), row["id"]
        pred=generate_headline(row["text"],str(root/"best_model"),"cuda")
        assert pred==tok.batch_decode(actual,skip_special_tokens=True)[0]==predictions[row["id"]]["prediction"], row["id"]
        verification.append(dict(id=row["id"],prediction=pred))
    (root/"export_verification.json").write_text(json.dumps(dict(status="PASS",num_beams=4,batch_size=1,precision="bf16",token_ids_equal=True,stored_predictions_equal=True,samples=verification,test_evaluated=False),ensure_ascii=False,indent=2))
    (root/"runtime_versions.json").write_text(json.dumps({n:version(n) for n in ("torch","transformers","sentencepiece","protobuf","tokenizers","huggingface-hub","safetensors","numpy")},indent=2))
    # Local factual audit aid; source text stays out of the handoff ZIP.
    review=list(csv.DictReader((root/"review_40.csv").open(encoding="utf-8-sig")))
    wanted={r["id"] for r in review}; texts={r["id"]:r["text"] for r in ds if r["id"] in wanted}
    assert len(texts)==40
    with (dest.parent/"TV2_I29_REVIEW40_WITH_ARTICLES.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(review[0])+["article_text","factual_review_512","factual_review_768","factual_review_1024"]);w.writeheader();w.writerows({**r,"article_text":texts[r["id"]],"factual_review_512":"","factual_review_768":"","factual_review_1024":""} for r in review)
    files=sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    manifest={str(p.relative_to(root)):digest(p) for p in files}
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2))
    temp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in files+[root/"manifest.json"]: z.write(p,Path(root.name)/p.relative_to(root))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        for n,h in manifest.items():
            with z.open(root.name+"/"+n) as f:
                hh=hashlib.sha256()
                for block in iter(lambda:f.read(8<<20),b""):hh.update(block)
                assert hh.hexdigest()==h,n
    temp.replace(dest)
    (dest.parent/(dest.name+".sha256")).write_text(digest(dest)+"  "+dest.name+"\n")
    print("I29 EXPORT VERIFICATION PASS: 8/8 token IDs and stored predictions identical")
    print("DOWNLOAD:",dest)
