"""Fine-tune Cisco's pretrained ModernBERT encoder and a new binary head."""
import json
import time
import math
import random
import numpy as np
import torch
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score
from src._01_ingest import save
from ._22_build_features import batches
from ._securebert_checkpoint import finish_epoch

META=["event_uid","host","ts_us","label","group_id"]


def train_securebert(out,cfg):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, set_seed
    spec=cfg["securebert"]
    folder=out/"C"
    folder.mkdir(exist_ok=True)
    set_seed(cfg["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("SecureBERT 전체 학습에는 CUDA 환경이 필요합니다")
    if spec["id"]!="cisco-ai/SecureBERT2.0-base":
        raise ValueError("공식 SecureBERT 2.0 Base ID가 필요합니다")
    print(f"C: loading {spec['id']} @ {spec['revision']}",flush=True)
    resume_state=None
    source=spec["id"]
    load_options=dict(revision=spec["revision"])
    if (folder/"resume.json").exists():
        checkpoint=folder/json.loads((folder/"resume.json").read_text(encoding="utf8"))["checkpoint"]
        if not (checkpoint/"complete.json").exists():
            raise RuntimeError("Incomplete SecureBERT resume checkpoint")
        resume_state=torch.load(checkpoint/"training_state.pt",map_location="cpu",weights_only=False)
        if resume_state["config"]!=cfg:
            raise ValueError("Resume configuration differs from the saved training configuration")
        source=str(checkpoint)
        load_options={}
    tokenizer=AutoTokenizer.from_pretrained(source,**load_options,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(source,**load_options,
           trust_remote_code=False,num_labels=2,attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable()
    optimizer=torch.optim.AdamW(model.parameters(),lr=spec["learning_rate"])
    bf16=torch.cuda.is_bf16_supported()
    dtype=torch.bfloat16 if bf16 else torch.float16
    scaler=torch.amp.GradScaler("cuda",enabled=not bf16)
    counts=json.loads((out/"split_manifest.json").read_text(encoding="utf8"))["counts"]
    train_n={y:sum(r["n"] for r in counts if r["split"]=="train" and r["label"]==y) for y in (0,1)}
    weight=torch.tensor([1.,train_n[0]/train_n[1]],device="cuda")
    accumulation=spec["accumulation"]

    def encoded(frame,measure):
        texts=frame.text.fillna("").tolist()
        clipped=0
        if measure:
            full=tokenizer(texts,padding=False,truncation=False,verbose=False)["input_ids"]
            clipped=sum(len(ids)>spec["max_length"] for ids in full)
        tokens=tokenizer(texts,padding=True,truncation=True,max_length=spec["max_length"],return_tensors="pt")
        return {k:v.cuda() for k,v in tokens.items()},clipped

    @torch.inference_mode()
    def infer(split,write=False):
        model.eval()
        scores,labels=[],[]
        writer=None
        clipped=total=0
        path=folder/f"{split}_scores.partial"
        try:
            for frame in batches(out/f"{split}.parquet",spec["eval_batch"],META+["text"]):
                inputs,cut=encoded(frame,write)
                with torch.autocast("cuda",dtype=dtype):
                    logits=model(**inputs).logits
                values=logits.float().softmax(dim=-1)[:,1].cpu().numpy()
                total+=len(frame)
                clipped+=cut
                if write:
                    table=pa.Table.from_pandas(frame[META].assign(score=values),preserve_index=False)
                    if writer is None:
                        writer=pq.ParquetWriter(path,table.schema)
                    writer.write_table(table)
                else:
                    scores.append(values)
                    labels.append(frame.label.to_numpy())
        finally:
            if writer is not None:
                writer.close()
        if write:
            path.replace(folder/f"{split}_scores.parquet")
            return total,clipped/total
        return float(average_precision_score(np.concatenate(labels),np.concatenate(scores)))

    started=time.perf_counter()
    best=-math.inf
    history=[]
    first_epoch=1
    previous_elapsed=0
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        scaler.load_state_dict(resume_state["scaler"])
        random.setstate(resume_state["python_rng"])
        np.random.set_state(resume_state["numpy_rng"])
        torch.set_rng_state(resume_state["torch_rng"])
        torch.cuda.set_rng_state_all(resume_state["cuda_rng"])
        history=resume_state["history"]
        best=resume_state["best"]
        best_epoch=resume_state["best_epoch"]
        train_truncation=resume_state["train_truncation"]
        previous_elapsed=resume_state["elapsed"]
        first_epoch=resume_state["epoch"]+1
        del resume_state
        print(f"C: resuming at epoch {first_epoch}/{spec['epochs']}",flush=True)
    for epoch in range(first_epoch,spec["epochs"]+1):
        model.train()
        epoch_started=time.perf_counter()
        optimizer.zero_grad()
        loss_sum=step=clipped=total=0
        for step,frame in enumerate(batches(out/"train.parquet",spec["batch"],["label","text"]),1):
            inputs,cut=encoded(frame,epoch==1)
            with torch.autocast("cuda",dtype=dtype):
                logits=model(**inputs).logits
                loss=torch.nn.functional.cross_entropy(logits,torch.as_tensor(frame.label.to_numpy(),device="cuda",dtype=torch.long),weight=weight)
            scaler.scale(loss/accumulation).backward()
            if step%accumulation==0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            loss_sum+=loss.detach().item()
            clipped+=cut
            total+=len(frame)
            if step%1000==0:
                print(f"C epoch {epoch}/{spec['epochs']} · {total:,} rows · loss={loss_sum/step:.5f}",flush=True)
        if step%accumulation:
            scaler.unscale_(optimizer)
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(accumulation/(step%accumulation))
            scaler.step(optimizer)
            scaler.update()
        if epoch==1:
            train_truncation=clipped/total
        print(f"C epoch {epoch}/{spec['epochs']} · validation started",flush=True)
        validation_ap=infer("val")
        record=dict(epoch=epoch,loss=loss_sum/step,val_ap=validation_ap,seconds=time.perf_counter()-epoch_started)
        history.append(record)
        print(record,flush=True)
        save(folder/"history.json",history)
        if validation_ap>best:
            best=validation_ap
            best_epoch=epoch
            model.save_pretrained(folder/"checkpoint")
            tokenizer.save_pretrained(folder/"checkpoint")
        finish_epoch(locals())
    elapsed=previous_elapsed+time.perf_counter()-started
    del optimizer,model
    torch.cuda.empty_cache()
    model=AutoModelForSequenceClassification.from_pretrained(folder/"checkpoint",attn_implementation="sdpa").cuda()
    _,val_truncation=infer("val",write=True)
    started=time.perf_counter()
    tested,test_truncation=infer("test",write=True)
    save(folder/"fit.json",dict(seconds=elapsed,events_per_second=tested/(time.perf_counter()-started),
          bytes=sum(p.stat().st_size for p in (folder/"checkpoint").iterdir() if p.is_file()),best_epoch=best_epoch,
          validation_ap=best,model_id=spec["id"],revision=spec["revision"],license="Apache-2.0",
          precision=str(dtype),positive_weight=train_n[0]/train_n[1],
          truncation=dict(train=train_truncation,val=val_truncation,test=test_truncation)))


def main():
    """Resume an existing run without changing its experiment ID or data splits."""
    import argparse
    from pathlib import Path
    from filelock import FileLock
    from ._26_evaluate import evaluate

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-run",type=Path,required=True)
    parser.add_argument("--stop-after-epoch",type=int)
    args=parser.parse_args()
    out=args.resume_run.resolve()
    cfg=json.loads((out/"experiment.json").read_text(encoding="utf8"))["config"]
    with FileLock(str(out/"run.lock"),timeout=0):
        folder=out/"C"
        pointer=json.loads((folder/"resume.json").read_text(encoding="utf8"))
        if args.stop_after_epoch is not None and not pointer["epoch"]<args.stop_after_epoch<=cfg["securebert"]["epochs"]:
            parser.error("--stop-after-epoch must be after the saved epoch and within the configured epoch count")
        if args.stop_after_epoch is None:
            (folder/"pause_after_epoch.json").unlink(missing_ok=True)
        else:
            save(folder/"pause_after_epoch.json",dict(epoch=args.stop_after_epoch))
        (folder/"paused.json").unlink(missing_ok=True)
        if not (folder/"fit.json").exists():
            train_securebert(out,cfg)
        evaluate(out,cfg,"C")


if __name__=="__main__":
    main()

