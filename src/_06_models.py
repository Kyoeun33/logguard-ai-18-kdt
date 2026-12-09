"""Identical target batches for A/B/C. Disk order is host, split, time, locator."""
import json
from pathlib import Path
import time
import random
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from sklearn.ensemble import IsolationForest
from ._01_ingest import save
from ._05_semantic import Approximate


def batches(out,split,size,approx=None):
    for host in ("client1","client2"):
        tail=None
        for chunk in pq.ParquetFile(out/f"{split}_{host}.parquet").iter_batches(batch_size=size):
            df=chunk.to_pandas()
            df["model_id"]=df.template_id
            if approx:
                unk=df.template_id.eq(0)
                df.loc[unk,"model_id"]=df.loc[unk,"oov_text"].map(approx.match).astype(int)
            if tail is not None:
                df=pd.concat([tail,df],ignore_index=True)
            tail=df.tail(39).copy()
            if len(df)<40:
                continue
            def view(k):
                return np.lib.stride_tricks.sliding_window_view(df[k].to_numpy(),40)
            ids=view("model_id")
            meta=df.iloc[39:][["event_uid","ts_us","label","target_index","sequence_start","quantity_start"]].copy()
            meta["host"]=host
            meta["oov"]=(view("template_id")==0).any(1)
            meta["target_oov"]=view("template_id")[:,-1]==0
            meta["window_class1"]=(view("label")[:,-21:]==1).any(1)
            yield ids,view("category_id")[:,-21:],view("ts_us")[:,-21:],meta


class Predictor(nn.Module):
    def __init__(self,n,dim,weights=None):
        super().__init__()
        self.embedding=nn.Embedding(n,dim) if weights is None else nn.Embedding.from_pretrained(torch.from_numpy(weights),freeze=True)
        # Multiplying a histogram by a weight matrix equals summing the corresponding rows.
        self.count_projection=nn.Embedding(n,dim)
        self.order=nn.LSTM(dim,128,2,batch_first=True)
        self.quantity=nn.LSTM(dim,128,2,batch_first=True)
        self.attention=nn.Linear(128,1)
        self.classifier=nn.Linear(128,n)

    def forward(self,hist):
        seq=self.order(self.embedding(hist[:,-20:]))[0][:,-1]
        sums=nn.functional.pad(self.count_projection(hist).cumsum(1),(0,0,1,0))
        quant=self.quantity(sums[:,20:]-sums[:,:-20])[0][:,-1]
        states=torch.stack((seq,quant),1)
        return self.classifier((self.attention(states).softmax(1)*states).sum(1))


def structured(cat,times,n):
    features=np.zeros((len(cat),2*n+3),np.float32)
    row=np.arange(len(cat))
    np.add.at(features,(row[:,None],cat[:,:-1]),1)
    features[row,n+cat[:,-1]]=1
    gaps=np.diff(times,axis=1)/1e6
    features[:,-3:]=np.stack([gaps[:,:-1].mean(1),gaps[:,:-1].std(1),gaps[:,-1]],axis=1)
    return features


def fit(out,model,cfg,prepared=None):
    prepared=prepared or out
    seed=cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path=out/(model+(".joblib" if model=="B" else ".pt"))
    if (out/f"{model}_fit.json").exists() and path.exists():
        return json.loads((out/f"{model}_fit.json").read_text())
    n=len(json.loads((prepared/"templates.json").read_text(encoding="utf8")))+1
    nc=len(json.loads((prepared/"categories.json").read_text(encoding="utf8")))+1
    tic=time.perf_counter()
    params=None
    if model=="B":
        rng=np.random.default_rng(seed)
        # Exact uniform reservoir by independent random priorities.
        keys=np.empty(0)
        keep=np.empty((0,2*nc+3),np.float32)
        for _,cat,times,_ in batches(prepared,"train",4096):
            keep=np.concatenate((keep,structured(cat,times,nc)))
            keys=np.concatenate((keys,rng.random(len(cat))))
            if len(keys)>65536:
                select=np.argpartition(keys,65535)[:65536]
                keys,keep=keys[select],keep[select]
        forest=IsolationForest(n_estimators=100,max_samples="auto",contamination="auto",random_state=seed,n_jobs=-1)
        forest.fit(keep)
        joblib.dump(forest,path)
    else:
        weights=np.load(out/"semantic.npz")["templates"] if model=="A" else None
        approx=Approximate(out) if model=="A" else None
        net=Predictor(n,cfg["dim"],weights).to(device)
        params=dict(total=sum(p.numel() for p in net.parameters()),trainable=sum(p.numel() for p in net.parameters() if p.requires_grad))
        optim=torch.optim.Adam(net.parameters(),lr=cfg["lr"])
        history=[]
        best=float("inf")
        stale=0
        for epoch in range(cfg["epochs"]):
            record={"epoch":epoch+1}
            tick=time.perf_counter()
            for split in ("train","val"):
                train=split=="train"
                net.train(train)
                loss_sum=0
                samples=0
                for ids,_,_,meta in batches(prepared,split,cfg["batch"],approx):
                    if meta.label.ne(0).any():
                        raise ValueError("정상 학습/검증 구간 라벨 오염")
                    x=torch.as_tensor(ids.copy(),device=device,dtype=torch.long)
                    with torch.set_grad_enabled(train):
                        loss=nn.functional.cross_entropy(net(x[:,:-1]),x[:,-1])
                        if train:
                            optim.zero_grad()
                            loss.backward()
                            optim.step()
                    loss_sum+=loss.item()*len(x)
                    samples+=len(x)
                record[split]=loss_sum/samples
            record["seconds"]=time.perf_counter()-tick
            history.append(record)
            pd.DataFrame(history).to_csv(out/f"{model}_history.csv",index=False)
            if record["val"]<best:
                best=record["val"]
                torch.save(net.state_dict(),path)
                stale=0
            else:
                stale+=1
                if stale>=cfg["patience"]:
                    break
    info=dict(seconds=time.perf_counter()-tic,bytes=path.stat().st_size,parameters=params,device=str(device) if model!="B" else "cpu")
    save(out/f"{model}_fit.json",info)
    return info


def score(out,model,split,cfg,prepared=None):
    prepared=prepared or out
    nc=len(json.loads((prepared/"categories.json").read_text(encoding="utf8")))+1
    n=len(json.loads((prepared/"templates.json").read_text(encoding="utf8")))+1
    approx=Approximate(out) if model=="A" else None
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model=="B":
        net=joblib.load(out/"B.joblib")
    else:
        net=Predictor(n,cfg["dim"]).to(device)
        net.load_state_dict(torch.load(out/f"{model}.pt",map_location=device,weights_only=True))
        net.eval()
    writer=None
    count=0
    tic=time.perf_counter()
    path=out/f"{model}_{split}_scores.parquet"
    try:
        for ids,cat,times,meta in batches(prepared,split,4096 if model=="B" else cfg["batch"],approx):
            if model=="B":
                scores=-net.score_samples(structured(cat,times,nc))
            else:
                x=torch.as_tensor(ids.copy(),device=device,dtype=torch.long)
                with torch.no_grad():
                    scores=nn.functional.cross_entropy(net(x[:,:-1]),x[:,-1],reduction="none").cpu().numpy()
            meta["score_"+model]=scores
            table=pa.Table.from_pandas(meta,preserve_index=False)
            if writer is None:
                writer=pq.ParquetWriter(path.with_suffix(".partial"),table.schema)
            writer.write_table(table)
            count+=len(meta)
    finally:
        if writer:
            writer.close()
    path.with_suffix(".partial").replace(path)
    save(out/f"{model}_{split}_speed.json",dict(events_per_second=count/(time.perf_counter()-tic),count=count))

