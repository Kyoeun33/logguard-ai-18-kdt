"""Real, bounded integration fixture. No fitting of anomaly models or performance estimates."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import nbformat
from src._01_ingest import save, fingerprint, read_labels, FIELDS
from src._02_preprocess import audit, bounds, fit_templates, encode
from src._06_models import batches, Predictor, structured
from src._07_evaluate import metrics, calibrate, alerts, evaluate, figures


def run():
    nb=nbformat.read(next(Path(".").glob("LogGuard*.ipynb")),as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type=="code":
            compile(cell.source,"notebook","exec")
    cache=Path("artifacts")
    labels=read_labels("data/system_labels",cache)
    known={r[0]:r for r in labels}
    collected={}
    positive=[]
    for meta in sorted((cache/"shards").glob("*.json"),key=lambda p:p.stat().st_mtime):
        part=json.loads(meta.read_text(encoding="utf8"))
        if not part["counts"].get("rows"):
            continue
        name=Path(part["input"][1]).name
        day=int(name.split("_")[0][1:])
        split="train" if day<=11 else "val" if day<=14 else "test"
        if not split:
            continue
        if all((split,h) in collected for h in ("client1","client2")) and (positive or split!="test"):
            continue
        for batch in pq.ParquetFile(meta.with_suffix(".parquet")).iter_batches(batch_size=1024):
            df=batch.to_pandas()
            if split=="val":
                df=df[df["@timestamp"]>="2025-01-03T04:48:00"]
            for h,g in df.groupby("host"):
                if len(g)>=60 and (split,h) not in collected:
                    collected[split,h]=g.head(60)
            if split=="test" and not positive:
                pos=df[df.event_uid.isin(known)]
                if len(pos):
                    positive.append(pos.head(1))
            if all((split,h) in collected for h in ("client1","client2")) and (positive or split!="test"):
                break
        if len(collected)==6 and positive:
            break
    assert len(collected)==6 and positive,"두 PC/세 분할 및 실제 라벨 이벤트 캐시 필요"
    frame=pd.concat([*collected.values(),*positive]).drop_duplicates("event_uid")
    subset=[known[k] for k in frame.event_uid if k in known]
    with tempfile.TemporaryDirectory() as folder:
        out=Path(folder)
        entry=["fixture","selected.parquet",len(frame),0]
        stem=fingerprint([entry,"test"])[:32]
        shard=out/(stem+".parquet")
        frame.to_parquet(shard,index=False)
        save(shard.with_suffix(".json"),dict(counts=dict(rows=len(frame)),host_spellings={}))
        save(out/"inventory.json",dict(files=[entry],version="test"))
        db=audit([str(shard)],subset,out,"2024-12-23T00:00:00+00:00")
        templates=fit_templates(db,out)
        encode(db,out,templates)
        for split in ("train","val","test"):
            for ids,c,t,m in batches(out,split,17):
                assert ids.shape==(len(m),40) and (np.diff(t,axis=1)>=0).all()
                assert (m.target_index-m.quantity_start==39).all() and (m.target_index-m.sequence_start==20).all()
                assert m.host.nunique()==1 and (split=="test" or m.label.eq(0).all())
                shapes=structured(c,t,len(json.loads((out/"categories.json").read_text()))+1)
                assert np.isfinite(shapes).all()
        with torch.no_grad():
            logits=Predictor(len(templates)+1,32)(torch.as_tensor(ids[:2,:-1].copy(),dtype=torch.long))
            assert logits.shape==(min(2,len(ids)),len(templates)+1)
        # Test reporting with deterministic test-only scores, never fit a detector.
        import matplotlib
        matplotlib.use("Agg")
        meta=pd.concat([m for _,_,_,m in batches(out,"test",17)],ignore_index=True)
        for model in "ABC":
            test_scores=meta.assign(**{"score_"+model:np.linspace(.01,.99,len(meta))})
            test_scores.to_parquet(out/f"{model}_test_scores.parquet",index=False)
            save(out/f"{model}_fit.json",dict(seconds=0,bytes=0,parameters=None))
            save(out/f"{model}_test_speed.json",dict(events_per_second=0))
            if model!="B":
                pd.DataFrame(dict(epoch=[1],train=[1],val=[1])).to_csv(out/f"{model}_history.csv",index=False)
        thresholds={model:dict(threshold=.8) for model in "ABC"}
        with patch("src._07_evaluate.score"):
            predictions,comparison=evaluate(out,dict(gap_seconds=300),list("ABC"),thresholds)
        assert len(predictions)==len(meta) and len(comparison)==3
        figures(out,predictions,comparison,thresholds,show=False)
        # Exercise the same writer/reader contract in a disposable test directory.
        from run_pipeline import case_examples
        from src._08_result_files import REQUIRED,open_result
        snapshot=next(cache.glob("*/preprocessing_complete.json")).parent
        case_examples(out,snapshot,predictions)
        save(out/"thresholds.json",thresholds)
        save(out/"input_validation.json",[])
        save(out/"experiment_config.json",dict(experiment_id=out.name,preparation_id="smoke",settings={}))
        save(out/"results_complete.json",dict(experiment_id=out.name,files={f:(out/f).stat().st_size for f in REQUIRED}))
        assert open_result(out.parent,out.name)==(out,[])
        state={}
        with patch("IPython.display.display"):
            for cell in nb.cells:
                if cell.cell_type=="code":
                    source=cell.source.replace('Path("results")',f"Path({str(out.parent)!r})")
                    source=source.replace("EXPERIMENT_ID = None",f"EXPERIMENT_ID = {out.name!r}")
                    exec(compile(source,"comparison notebook","exec"),state)
        assert state["ready"]
        try:
            audit([str(shard)],labels,out,"2024-12-23T00:00:00+00:00")
        except ValueError as e:
            assert "학습 중단" in str(e)
        else:
            raise AssertionError("미매칭 차단 실패")
        db.close()
    # Hand-computable metric and alert tests, never emitted as experiment results.
    r=metrics([0,0,1,1],[0,1,0,1],[.1,.7,.4,.9])
    assert [r[k] for k in ("TN","FP","FN","TP")]==[1]*4 and r["AP"]!=r["PR_AUC"]
    f=pd.DataFrame(dict(host=["a"]*3,ts_us=[0,1_000_000,90_000_000],label=[0]*3,score_A=[.1,.9,.9]))
    assert len(alerts(f,[True]*3,30))==2
    assert calibrate(f,"A",dict(gap_seconds=30,false_alerts_per_day=0))["threshold"]>.9
    print("Validated notebook, labels, audits, windows, model shapes, metrics and calibration.",len(frame),"real rows")


if __name__=="__main__":
    run()

