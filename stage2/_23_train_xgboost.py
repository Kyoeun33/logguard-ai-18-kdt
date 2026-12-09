"""External-memory XGBoost with validation AUPRC every boosting round."""
import json
import os
import tempfile
import time
import joblib
import xgboost as xgb
import pyarrow as pa
import pyarrow.parquet as pq
from src._01_ingest import save
from ._22_build_features import CATEGORY,NUMERIC,FIELDS,batches,fit_features,transform

META=["event_uid","host","ts_us","label","group_id"]


def train(out,cfg,model="A",text=False):
    folder=out/model
    folder.mkdir(exist_ok=True)
    columns=[*FIELDS,"label"]+(["text"] if text else [])
    counts=json.loads((out/"split_manifest.json").read_text(encoding="utf8"))["counts"]
    train_counts={y:sum(r["n"] for r in counts if r["split"]=="train" and r["label"]==y) for y in (0,1)}
    started=time.perf_counter()
    print(model,"fitting train feature encoders",flush=True)
    features=fit_features(out/"train.parquet",cfg,text)
    encoder,vectorizers=features
    joblib.dump(features,folder/"features.joblib")
    save(folder/"feature_spec.json",dict(categorical=CATEGORY,numeric=NUMERIC,
        missing_category="<missing>; unknown one-hot all zero", missing_executable="empty path and zero numeric values",
        sparse_zero_handling="omitted CSR entries are XGBoost missing",fit_split="train",
        text=[dict(analyzer=v.analyzer,ngrams=v.ngram_range,features=len(v.vocabulary_)) for v in vectorizers],
        word_character_prefix=4096,tfidf_sample_cap=cfg["tfidf_fit_rows"]))

    class Iterator(xgb.DataIter):
        def __init__(self,split):
            self.split=split
            # XGBoost's Windows file API cannot open UTF-8 Korean absolute paths.
            # A relative path also avoids non-ASCII ancestors shared with the cwd.
            prefix=os.path.relpath(os.path.join(cache_folder,f"cache_{split}"))
            super().__init__(cache_prefix=prefix,release_data=True)

        def reset(self):
            self.iterator=batches(out/f"{self.split}.parquet",cfg["feature_batch"],columns)

        def next(self,input_data):
            frame=next(self.iterator,None)
            if frame is None:
                return False
            input_data(data=transform(frame,features),label=frame.label.to_numpy())
            return True

    print(model,"building train and validation caches",flush=True)
    history={}
    with tempfile.TemporaryDirectory(prefix="logguard-xgb-") as cache_folder:
        train_iterator=Iterator("train")
        val_iterator=Iterator("val")
        train_data=val_data=None
        try:
            train_data=xgb.ExtMemQuantileDMatrix(train_iterator,max_bin=cfg["max_bin"],nthread=cfg["threads"])
            val_data=xgb.ExtMemQuantileDMatrix(val_iterator,ref=train_data,max_bin=cfg["max_bin"],nthread=cfg["threads"])
            booster=xgb.train(dict(objective="binary:logistic",eval_metric=["logloss","aucpr"],tree_method="hist",
                        max_depth=6,eta=.1,max_bin=cfg["max_bin"],seed=cfg["seed"],nthread=cfg["threads"],
                        scale_pos_weight=train_counts[0]/train_counts[1]),
                      train_data,num_boost_round=cfg["rounds"],evals=[(val_data,"val")],
                      early_stopping_rounds=12,evals_result=history,verbose_eval=True)
        finally:
            # Release native file handles before TemporaryDirectory removes the cache.
            del val_data,train_data,val_iterator,train_iterator
    booster.save_model(folder/"model.ubj")
    save(folder/"history.json",history)
    elapsed=time.perf_counter()-started
    for split in ("val","test"):
        started=time.perf_counter()
        path=folder/f"{split}_scores.parquet"
        rows=0
        import pandas as pd
        writer=None
        try:
            for frame in batches(out/f"{split}.parquet",cfg["feature_batch"],list(dict.fromkeys(META+columns))):
                result=frame[META].copy()
                result["score"]=booster.predict(xgb.DMatrix(transform(frame,features),nthread=cfg["threads"]),
                                                iteration_range=(0,booster.best_iteration+1))
                table=pa.Table.from_pandas(result,preserve_index=False)
                if writer is None:
                    writer=pq.ParquetWriter(path.with_suffix(".partial"),table.schema)
                writer.write_table(table)
                rows+=len(frame)
        finally:
            if writer is not None:
                writer.close()
        path.with_suffix(".partial").replace(path)
        if split=="test":
            rate=rows/(time.perf_counter()-started)
    save(folder/"fit.json",dict(seconds=elapsed,events_per_second=rate,best_round=booster.best_iteration+1,
        scale_pos_weight=train_counts[0]/train_counts[1],
        bytes=sum((folder/f).stat().st_size for f in ("model.ubj","features.joblib"))))


def main(model="A"):
    import argparse
    import hashlib
    from pathlib import Path
    from filelock import FileLock
    from ._26_evaluate import evaluate

    parser=argparse.ArgumentParser(description=f"Train {model} using an existing run's prepared splits")
    parser.add_argument("--run-dir",type=Path,required=True)
    args=parser.parse_args()
    out=args.run_dir.resolve()
    cfg=json.loads((out/"experiment.json").read_text(encoding="utf8"))["config"]
    for split in ("train","val","test"):
        if not (out/f"{split}.parquet").is_file():
            parser.error(f"Prepared split is missing: {split}.parquet")
    folder=out/model
    folder.mkdir(exist_ok=True)
    with FileLock(str(folder/"run.lock"),timeout=0):
        if (folder/"metrics.json").exists():
            print(f"{model}: completed results already exist",flush=True)
            return
        save(folder/"execution.json",dict(
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            cache="isolated temporary directory; relative native cache paths",
            data_run=out.name,
        ))
        try:
            if not (folder/"fit.json").exists():
                train(out,cfg,model=model,text=model=="B")
            evaluate(out,cfg,model)
        except Exception as exc:
            save(out/f"{model}_error.json",dict(error=str(exc)))
            raise
        (out/f"{model}_error.json").unlink(missing_ok=True)


if __name__=="__main__":
    main()

