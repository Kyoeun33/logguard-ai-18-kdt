"""Calibrate on validation and evaluate the identical binary test UIDs."""
import hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from src._01_ingest import save
from ._22_build_features import batches


def alarm_groups(frame,threshold,gap):
    alarm=frame.loc[frame.score.to_numpy(dtype="float64")>=threshold,["host","ts_us","label"]].copy()
    alarm["day"]=alarm.ts_us//86_400_000_000
    alarm=alarm.sort_values(["host","day","ts_us"])
    start=alarm.host.ne(alarm.host.shift()) | alarm.day.ne(alarm.day.shift()) | alarm.ts_us.diff().gt(gap*1e6)
    return alarm.groupby(start.cumsum()).agg(host=("host","first"),day=("day","first"),
        start_us=("ts_us","min"),events=("label","size"),attack=("label","max")).reset_index(drop=True)


def exposure(frame):
    return frame.assign(day=frame.ts_us//86_400_000_000)[["host","day"]].drop_duplicates()


def threshold_for(val,cfg):
    vals=val.score.to_numpy(dtype="float64")
    days=len(exposure(val))
    # Use the same candidate schedule for all models and keep the feasible point
    # with maximal validation attack recall (higher threshold breaks ties).
    choices=np.unique(np.quantile(vals,1-np.geomspace(1/len(vals),1,80),method="higher"))
    candidates=[np.nextafter(vals.max(),np.inf),*choices[::-1]]
    selected=None
    for threshold in candidates:
        alarms=alarm_groups(val,threshold,cfg["gap_seconds"])
        fp=int(alarms.attack.eq(0).sum())
        if fp>cfg["false_alerts_per_day"]*days:
            continue
        tp=int(((vals>=threshold)&val.label.eq(1)).sum())
        if selected is None or tp>selected["validation_tp"]:
            selected=dict(threshold=float(threshold),validation_tp=tp,validation_false_alerts=fp,validation_host_days=days)
    return selected


def metrics(y,p,score):
    tp,tn,fp,fn=[int(np.sum((y==t)&(p==f))) for t,f in [(1,1),(0,0),(0,1),(1,0)]]
    both=bool((tp+fn) and (tn+fp))
    divide=lambda a,b: a/b if b else None
    return dict(TP=tp,TN=tn,FP=fp,FN=fn,Precision=divide(tp,tp+fp),Recall=divide(tp,tp+fn),
                F1=divide(2*tp,2*tp+fp+fn) if both else None,FPR=divide(fp,fp+tn),
                AP=float(average_precision_score(y,score)) if both else None,
                ROC_AUC=float(roc_auc_score(y,score)) if both else None,
                na_reason=None if both else "Single-class evaluation population",
                precision_na_reason=None if tp+fp else "No predicted positives")


def verify_population(out,folder,split):
    actual=pq.ParquetFile(folder/f"{split}_scores.parquet").iter_batches(batch_size=65536,columns=["event_uid","label"])
    actual=pd.concat([b.to_pandas() for b in actual],ignore_index=True)
    offset=0
    for expected in batches(out/f"{split}.parquet",65536,["event_uid","label"]):
        segment=actual.iloc[offset:offset+len(expected)]
        if not np.array_equal(expected.to_numpy(),segment.to_numpy()):
            raise ValueError(f"{folder.name} {split} UID/정답 불일치")
        offset+=len(expected)
    if offset!=len(actual):
        raise ValueError(f"{folder.name} {split} 행 수 불일치")
    digest=hashlib.sha256()
    for uid in actual.event_uid:
        digest.update(uid.encode("ascii"))
    return digest.hexdigest()


def evaluate(out,cfg,model):
    from ._20_audit_and_groups import read
    folder=out/model
    verify_population(out,folder,"val")
    test_digest=verify_population(out,folder,"test")
    val=pd.read_parquet(folder/"val_scores.parquet")
    test=pd.read_parquet(folder/"test_scores.parquet")
    if not np.isfinite(val.score).all() or not np.isfinite(test.score).all():
        raise ValueError("검증 또는 테스트 점수에 비유한 값이 있습니다")
    limit=threshold_for(val,cfg)
    pred=test.score.to_numpy(dtype="float64")>=limit["threshold"]
    test["prediction"]=pred
    test["timestamp"]=pd.to_datetime(test.ts_us,unit="us",utc=True)
    test.to_parquet(folder/"predictions.parquet",index=False)
    alarms=alarm_groups(test,limit["threshold"],cfg["gap_seconds"])
    alarms.to_parquet(folder/"alerts.parquet",index=False)
    days=exposure(test)
    daily=alarms.assign(false=alarms.attack.eq(0)).groupby(["host","day"]).agg(alerts=("attack","size"),false_alerts=("false","sum"))
    days=days.merge(daily,on=["host","day"],how="left").fillna(0)
    days["date"]=pd.to_datetime(days.day,unit="D",utc=True).dt.date
    days.to_csv(folder/"daily_alerts.csv",index=False)
    attack=test[test.label.eq(1)]
    attack.groupby("group_id").agg(attack_events=("label","size"),detected=("prediction","any"),
          max_score=("score","max")).to_csv(folder/"attack_groups.csv")
    cases=[]
    for name,y,p in [("TP",1,True),("FN",1,False),("FP",0,True)]:
        cases.append(test[test.label.eq(y)&test.prediction.eq(p)].nlargest(3,"score").assign(kind=name))
    pd.concat(cases).to_csv(folder/"cases.csv",index=False)
    summary=metrics(test.label.to_numpy(),pred,test.score.to_numpy())
    if summary["AP"] is not None:
        precision,recall,_=precision_recall_curve(test.label,test.score)
        indices=np.unique(np.r_[np.linspace(0,len(recall)-1,min(4000,len(recall)),dtype=int),
                               np.flatnonzero(np.diff(recall,prepend=recall[0]))])
        pd.DataFrame(dict(precision=precision[indices],recall=recall[indices])).to_csv(folder/"pr.csv",index=False)
    save(folder/"metrics.json",dict(model=model,**summary,**read(folder/"fit.json"),**limit,
         test_uid_sha256=test_digest,class0=summary["TN"]+summary["FP"],class1=summary["TP"]+summary["FN"],
         class2_excluded=read(out/"split_manifest.json")["class2_excluded"]["test"],
         host_days=len(days),alerts=len(alarms),false_alerts_per_host_day=float(alarms.attack.eq(0).sum()/len(days))))
    print(model,summary,flush=True)

