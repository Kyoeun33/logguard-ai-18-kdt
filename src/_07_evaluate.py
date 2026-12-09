import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support, precision_recall_curve,
                             average_precision_score, auc, ConfusionMatrixDisplay)
from ._06_models import score
from ._01_ingest import save


def observations(df):
    # One PC with any eligible target on one UTC calendar date counts once.
    return df[["host","ts_us"]].assign(day=df.ts_us//86_400_000_000).drop_duplicates(["host","day"]).shape[0]


def alerts(df, flagged, gap):
    hits=df.loc[flagged,["host","ts_us","label"]].sort_values(["host","ts_us"])
    first=hits.host.ne(hits.host.shift()) | hits.ts_us.diff().gt(gap*1e6)
    hits=hits.assign(c1=hits.label.eq(1),c2=hits.label.eq(2))
    groups=hits.groupby(first.cumsum()).agg(host=("host","first"),start_us=("ts_us","min"),end_us=("ts_us","max"),
            events=("label","size"),class1=("c1","sum"),class2=("c2","sum")).reset_index(drop=True)
    groups["kind"]=np.select([groups.class1.gt(0),groups.class2.gt(0)],["class1","class2_related"],default="false")
    return groups


def calibrate(df,model,cfg):
    if not df.label.eq(0).all():
        raise ValueError("validation에 공격 포함")
    vals=df["score_"+model].to_numpy()
    if not len(vals) or not np.isfinite(vals).all():
        raise ValueError("유효한 validation 점수가 필요합니다")
    days=observations(df)
    # Starting above max prevents low thresholds that merge a flood into a single alarm.
    threshold=float(np.nextafter(float(vals.max()),np.inf))
    achieved=0
    for t in np.unique(np.quantile(vals,1-np.geomspace(1/len(vals),1,128),method="higher"))[::-1]:
        count=len(alerts(df,vals.astype(np.float64)>=float(t),cfg["gap_seconds"]))
        if count>cfg["false_alerts_per_day"]*days:
            break
        threshold,achieved=float(t),count
    return dict(threshold=threshold,alerts=achieved,host_days=days,rate=achieved/days)


def metrics(y,p,s):
    if len(y)==0:
        return dict(TP=0,TN=0,FP=0,FN=0,Precision=np.nan,Recall=np.nan,F1=np.nan,
                    FPR=np.nan,AP=np.nan,PR_AUC=np.nan)
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    prec,rec,f1,_=precision_recall_fscore_support(y,p,average="binary",zero_division=0)
    both=len(np.unique(y))==2
    curve=precision_recall_curve(y,s) if both else None
    return dict(TP=int(tp),TN=int(tn),FP=int(fp),FN=int(fn),Precision=prec,Recall=rec,F1=f1,
                FPR=fp/(fp+tn) if fp+tn else np.nan,AP=average_precision_score(y,s) if both else np.nan,
                PR_AUC=auc(curve[1],curve[0]) if both else np.nan)


def evaluate(out,cfg,models,limits,prepared=None):
    df=None
    alarms,summary,aux=[],[],[]
    for m in models:
        score(out,m,"test",cfg,prepared)
        part=pd.read_parquet(out/f"{m}_test_scores.parquet")
        if df is None:
            df=part
        else:
            if not df.event_uid.equals(part.event_uid) or not df.label.equals(part.label):
                raise ValueError("모델 간 평가 대상 불일치")
            df["score_"+m]=part["score_"+m]
        s=df["score_"+m].astype("float64")
        if not np.isfinite(s).all():
            raise ValueError("점수 오류")
        pred=s>=limits[m]["threshold"]
        df["pred_"+m]=pred
        events=alerts(df,pred,cfg["gap_seconds"])
        alarms.append(events.assign(model=m))
        mask=df.label.isin([0,1])
        fit=json.loads((out/f"{m}_fit.json").read_text())
        speed=json.loads((out/f"{m}_test_speed.json").read_text())
        row=metrics(df.label[mask],pred[mask],s[mask])
        days=observations(df)
        summary.append(dict(model=m,**row,alerts=len(events),false_alerts=int(events.kind.eq("false").sum()),
                host_days=days,false_alerts_per_host_day=events.kind.eq("false").sum()/days,
                class2_alerts=int(events.kind.eq("class2_related").sum()),class2_events_flagged=int((pred & df.label.eq(2)).sum()),
                class2_excluded=int((~mask).sum()),seconds=fit["seconds"],bytes=fit["bytes"],
                trainable=(fit["parameters"] or {}).get("trainable"),events_per_second=speed["events_per_second"]))
        for name,subset,target in [("no_oov",mask & ~df.oov,df.label),("window_any_class1",mask,df.window_class1)]:
            aux.append(dict(model=m,evaluation=name,**metrics(target[subset],pred[subset],s[subset])))
        # Label-based intervals: successive class-1 event times separated by at most gap.
        for host,g in df[df.label.eq(1)].groupby("host"):
            for _,block in g.groupby(g.ts_us.diff().gt(cfg["gap_seconds"]*1e6).cumsum()):
                detected=block.loc[block["pred_"+m],"ts_us"]
                aux.append(dict(model=m,evaluation="label_interval",host=host,start_us=int(block.ts_us.min()),
                            detected=bool(len(detected)),delay_s=(detected.min()-block.ts_us.min())/1e6 if len(detected) else np.nan))
    df["timestamp"]=pd.to_datetime(df.ts_us,unit="us",utc=True)
    df.to_parquet(out/"event_predictions.parquet",index=False)
    pd.concat(alarms,ignore_index=True).to_parquet(out/"alerts.parquet",index=False)
    result=pd.DataFrame(summary).set_index("model")
    result.to_csv(out/"model_comparison.csv")
    pd.DataFrame(aux).to_csv(out/"supplementary.csv",index=False)
    save(out/"test_population.json",dict(labels={str(k):int(v) for k,v in df.label.value_counts().items()},
         target_oov_rate=float(df.target_oov.mean()),history_or_target_oov_rate=float(df.oov.mean()),
         excluded_warmup=39*df.host.nunique()))
    return df,result


def figures(out,df,result,limits,show=True):
    def finish(fig,name):
        fig.tight_layout()
        fig.savefig(out/(name+".png"),dpi=145,bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
    models=result.index
    mask=df.label.isin([0,1])
    fig,axes=plt.subplots(1,len(models),figsize=(4*len(models),3.8),squeeze=False)
    cap=result[["TP","FP","TN","FN"]].max().max()
    for ax,m in zip(axes[0],models):
        cm=confusion_matrix(df.label[mask],df.loc[mask,"pred_"+m],labels=[0,1])
        ConfusionMatrixDisplay(cm).plot(ax=ax,colorbar=False,cmap="Blues",values_format="d",im_kw={"vmin":0,"vmax":cap})
        ax.set_title(m)
    finish(fig,"confusion")
    fig,ax=plt.subplots()
    for m in models:
        p,r,_=precision_recall_curve(df.label[mask],df.loc[mask,"score_"+m])
        ax.plot(r,p,label=m)
    ax.legend()
    ax.set(xlabel="Recall",ylabel="Precision",title="Test events (class 1 vs 0)")
    finish(fig,"precision_recall")
    fig,ax=plt.subplots()
    result.false_alerts_per_host_day.plot.bar(ax=ax)
    ax.set_ylabel("False alerts / observed host-day")
    finish(fig,"false_alerts")
    fig,ax=plt.subplots()
    for m in models:
        if m!="B":
            log=pd.read_csv(out/f"{m}_history.csv")
            for s in ("train","val"):
                ax.plot(log.epoch,log[s],label=f"{m} {s}")
    ax.legend()
    ax.set(xlabel="Epoch",ylabel="Cross entropy")
    finish(fig,"loss")
    fig,axes=plt.subplots(len(models),2,figsize=(13,3*len(models)),squeeze=False)
    for row,m in enumerate(models):
        for ax,(host,g) in zip(axes[row],df.groupby("host")):
            g=g.set_index("timestamp")
            ax.plot(g["score_"+m].resample("15min").max(),lw=.7,label="15 min max")
            hits=g[g.label.eq(1)]
            ax.scatter(hits.index,hits["score_"+m],s=4,color="firebrick",label="class 1")
            ax.axhline(limits[m]["threshold"],ls="--",color="gray")
            ax.set_title(f"{m} · {host} · UTC")
            ax.legend()
            ax.tick_params(axis="x",rotation=25)
    finish(fig,"timeline")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    result.events_per_second.plot.bar(ax=axes[0],rot=0)
    axes[0].set_ylabel("Test throughput (events/s)")
    (result.seconds/60).plot.bar(ax=axes[1],rot=0)
    axes[1].set_ylabel("Training time (min)")
    finish(fig,"runtime")

