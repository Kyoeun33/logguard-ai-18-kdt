"""DEDALE preparation -> normal-only training -> calibration -> fixed test evaluation."""
import argparse
import hashlib
import shutil
from pathlib import Path
from src._00_source_layout import source_digest, source_files, source_name
from filelock import FileLock
from src._01_ingest import fingerprint, save
from src._08_result_files import MODELS, REQUIRED, open_result, read_json
from src._03_workflow import PACKAGES, preprocess
from src._04_validation import verify_inputs


def run_metadata(prepared,cfg):
    from importlib.metadata import version
    import platform
    prep=read_json(prepared/"experiment_config.json")
    files=[Path(__file__),*source_files(Path(__file__).parent/"src")]
    code={source_name(p,Path(__file__).parent):source_digest(p) for p in files}
    inventory=read_json(prepared/"inventory.json")
    info=dict(preparation_id=prepared.name,prepared_config_digest=fingerprint(prep),
              raw_input=inventory["files"][0][0],labels_input=prep["labels"][0][0],
              input_manifest_digest=prep["manifest"],
              settings=cfg,code=code,python=platform.python_version(),versions={p:version(p) for p in PACKAGES},
              models=list(MODELS),iforest=prep["iforest"],dlce=prep["dlce"],windows=prep["windows"],
              hidden=128,layers_per_branch=2,start_evidence=prep["start_evidence"])
    info["experiment_id"]="logguard_"+fingerprint(info)[:16]
    return info


def case_examples(out,prepared,predictions):
    import duckdb
    import pandas as pd
    candidates=[]
    for m in MODELS:
        for truth,flag,case in ((1,True,"TP"),(1,False,"FN"),(0,True,"FP")):
            mask=predictions.label.eq(truth) & predictions["pred_"+m].eq(flag)
            index=predictions.loc[mask,"score_"+m].nlargest(2).index
            sample=predictions.loc[index,["event_uid","host","timestamp","label","score_"+m]]
            candidates.append(sample.rename(columns={"score_"+m:"score"}).assign(model=m,kind=case))
    cases=pd.concat(candidates,ignore_index=True)
    inventory=read_json(prepared/"inventory.json")
    paths=[str(prepared.parent/"shards"/(fingerprint([item,inventory["version"]])[:32]+".parquet"))
           for item in inventory["files"]]
    with duckdb.connect() as conn:
        conn.register("cases",cases)
        conn.read_parquet(paths).create_view("raw")
        sample=conn.sql("""select cases.*,source,line,left(message,600) as message from cases
                    join raw using(event_uid) qualify row_number() over
                    (partition by model,kind,event_uid order by source,line)=1 order by model,kind,score desc""").df()
    sample.to_parquet(out/"cases.parquet",index=False)


def run(spec,base,prepare_only):
    cfg=spec["settings"]
    cache=base/spec["cache"]
    results=base/spec["results"]
    prepared=preprocess(base/spec["raw"],base/spec["labels"],cache,cfg,spec["workers"])
    info=run_metadata(prepared,cfg)
    eid=info["experiment_id"]
    out=results/eid
    out.mkdir(parents=True,exist_ok=True)
    if not (out/"experiment_config.json").exists():
        save(out/"experiment_config.json",info)
    elif read_json(out/"experiment_config.json")!=info:
        raise ValueError("기존 실행 설정과 충돌")
    save(results/"latest.json",{"experiment_id":eid})
    if (out/"results_complete.json").is_file():
        _,missing=open_result(results,eid)
        if missing:
            raise ValueError(f"완료된 실행 파일 누락: {missing}")
        print("기존 완료 결과 재사용",out)
        return out
    if not (out/"data_quality_report.json").exists():
        quality=read_json(prepared/"data_quality_report.json")
        quality["source_rows"].setdefault("invalid_json_or_schema",0)
        quality["source_rows"].setdefault("incomplete_key",0)
        save(out/"data_quality_report.json",quality)
    for name in ("label_matching_report.json","template_review.parquet"):
        if not (out/name).exists():
            shutil.copyfile(prepared/name,out/name)
    validation=out/"input_validation.json"
    if not validation.exists():
        matching=read_json(out/"label_matching_report.json")
        save(validation,verify_inputs(prepared,cfg,matching["deduplicated_splits"]))
    print("준비된 전처리",prepared,"실험 결과",out,flush=True)
    if prepare_only:
        return out

    import nltk
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    from src._07_evaluate import calibrate,evaluate,figures
    from src._06_models import fit,score
    from src._05_semantic import train_semantics
    nltk.data.path.insert(0,str((cache/"nltk_data").resolve()))
    if not (out/"semantic.npz").is_file():
        train_semantics(read_json(prepared/"templates.json"),out,cfg["seed"],cfg["dim"])
    for model in MODELS:
        print(model,fit(out,model,cfg,prepared),flush=True)
    if not (out/"thresholds.json").is_file():
        limits={}
        for model in MODELS:
            path=out/f"{model}_val_scores.parquet"
            if not path.is_file():
                score(out,model,"val",cfg,prepared)
            frame=pd.read_parquet(path,columns=["host","ts_us","label","score_"+model])
            limits[model]=calibrate(frame,model,cfg)
        save(out/"thresholds.json",limits)
    limits=read_json(out/"thresholds.json")
    predictions,comparison=evaluate(out,cfg,MODELS,limits,prepared)
    case_examples(out,prepared,predictions)
    figures(out,predictions,comparison,limits,show=False)
    sizes={name:(out/name).stat().st_size for name in REQUIRED}
    save(out/"results_complete.json",dict(experiment_id=eid,files=sizes))
    _,missing=open_result(results,eid)
    if missing:
        raise RuntimeError(str(missing))
    print("평가 완료",out)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("config/experiment.json"))
    parser.add_argument("--preprocess-only",action="store_true",help="전처리와 모델 입력 검증까지만 실행")
    args=parser.parse_args()
    settings=read_json(args.config)
    root=Path(__file__).resolve().parent
    cache_dir=root/settings["cache"]
    cache_dir.mkdir(exist_ok=True,parents=True)
    with FileLock(str(cache_dir/"pipeline.lock"),timeout=0):
        run(settings,root,args.preprocess_only)

