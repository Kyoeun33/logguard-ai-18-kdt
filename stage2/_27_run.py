"""Run only the supervised Phase 2 experiment."""
import argparse
import hashlib
import importlib.metadata
from pathlib import Path
from filelock import FileLock
from src._01_ingest import fingerprint, save
from ._20_audit_and_groups import read
from ._21_prepare_splits import prepare
from ._26_evaluate import evaluate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("config/experiment_2nd.json"))
    parser.add_argument("--models",nargs="+",choices=["A","B","C"],default=["A","B","C"])
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--rerun",action="store_true",help="선택 모델을 새 실행 ID에서 다시 학습")
    args=parser.parse_args()
    cfg=read(args.config)
    root=Path(__file__).resolve().parents[1]
    prepared=(root/cfg["prepared"]).resolve()
    outputs=root/cfg["output"]
    dependencies={}
    for name in ("duckdb","pyarrow","pandas","numpy","scipy","scikit-learn","xgboost","torch","transformers"):
        try:
            dependencies[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name]=None
    source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
    prep_reports={name:fingerprint(read(prepared/name)) for name in
                 ("inventory.json","data_quality_report.json","label_matching_report.json","experiment_config.json")}
    info=dict(config=cfg,phase1=prep_reports,code=source,versions=dependencies)
    run_id="supervised_"+fingerprint(info)[:16]
    if args.rerun:
        from datetime import datetime, timezone
        run_id+="_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    out=outputs/run_id
    out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out/"run.lock"),timeout=0):
        save(out/"experiment.json",dict(id=run_id,**info))
        print("2차 실행 폴더",out,flush=True)
        prepare(prepared,out,cfg)
        save(outputs/"latest.json",dict(experiment_id=run_id))
        if args.prepare_only:
            return
        failures=[]
        for model in dict.fromkeys(args.models):
            folder=out/model
            if (folder/"metrics.json").exists():
                print(model,"기존 완료 결과 사용",flush=True)
                continue
            try:
                folder.mkdir(exist_ok=True)
                with FileLock(str(folder/"run.lock"),timeout=0):
                    print(model,"학습 또는 평가 시작",flush=True)
                    if not (folder/"fit.json").is_file():
                        if model=="A":
                            from ._23_train_xgboost import train
                            train(out,cfg)
                        elif model=="B":
                            from ._24_train_tfidf_xgboost import train_tfidf
                            train_tfidf(out,cfg)
                        else:
                            from ._25_train_securebert import train_securebert
                            train_securebert(out,cfg)
                    evaluate(out,cfg,model)
            except Exception as exc:
                failures.append(model)
                import traceback
                traceback.print_exc()
                save(out/f"{model}_error.json",dict(error=str(exc)))
        digests={read(p)["test_uid_sha256"] for p in out.glob("*/metrics.json")}
        if len(digests)>1:
            raise ValueError("모델 간 test UID 해시 불일치")
        if failures:
            raise SystemExit(f"실패 모델: {', '.join(failures)}. 완료 모델 결과는 실행 폴더에 있습니다.")


if __name__=="__main__":
    main()

