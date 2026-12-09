"""One experiment directory per data, code, dependency and configuration fingerprint."""
import hashlib
import importlib.metadata as md
import json
import platform
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from ._00_source_layout import source_digest, source_files, source_name

from ._01_ingest import discover, fingerprint, prepare, save
from ._02_preprocess import audit, encode, fit_templates

PACKAGES = "duckdb numpy pandas pyarrow torch scikit-learn matplotlib nltk joblib nbformat".split()


def experiment(cache,labels,cfg):
    cache=Path(cache)
    inventory=json.loads((cache/"inventory.json").read_text(encoding="utf8"))
    code={source_name(p,Path(__file__).parent):source_digest(p)
          for p in source_files(Path(__file__).parent)}
    info=dict(settings=cfg,manifest=fingerprint(inventory),labels=discover(labels),code=code,
              versions={p:md.version(p) for p in PACKAGES},python=platform.python_version(),
              start_evidence="D1_H0_2024-12-23T00_winlogbeat_F1; UTC interpretation of provider hourly UTC logs",
              iforest=dict(n_estimators=100,max_samples="auto",contamination="auto",reservoir=65536),
              dlce=dict(context=5,negative=5,epochs=3,lr=.01,template_weights="train template IDF"),
              windows=dict(history=39,sequence=20,stride=1),hidden=128,layers_per_branch=2)
    # The previous layout fingerprinted training and reporting code as well.
    # Check the original inputs, parser, dependencies and preprocessing settings
    # before reusing a finished cache from that implementation.
    relevant = ["ingest.py","preprocess.py","vendor/loganomaly/ft_tree.py","vendor/loganomaly/log_formatter.py"]
    def prep_signature(record):
        return fingerprint([record["manifest"],record["labels"],record["python"],
            {k:record["versions"][k] for k in ("numpy","pandas","pyarrow","duckdb")},
            {k:record["code"][k] for k in relevant},
            {k:record["settings"][k] for k in ("start","window","stride","sample_per_group")}])
    signature=prep_signature(info)
    for marker in sorted(cache.glob("run_*/preprocessing_complete.json")):
        legacy=json.loads((marker.parent/"experiment_config.json").read_text(encoding="utf8"))
        if legacy["code"]["workflow.py"]=="3a92621ff973c8cde1d9083c94ef6346f22eb539dbf4c23f2a0d1d16ba86e106" and prep_signature(legacy)==signature:
            return marker.parent
    out=cache/("prepared_"+fingerprint([signature,code["workflow.py"]])[:16])
    out.mkdir(exist_ok=True)
    if not (out/"experiment_config.json").exists():
        save(out/"experiment_config.json",info)
    return out


def preprocess(raw,labels,cache,cfg,workers=8):
    if cfg["window"]!=20 or cfg["stride"]!=1:
        raise ValueError("이 비교는 공통 20개 입력과 stride 1로 고정합니다")
    paths,label_rows=prepare(raw,labels,cache,workers)
    inventory=json.loads((Path(cache)/"inventory.json").read_text(encoding="utf8"))
    hourly = [re.search(r"(?:^|/)D(\d+)_H(\d+)_(\d{4}-\d{2}-\d{2}T\d{2})_winlogbeat_",i[1])
              for i in inventory["files"]]
    if any(hourly):
        start=datetime.fromisoformat(cfg["start"]).astimezone(timezone.utc)
        slots=set()
        for match in hourly:
            if not match:
                raise ValueError("배포 시간 파일과 다른 원본이 섞여 있습니다")
            day,hour,stamp=match.groups()
            slot=(int(day)-1)*24+int(hour)
            if (start+timedelta(hours=slot)).strftime("%Y-%m-%dT%H")!=stamp or slot in slots:
                raise ValueError("시간 파일명, 수집 시작 설정 또는 중복 배포본을 확인하세요")
            slots.add(slot)
        if slots!=set(range(28*24)):
            raise ValueError("4주 수집 파일 일부가 없습니다. 빈 시간 파일도 포함하세요")
    out=experiment(cache,labels,cfg)
    if not (out/"preprocessing_complete.json").exists():
        # Audit uses the same inventory as the shards.
        save(out/"inventory.json",json.loads((Path(cache)/"inventory.json").read_text(encoding="utf8")))
        db=audit(paths,label_rows,out,cfg["start"],verify_label_payloads=True)
        templates=fit_templates(db,out,cfg["sample_per_group"])
        encode(db,out,templates)
        examples=db.execute("""select category,message,normalized from events where split='train'
            using sample reservoir(128 rows) repeatable(42)""").df()
        from ._02_preprocess import Matcher,tokens
        matcher=Matcher(templates)
        examples["template_id"]=[matcher.match(c,tokens(t)) for c,t in zip(examples.category,examples.normalized)]
        examples["template"]=[" ".join(templates[i-1][1]) if i else "<OOV>" for i in examples.template_id]
        def lost(row):
            opts=set(re.findall(r"(?<!\S)(?:--?|/)[\w-]+",row.normalized.casefold()))
            return " ".join(sorted(opts-set(row.template.split())))
        examples["missing_options"]=examples.apply(lost,axis=1)
        examples.to_parquet(out/"template_review.parquet",index=False)
        db.close()
        save(out/"preprocessing_complete.json",dict(templates=len(templates),partitions=6))
    return out



