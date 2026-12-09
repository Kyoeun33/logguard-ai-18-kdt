"""Read-only contract shared by the pipeline publisher and comparison notebook."""
import json
import re
from pathlib import Path

MODELS = ("A","B","C")
FIGURES = ("confusion","precision_recall","false_alerts","loss","runtime","timeline")
REQUIRED = ("experiment_config.json","label_matching_report.json","input_validation.json",
            "model_comparison.csv","event_predictions.parquet","alerts.parquet","thresholds.json",
            "A_history.csv","C_history.csv","supplementary.csv","test_population.json","cases.parquet",
            *(name+".png" for name in FIGURES))


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def open_result(root,experiment_id=None):
    root=Path(root)
    if experiment_id is None and (root/"latest.json").is_file():
        experiment_id=read_json(root/"latest.json")["experiment_id"]
    if experiment_id is None:
        return None,list(REQUIRED)
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",experiment_id):
        raise ValueError("실험 ID 형식 오류")
    out=root/experiment_id
    missing=[name for name in REQUIRED if not (out/name).is_file()]
    marker=out/"results_complete.json"
    if not marker.is_file():
        missing.append(marker.name)
    else:
        manifest=read_json(marker)
        if manifest["experiment_id"]!=experiment_id:
            raise ValueError("결과 manifest의 실험 ID 불일치")
        for name in REQUIRED:
            if name not in missing and (out/name).stat().st_size!=manifest["files"].get(name):
                raise ValueError(f"결과 파일 크기 또는 manifest 불일치: {name}")
    config=out/"experiment_config.json"
    if config.is_file() and read_json(config)["experiment_id"]!=experiment_id:
        raise ValueError("실험 설정의 ID 불일치")
    return out,missing

