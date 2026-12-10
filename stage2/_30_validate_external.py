"""Evaluate saved A/B models on explicitly annotated external attack events."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src._01_ingest import normalize
from ._22_build_features import transform


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def annotations(root):
    rows, missing_tests, input_hashes = [], [], {}
    marker = re.compile(r"(?m)^(Atomic Test #[^\r\n]+|Log\d+[ \t]*)\r?$")
    for path in sorted((root / "TTP_malicious_logs(Ground-Truth)").glob("*_malicious_logs(GT).txt")):
        input_hashes[str(path)] = digest(path)
        technique = path.name.split("_malicious")[0].replace("_", ".")
        text = path.read_text(encoding="utf-8-sig")
        boundaries = list(marker.finditer(text))
        scenario = ""
        for index, match in enumerate(boundaries):
            end = boundaries[index + 1].start() if index + 1 < len(boundaries) else len(text)
            body = text[match.end():end].strip()
            token = match[1].strip()
            if token.startswith("Atomic Test"):
                scenario = token
                if re.search(r"(?im)^not found\s*$", body):
                    missing_tests.append(dict(technique=technique, scenario=scenario, source=str(path)))
                continue
            metadata, separator, message = body.partition("Message=")
            if not separator:
                raise ValueError(f"Missing event Message: {path.name} {token}")
            fields = dict(re.findall(r"(?m)^(\w+)=(.*)$", metadata))
            for required in ("LogName", "EventCode", "ComputerName", "RecordNumber", "SourceName"):
                if required not in fields:
                    raise ValueError(f"Missing {required}: {path.name} {token}")
            rows.append(dict(
                annotation_id=f"{path.name}:{index}", technique=technique,
                scenario=scenario, log=token, annotation_source=str(path),
                record_id=int(fields["RecordNumber"].strip()),
                code=fields["EventCode"].strip(), channel=fields["LogName"].strip(),
                host=fields["ComputerName"].strip(), provider=fields["SourceName"].strip(),
                displayed_time=metadata.splitlines()[0].strip(), message=message.strip(),
            ))
    if not rows:
        raise ValueError("No explicit attack annotations found")
    return rows, missing_tests, input_hashes


def event_key(row):
    return (row["technique"], row["host"].casefold(), row["channel"].casefold(),
            str(row["code"]), int(row["record_id"]))


def read_candidates(path):
    candidates = defaultdict(dict)
    namespace = {"e": "http://schemas.microsoft.com/win/2004/08/events/event"}
    for line in path.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        event = ET.fromstring(row["xml"])
        system = event.find("e:System", namespace)
        def field(name):
            return system.find(f"e:{name}", namespace)
        data = {item.get("Name"): item.text or ""
                for item in event.findall("e:EventData/e:Data", namespace)}
        candidate = dict(
            technique=row["technique"], host=field("Computer").text,
            channel=field("Channel").text, code=field("EventID").text,
            record_id=int(field("EventRecordID").text),
            provider=field("Provider").get("Name"),
            timestamp=field("TimeCreated").get("SystemTime"),
            executable=data.get("Image", ""), command_line=data.get("CommandLine", ""),
            source=row["source"], xml_sha256=hashlib.sha256(row["xml"].encode()).hexdigest(),
        )
        candidates[event_key(candidate)][candidate["xml_sha256"]] = candidate
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, model_run, output = args.input.resolve(), args.model_run.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Read-only fingerprints protect all original result files, including current C state.
    original_hashes = {str(path): digest(path) for path in model_run.rglob("*")
                       if path.is_file() and path.suffix != ".lock"}
    targets, missing_tests, source_hashes = annotations(root)
    write_json(output / "ground_truth.json", targets)
    write_json(output / "not_found_tests.json", missing_tests)
    exporter = Path(__file__).with_name("_export_external_evtx.ps1")
    command = "& {\n" + exporter.read_text(encoding="utf8") + "\n}"
    for name, value in (("InputRoot", root), ("Targets", output / "ground_truth.json"),
                        ("OutputFile", output / "evtx_matches.jsonl")):
        command += f" -{name} '" + str(value).replace("'", "''") + "'"
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", command], check=True)
    candidates = read_candidates(output / "evtx_matches.jsonl")
    matched, unmatched, unique_events = [], [], {}
    for annotation in targets:
        options = list(candidates.get(event_key(annotation), {}).values())
        if len(options) != 1:
            unmatched.append(dict(**annotation, reason="not_in_evtx" if not options else "ambiguous_evtx", candidates=len(options)))
            continue
        event = options[0]
        if event["provider"].casefold() != annotation["provider"].casefold():
            unmatched.append(dict(**annotation, reason="provider_mismatch", candidates=1))
            continue
        # The supplied GT contains rendered event Message text. Keep scenario titles out of features.
        event = dict(event, message=annotation["message"])
        event["text"] = normalize({"message": event["message"], "process.command_line": event["command_line"]})
        event["event_uid"] = hashlib.sha256(json.dumps(event_key(event)).encode()).hexdigest()
        previous = unique_events.get(event["event_uid"])
        if previous is not None and previous["text"] != event["text"]:
            raise ValueError(f"Conflicting annotation messages for {event['event_uid']}")
        unique_events[event["event_uid"]] = event
        matched.append(dict(**annotation, event_uid=event["event_uid"], evtx_timestamp=event["timestamp"], evtx_source=event["source"]))
    write_json(output / "unmatched_annotations.json", unmatched)
    write_json(output / "matched_annotations.json", matched)
    if not unique_events:
        raise ValueError("No unambiguous GT events matched original EVTX")
    frame = pd.DataFrame(unique_events.values())
    frame.to_parquet(output / "matched_attack_events.parquet", index=False)
    summary = dict(
        created_at=datetime.now(timezone.utc).isoformat(),
        model_run=str(model_run), input_root=str(root),
        annotation_count=len(targets), matched_annotations=len(matched),
        unmatched_annotations=len(unmatched), unique_matched_attack_events=len(frame),
        tests_marked_not_found=len(missing_tests), models={},
        scope="Explicitly annotated attacks matched to original EVTX; all other events remain unlabeled",
        message_source="Rendered event Message from GT text; structural fields, Image and CommandLine from EVTX",
        unavailable_metrics=["precision", "F1", "FPR", "ROC_AUC", "AP"],
        input_hashes=source_hashes,
        script_hashes={str(path): digest(path) for path in (Path(__file__), exporter)},
    )
    for name in ("A", "B"):
        folder = model_run / name
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
        fit = json.loads((folder / "fit.json").read_text(encoding="utf8"))
        features = joblib.load(folder / "features.joblib")
        booster = xgb.Booster(params={"nthread": 1, "device": "cpu"})
        booster.load_model(bytearray((folder / "model.ubj").read_bytes()))
        matrix = transform(frame, features)
        scores = booster.predict(xgb.DMatrix(matrix, nthread=1), iteration_range=(0, fit["best_round"]))
        predicted = scores.astype("float64") >= metrics["threshold"]
        predictions = frame[["event_uid", "technique", "host", "channel", "code", "record_id", "timestamp"]].copy()
        predictions["score"] = scores
        predictions["detected"] = predicted
        predictions.to_csv(output / f"{name}_attack_predictions.csv", index=False, encoding="utf-8-sig")
        annotations_frame = pd.DataFrame(matched).merge(predictions[["event_uid", "score", "detected"]], on="event_uid", validate="many_to_one")
        annotations_frame.to_csv(output / f"{name}_annotation_predictions.csv", index=False, encoding="utf-8-sig")
        groups = predictions.groupby("technique").agg(attack_events=("detected", "size"), detected=("detected", "sum"))
        groups["recall"] = groups.detected / groups.attack_events
        groups.to_csv(output / f"{name}_by_technique.csv", encoding="utf-8-sig")
        tp = int(predicted.sum())
        summary["models"][name] = dict(
            TP=tp, FN=len(frame)-tp, recall=tp/len(frame), threshold=metrics["threshold"],
            best_round=fit["best_round"], score_min=float(scores.min()), score_max=float(scores.max()),
            annotation_TP=int(annotations_frame.detected.sum()),
            annotation_count=len(annotations_frame),
            zero_feature_rows=int(np.sum(np.diff(matrix.indptr) == 0)),
        )
    changed = [path for path, checksum in original_hashes.items() if digest(Path(path)) != checksum]
    summary["original_results_unchanged"] = not changed
    write_json(output / "summary.json", summary)
    if changed:
        raise RuntimeError(f"Original result files changed during evaluation: {changed}")
    print(json.dumps({key: value for key, value in summary.items() if key not in ("input_hashes", "script_hashes")}, ensure_ascii=False, indent=2))
    print(f"Saved external validation to {output}")


if __name__ == "__main__":
    main()
