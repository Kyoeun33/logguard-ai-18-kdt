"""Stream hourly Winlogbeat files. Each committed Parquet shard is reusable."""
import bz2
import hashlib
import ipaddress
import json
import re
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from ._00_source_layout import source_digest

import pyarrow as pa
import pyarrow.parquet as pq

HOSTS = {"client1", "client2"}
FIELDS = "@timestamp host.name event.provider event.code event.action winlog.channel winlog.record_id message process.command_line process.entity_id process.pid process.executable process.parent".split()
COLUMNS = FIELDS + ["event_uid", "host", "source", "line", "normalized", "digest"]
SCHEMA = pa.schema([(c, pa.int64() if c == "line" else pa.string()) for c in COLUMNS])


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def discover(path):
    path = Path(path).resolve()
    if path.is_dir():
        return [(str(path), p.relative_to(path).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                for p in sorted(path.rglob("*")) if p.is_file()]
    if path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            return [(str(path), i.filename, i.file_size, i.CRC) for i in z.infolist() if not i.is_dir()]
    raise FileNotFoundError(f"압축 해제 폴더 또는 ZIP 파일을 지정하세요: {path}")


@contextmanager
def stream(item):
    root, name, *_ = item
    with ExitStack() as stack:
        if Path(root).is_dir():
            raw = stack.enter_context((Path(root) / name).open("rb"))
        else:
            raw = stack.enter_context(stack.enter_context(zipfile.ZipFile(root)).open(name))
        yield stack.enter_context(bz2.BZ2File(raw)) if name.endswith(".bz2") else raw


def get(event, key):
    if key in event:
        return event[key]
    val = event
    for part in key.split("."):
        val = val.get(part) if isinstance(val, dict) else None
    return val


def string(v):
    if v is None:
        return None
    return json.dumps(v, sort_keys=True, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)


def identity(e):
    host = str(get(e, "host.name") or get(e, "winlog.computer_name") or "").lower().split(".")[0]
    fields = [host, get(e, "winlog.channel"), get(e, "winlog.record_id"), get(e, "@timestamp"),
              get(e, "event.provider") or get(e, "winlog.provider_name"), get(e, "event.code") or get(e, "winlog.event_id")]
    if any(v is None or str(v) == "" for v in fields):
        return host, None
    stamp = datetime.fromisoformat(fields[3].replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("시각에 시간대가 없습니다")
    fields[3] = stamp.astimezone(timezone.utc).isoformat(timespec="microseconds")
    key = json.dumps([str(v).casefold() for v in fields], separators=(",", ":"))
    return host, hashlib.sha256(key.encode()).hexdigest()


RULES = [(re.compile(pattern, re.I), token) for pattern, token in [
    (r"\bclient[12](?:\.breach\.local)?\b", "<host>"),
    (r"\{?\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b\}?", "<guid>"),
    (r"\b\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?", "<time>"),
    (r"\b(?:[a-f0-9]{128}|[a-f0-9]{64}|[a-f0-9]{40}|[a-f0-9]{32})\b", "<hash>"),
    (r"(\b(?:\w*ProcessId|PID)\s*[:=]\s*)(?:0x[\da-f]+|\d+)", r"\1<pid>"),
    (r"(\\users\\)[^\\\s]+", r"\1<user>"),
    (r"(\b(?:\w*User(?:Name)?|Account Name):[ \t]*)[^\r\n]+", r"\1<user>"),
    (r"\bS-\d+(?:-\d+){2,}\b", "<sid>")]]
IP = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")


@lru_cache(8192)
def ip_token(value):
    try:
        ip = ipaddress.ip_address(value)
        return "<ip_loopback>" if ip.is_loopback else "<ip_private>" if ip.is_private else "<ip_public>"
    except ValueError:
        return value


def normalize(fields):
    msg = fields.get("message") or ""
    cmd = fields.get("process.command_line") or ""
    if cmd and " ".join(cmd.split()).casefold() not in " ".join(msg.split()).casefold():
        msg += "\nCommandLine: " + cmd
    for pattern, token in RULES:
        msg = pattern.sub(token, msg)
    return " ".join(IP.sub(lambda m: ip_token(m[0]), msg).split())


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def read_labels(path, out):
    entries = discover(path)
    uid_sets = []
    report = {}
    payloads = {}
    for suffix in ("class_1", "class_1_and_2"):
        name = f"clients_1_and_2/malicious_events_{suffix}.jsonl"
        hits = [item for item in entries if item[1].endswith(name)]
        if len(hits) != 1:
            raise ValueError(f"{name} 경로 개수 {len(hits)}")
        keys, hosts, days = set(), Counter(), Counter()
        rows = 0
        with stream(hits[0]) as f:
            for raw in f:
                rows += 1
                e = json.loads(raw)
                host, uid = identity(e)
                if host not in HOSTS or not uid or uid in keys:
                    raise ValueError(f"라벨 키 누락/중복 또는 대상 외 호스트: {name}:{rows}")
                keys.add(uid)
                digest = fingerprint(e)
                if uid in payloads and payloads[uid][0] != digest:
                    raise ValueError("동일 라벨 키의 원문 충돌")
                payloads[uid] = (digest, e["@timestamp"], host)
                hosts[get(e,"host.name")] += 1
                days[e["@timestamp"][:10]] += 1
        uid_sets.append(keys)
        report[suffix] = dict(rows=rows, hosts=hosts, dates=days, file=hits[0])
    first, all_ids = uid_sets
    report.update(subset=first <= all_ids, class_2=len(all_ids-first),
                  delta_from_reference=[len(first)-9566,len(all_ids)-10593,len(all_ids-first)-1027])
    save(out / "label_inventory.json", report)
    if not first <= all_ids:
        raise ValueError("class 1 포함 관계 위반")
    return [(k, 1 if k in first else 2, *payloads[k]) for k in sorted(all_ids)]


def ingest_one(args):
    item, folder, version = args
    folder = Path(folder)
    stem = fingerprint([item, version])[:32]
    dst = folder / (stem + ".parquet")
    log = folder / (stem + ".json")
    if log.exists() and dst.exists():
        return str(dst)
    tmp = dst.with_suffix(".partial")
    counters, hosts = Counter(), Counter()
    batch = []
    with pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as writer, stream(item) as f:
        for line, raw in enumerate(f, 1):
            counters["rows"] += 1
            try:
                e = json.loads(raw)
                host, uid = identity(e)
            except (ValueError, TypeError, AttributeError):
                counters["invalid_json_or_schema"] += 1
                continue
            hosts[str(get(e, "host.name"))] += 1
            if host not in HOSTS:
                counters["outside_hosts"] += 1
                continue
            if not uid:
                counters["incomplete_key"] += 1
                continue
            row = {k: string(get(e,k)) for k in FIELDS}
            row.update(event_uid=uid, host=host, source=item[1], line=line, normalized=normalize(row),
                       digest=hashlib.sha256(raw.rstrip(b"\r\n")).hexdigest())
            batch.append(row)
            if len(batch) >= 2048:
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
    tmp.replace(dst)
    save(log, dict(input=item,counts=counters,host_spellings=hosts))
    return str(dst)


def prepare(raw, labels, out, workers=4, subset=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    folder = out / "shards"
    folder.mkdir(exist_ok=True)
    files = [i for i in discover(raw) if i[1].lower().endswith((".jsonl", ".jsonl.bz2", ".ndjson")) and "malicious_events" not in i[1]]
    if not files:
        raise ValueError("Winlogbeat JSONL / JSONL.BZ2 파일이 없습니다")
    version = source_digest(Path(__file__))
    save(out / "inventory.json",dict(files=files, version=version))
    label_rows = read_labels(labels, out)
    if subset is not None:
        files = subset(files)
    tasks = [(i,str(folder),version) for i in sorted(files,key=lambda x:x[2])]
    with ProcessPoolExecutor(workers) as pool:
        paths = list(pool.map(ingest_one,tasks))
    return paths, label_rows

