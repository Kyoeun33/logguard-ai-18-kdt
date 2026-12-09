"""Global audit, frozen train-only FT-Tree and time-ordered, disk-backed inputs."""
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa

from ._01_ingest import FIELDS, save, fingerprint, stream
sys.path.insert(0, str(Path(__file__).parent / "vendor" / "loganomaly"))
from ft_tree import Tree


def quote(path):
    return "'" + str(path).replace("'", "''") + "'"


def bounds(start):
    t = datetime.fromisoformat(start)
    if t.tzinfo is None:
        raise ValueError("UTC offset 필요")
    return [t + timedelta(days=n) for n in (0,11.2,14,28)]


def replay_evidence(task):
    item, locators, cache = task
    key = fingerprint([item, sorted(locators.items()),"canonical-json-minus-collector-v1"])
    stored = cache/(key+".json")
    if stored.exists():
        return json.loads(stored.read_text(encoding="utf8"))
    results = []
    with stream(item) as raw:
        for line, data in enumerate(raw,1):
            uid = locators.pop(line,None)
            if uid:
                event = json.loads(data)
                complete = fingerprint(event)
                event.get("agent",{}).pop("ephemeral_id",None)
                event.get("event",{}).pop("created",None)
                results.append((uid,fingerprint(event),complete))
            if not locators:
                break
    if locators:
        raise ValueError("원본에서 재수집 후보 줄을 찾을 수 없습니다")
    save(stored,results)
    return results


def audit(paths, labels, out, start, verify_label_payloads=False):
    out = Path(out)
    inv = json.loads((out / "inventory.json").read_text(encoding="utf8"))
    expected = {fingerprint([item,inv["version"]])[:32] for item in inv["files"]}
    if {Path(p).stem for p in paths} != expected:
        raise ValueError("시간 파일 캐시가 완전하지 않습니다. prepare 전체 실행 필요")
    db = duckdb.connect()
    db.execute("SET TimeZone='UTC'")
    db.execute("SET memory_limit='3GB'")
    db.execute("SET threads=4")
    db.execute("SET temp_directory=" + quote(out / "duckdb_tmp"))
    db.read_parquet(paths).create_view("raw")
    sums, hosts = Counter(), Counter()
    for p in paths:
        meta = json.loads(Path(p).with_suffix(".json").read_text(encoding="utf8"))
        sums.update(meta["counts"])
        hosts.update(meta["host_spellings"])
    def rows(query):
        return db.execute(query).df().to_dict("records")
    fields = ",".join(f"""avg(("{k}" is null or "{k}"='')::INT) as "{k}" """ for k in FIELDS)
    quality = dict(files=len(paths), source_rows=sums, host_spellings=hosts,
        by_date=rows("""select host,left("@timestamp",10) as day,count(*) n from raw group by all order by all"""),
        by_structure=rows('select "event.provider","winlog.channel","event.code", count(*) n from raw group by all order by n desc'),
        missing_rates=rows("select "+fields+" from raw")[0],
        period=rows('select min("@timestamp") first_event,max("@timestamp") last_event from raw')[0])
    db.execute("""create temp table dup_ids as select event_uid, count(*) n
        from raw group by event_uid having count(*)>1""")
    db.execute("""create temp table repeated as select event_uid,max(n) n,
        count(distinct digest) variants,min(source) keep_source from raw join dup_ids using(event_uid) group by event_uid""")
    quality["duplicates"],quality["conflicting_keys"] = db.execute(
        "select coalesce(sum(n-1),0), count(*) filter(where variants>1) from repeated").fetchall()[0]
    quality["different_raw_bytes_keys"] = quality["conflicting_keys"]
    label_table = pa.table(dict(zip(("event_uid","label","label_digest","label_time","label_host"),zip(*labels))))
    db.register("label_table",label_table)
    db.execute("create temp table labels as select * from label_table")
    payload_match = set()
    expected_digest = {row[0]:row[2] for row in labels}
    if quality["conflicting_keys"] or verify_label_payloads:
        lookup = {item[1]:item for item in inv["files"]}
        locators = defaultdict(dict)
        for uid,src,line in db.execute("""select event_uid,source,line from raw
                join repeated using(event_uid) where variants>1""").fetchall():
            locators[src][line] = uid
        if verify_label_payloads:
            for uid,src,line in db.execute("select event_uid,source,line from raw join labels using(event_uid)").fetchall():
                locators[src][line] = uid
        evidence = defaultdict(set)
        cache = Path(paths[0]).parent.parent/"payload_checks"
        cache.mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=6) as pool:
            for results in pool.map(replay_evidence, [(lookup[src],lines,cache) for src,lines in locators.items()]):
                for uid,digest,complete in results:
                    evidence[uid].add(digest)
                    if expected_digest.get(uid)==complete:
                        payload_match.add(uid)
        conflicts = [k for k,v in evidence.items() if len(v)>1]
        quality["conflicting_keys"] = len(conflicts)
        quality["conflict_examples"] = conflicts[:30]
        quality["collector_replay_keys"] = quality["different_raw_bytes_keys"]-len(conflicts)
    save(out/"data_quality_report.json",quality)
    b = bounds(start)
    boundary = [quote(x.isoformat())+"::timestamptz" for x in b]
    interval = "case " + " ".join(f"when ts>={a} and ts<{z} then '{s}'" for a,z,s in zip(boundary,boundary[1:],("train","val","test"))) + " else 'outside' end"
    db.execute(f'''create temp view staged as select r.*, "@timestamp"::timestamptz ts, {interval} split, l.label
                   from raw r left join labels l using(event_uid)''')
    misses = rows("""select label,event_uid,label_host,label_time,'복합키와 일치하는 원본 없음' reason
                     from labels anti join raw using(event_uid)""")
    contamination = rows("select split,label,count(*) n from staged where label is not null and split!='test' group by all")
    freq = Counter(r[1] for r in labels)
    missing = Counter(r["label"] for r in misses)
    match = dict(unmatched=misses, rates={k:1-missing[k]/n for k,n in freq.items()},
                 counts=freq, contamination=contamination, boundaries=[t.isoformat() for t in b],
                 splits=rows("select split,host,count(*) n from staged group by all order by all"))
    unmatched_payloads = sorted(expected_digest.keys()-payload_match) if verify_label_payloads else []
    match.update(full_json_checked=verify_label_payloads,exact_json_matches=len(payload_match),
                 unmatched_full_json=unmatched_payloads)
    save(out/"label_matching_report.json",match)
    if misses or unmatched_payloads or contamination or quality["conflicting_keys"] or sums["invalid_json_or_schema"] or sums["incomplete_key"]:
        raise ValueError("학습 중단. data_quality_report.json 및 label_matching_report.json 확인")
    available = {(r["split"],r["host"]) for r in match["splits"] if r["n"]>=40}
    if not all((s,h) in available for s in ("train","val","test") for h in ("client1","client2")):
        raise ValueError("각 PC의 각 분할에 최소 40개 이벤트가 필요합니다")
    # Repeated identical records keep exactly one source locator.
    db.execute("""create temp table keep as select event_uid,min(line) ln from raw
        join repeated using(event_uid) where source=keep_source group by event_uid""")
    db.execute("""create temp view events as select s.* exclude(label),coalesce(label,0) label,
        to_json(list_value("event.provider","winlog.channel","event.code"))::varchar category
        from staged s left join repeated r using(event_uid) left join keep k using(event_uid)
        where split!='outside' and (r.event_uid is null or (source=keep_source and line=ln))""")
    match["deduplicated_splits"] = rows("select host,split,label,count(*) n from events group by all order by all")
    save(out/"label_matching_report.json",match)
    return db


def tokens(text):
    return text.casefold().split() or ["<empty>"]


def fit_templates(db, out, sample_per_group=256):
    # Fixed, deterministic, bounded training sample per Windows schema.
    groups = db.execute("""select category,min_by(normalized,hash(event_uid),?) samples
        from events where split='train' group by category order by category""",[sample_per_group]).fetchall()
    templates = []
    for cat, sample in groups:
        docs = [tokens(s) for s in sample]
        freq = Counter(w for words in docs for w in words)
        tree = Tree(cat)
        for words in docs:
            ranked = sorted(set(words),key=lambda w:(freq[w],w),reverse=True)[:96]
            for i,w in enumerate(ranked):
                if not tree.insert_node(ranked[:i],w,{"leaf_num":10,"NO_CUTTING":0},int(i==len(ranked)-1)):
                    # Existing nodes also return False; pruning stops only when path is gone.
                    if tree.search_path(ranked[:i+1]) is None:
                        break
        def visit(node, prefix):
            if prefix and (node.is_end_node or not node.get_children()):
                templates.append((cat,prefix))
            for child in node.get_children():
                visit(child,prefix+[child.get_data()])
        visit(tree._head,[])
    save(Path(out)/"templates.json",templates)
    return templates


class Matcher:
    def __init__(self, templates):
        self.roots = defaultdict(dict)
        for index,(cat,words) in enumerate(templates,1):
            branch = self.roots[cat]
            for w in words:
                branch = branch.setdefault(w,{})
            branch[None] = index

    def match(self, cat, words):
        bag = set(words)
        best = (0,0)
        stack = [(self.roots.get(cat,{}),0)]
        while stack:
            node,depth = stack.pop()
            if None in node:
                best = max(best,(depth,node[None]))
            for w in node.keys() & bag:
                stack.append((node[w],depth+1))
        return best[1]


def encode(db, out, templates):
    """Persist aligned row groups. OOV text stays on disk for optional A mapping."""
    import pyarrow.parquet as pq
    out = Path(out)
    matcher = Matcher(templates)
    cats = {c:i+1 for i,c in enumerate(sorted({c for c,_ in templates}))}
    save(out/"categories.json",cats)
    @lru_cache(16384)
    def identify(cat,text):
        return matcher.match(cat,tokens(text))

    # Sort within actual UTC hours, never millions of variable-length messages at once.
    hourly = out/"hourly_inputs"
    db.execute("set threads=1")
    db.execute("set preserve_insertion_order=false")
    db.execute("set partitioned_write_max_open_files=12")
    db.execute("""copy (select event_uid,epoch_us(ts) ts_us,source,line,label,category,normalized,
        split,host,strftime(ts,'%Y%m%d%H') utc_hour from events) to """ + quote(hourly) +
        " (format parquet, partition_by(split,host,utc_hour), overwrite_or_ignore, compression zstd)")
    for split in ("train","val","test"):
        for host in ("client1","client2"):
            path = out/f"{split}_{host}.parquet"
            def ordered_batches():
                for hour in sorted((hourly/f"split={split}"/f"host={host}").glob("utc_hour=*")):
                    source = quote(hour/"*.parquet")
                    yield from db.sql(f"""select event_uid,ts_us,label,category,normalized
                        from read_parquet({source}) order by ts_us,source,line""").to_arrow_reader(4096)
            pos = 0
            writer = None
            try:
                for batch in ordered_batches():
                    data = batch.to_pydict()
                    cats_raw = data.pop("category")
                    texts = data.pop("normalized")
                    ids = [identify(c,t) for c,t in zip(cats_raw,texts)]
                    data.update(template_id=ids,category_id=[cats.get(c,0) for c in cats_raw],
                                target_index=np.arange(pos,pos+len(ids)),
                                sequence_start=np.arange(pos,pos+len(ids))-20,
                                quantity_start=np.arange(pos,pos+len(ids))-39,
                                oov_text=pa.array([t if not i else None for i,t in zip(ids,texts)],type=pa.string()))
                    tab = pa.table(data)
                    if writer is None:
                        writer = pq.ParquetWriter(path.with_suffix(".partial"),tab.schema,compression="zstd")
                    writer.write_table(tab)
                    pos += len(ids)
            finally:
                if writer is not None:
                    writer.close()
            path.with_suffix(".partial").replace(path)

