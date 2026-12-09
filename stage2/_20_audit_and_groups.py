"""Reuse the audited Phase 1 UID/label table and join the original event fields."""
import json
from pathlib import Path
import duckdb
from src._01_ingest import fingerprint, save


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def open_events(prepared, out, cfg):
    quality = read(prepared/"data_quality_report.json")
    match = read(prepared/"label_matching_report.json")
    reported = sum(match["counts"].values())
    if (not (prepared/"preprocessing_complete.json").is_file()
        or quality["conflicting_keys"] or quality["source_rows"].get("incomplete_key")
        or quality["source_rows"].get("invalid_json_or_schema")
        or not match["full_json_checked"] or match["exact_json_matches"] != reported
        or match["unmatched"] or match["contamination"] or match["unmatched_full_json"]):
        raise ValueError("검증된 1차 전처리와 원문 라벨 매칭 보고서가 필요합니다")
    inventory = read(prepared/"inventory.json")
    paths = [str(prepared.parent/"shards"/(fingerprint([item,inventory["version"]])[:32]+".parquet"))
             for item in inventory["files"]]
    # Empty shards are valid. Filter by actual event timestamp as well as validated UID.
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    con.execute("SET memory_limit=?", [cfg["duckdb_memory"]])
    con.execute("SET threads=?", [cfg["threads"]])
    con.execute("SET preserve_insertion_order=false")
    con.execute("SET temp_directory=?", [str(out/"duckdb_tmp")])
    con.read_parquet(paths).create_view("raw")
    hourly = prepared/"hourly_inputs"/"split=test"
    con.read_parquet(str(hourly/"**"/"*.parquet"), hive_partitioning=True).create_view("audited")
    actual = con.sql("""select host,label,count(*) n,count(distinct event_uid) u from audited group by all""").fetchall()
    expected = {(r["host"],r["label"]):r["n"] for r in match["deduplicated_splits"] if r["split"]=="test"}
    if {(h,y):n for h,y,n,u in actual if n==u} != expected:
        raise ValueError("1차 dedup/라벨 보고서와 저장된 이벤트의 스키마 또는 건수가 다릅니다")
    low, high = match["boundaries"][-2:]
    time_drift, cross_uid = con.execute("""select count(*) filter(where make_timestamptz(ts_us) < ?::timestamptz
        or make_timestamptz(ts_us) >= ?::timestamptz), count(*)-count(distinct event_uid) from audited""",[low,high]).fetchall()[0]
    if time_drift or cross_uid:
        raise ValueError("재사용 자료에 범위 밖 이벤트 또는 중복 UID가 있습니다")
    con.execute("""create temp view events as select a.event_uid,a.host,a.ts_us,
        make_timestamptz(a.ts_us)::date day_utc, a.label, r.normalized as text,
        r."event.provider" as provider,r."event.code" as code,r."winlog.channel" as channel,
        r."process.executable" as executable,r."process.command_line" as command_line,
        r."process.entity_id" as process_id,try(json_extract_string(r."process.parent",'$.entity_id')) as parent_id,
        r.message
        from audited a join raw r on a.event_uid=r.event_uid and a.source=r.source and a.line=r.line""")
    save(out/"audit.json",dict(prepared=str(prepared), period=[low,high],label_key_rates=match["rates"],
          exact_json_matches=reported,duplicate_rows_removed_phase1=quality["duplicates"],
          groups="Both hosts per UTC date; merge dates linked by class 1/2 process/parent identity or cross-date attack proximity",
          official_execution_id_available=False))
    return con


def group_days(con, gap_hours):
    daily = con.sql("""select day_utc,label,count(*) n from audited
        cross join lateral (select make_timestamptz(ts_us)::date day_utc) group by all order by all""").fetchall()
    roots = {d:d for d,_,_ in daily}

    def root(d):
        while d != roots[d]:
            d = roots[d]
        return d

    def union(a,b):
        left,right = sorted((root(a),root(b)))
        roots[right]=left

    # IDs are used only for grouping and leakage auditing, never as model inputs.
    positive = con.sql("""select host,day_utc,ts_us,process_id,parent_id
        from events where label in (1,2) order by ts_us""").fetchall()
    seen = {}
    previous = None
    for host,day,ts,pid,parent in positive:
        if previous and ts-previous[1] <= gap_hours*3_600_000_000:
            union(day,previous[0])
        previous=(day,ts)
        for identifier in (pid,parent):
            if identifier and identifier.strip("{}0-").strip():
                key=(host,identifier.casefold())
                union(day,seen.setdefault(key,day))
    return daily,{day:root(day).isoformat() for day in roots}

