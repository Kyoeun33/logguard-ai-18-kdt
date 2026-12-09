"""Group-constrained split and leakage diagnostics."""
import numpy as np
import pandas as pd
from src._01_ingest import save
from src._02_preprocess import quote
from ._20_audit_and_groups import open_events, group_days


SPLITS = ("train","val","test")


def assign(daily, days, cfg):
    totals = {}
    for day,label,n in daily:
        totals.setdefault(days[day],np.zeros(3,dtype=np.int64))[label] += n
    names=sorted(totals)
    counts=np.array([totals[g] for g in names])
    minimum=cfg["min_attack_events"]
    if sum(counts[:,1]>=minimum)<3:
        raise ValueError(f"유효한 공격 추정 그룹이 3개 미만입니다. 그룹별 라벨 건수(0/1/2): {dict(zip(names,counts.tolist()))}")
    target=np.array(cfg["ratios"])[:,None]*counts.sum(0)
    rng=np.random.default_rng(cfg["seed"])
    best=None
    for _ in range(20000):
        candidate=rng.choice(3,size=len(names),p=cfg["ratios"])
        actual=np.zeros((3,3),dtype=np.int64)
        np.add.at(actual,candidate,counts)
        if (actual[:,1]<minimum).any() or (actual[:,0]==0).any():
            continue
        relative=(actual-target)/np.maximum(target,1)
        cost=(relative[:,:2]**2).sum()
        if best is None or cost<best[0]:
            best=(cost,candidate)
    if best is None:
        raise ValueError("고정 seed 그룹 탐색에서 세 구간에 유효한 양성과 음성을 배치하지 못했습니다")
    return dict(zip(names,(SPLITS[i] for i in best[1])))


def prepare(prepared,out,cfg):
    if (out/"split_manifest.json").is_file():
        return
    with open_events(prepared,out,cfg) as con:
        daily,days=group_days(con,cfg["episode_gap_hours"])
        try:
            groups=assign(daily,days,cfg)
        except ValueError as exc:
            save(out/"split_blocked.json",dict(error=str(exc),daily=[(str(d),y,n) for d,y,n in daily]))
            raise
        allocation=pd.DataFrame([(d,g,groups[g]) for d,g in days.items()],columns=["day_utc","group_id","split"])
        con.register("allocation",allocation)
        con.execute("create temp view split_events as select e.*,a.group_id,a.split from events e join allocation a using(day_utc)")
        counts=con.sql("""select split,host,day_utc::varchar day_utc,group_id,label,count(*) n
                          from split_events group by all order by all""").df()
        if int(counts.n.sum())!=sum(n for _,_,n in daily):
            raise ValueError("원문 필드 재조인으로 행 수가 변했습니다")
        print(counts.to_string(index=False),flush=True)
        total=int(counts.n.sum())
        print("분할 실제 비율", (counts.groupby("split").n.sum()/total).to_dict(),flush=True)
        for split in SPLITS:
            print(f"{split}: saving grouped events",flush=True)
            temp=out/f"{split}.partial"
            # The stored physical order is the common order for all three evaluators.
            con.execute(f"""copy (select * exclude(split) from split_events where split='{split}') to {quote(temp)}
                        (format parquet, compression zstd)""")
            temp.replace(out/f"{split}.parquet")
        con.read_parquet([str(out/f"{s}.parquet") for s in SPLITS],filename=True).create_view("parts")
        if con.sql("select count(*)-count(distinct event_uid) from parts").fetchall()[0][0]:
            raise ValueError("분할 간 또는 내부 UID 중복")
        if con.sql("""select count(*) from (select group_id from parts group by group_id
                      having count(distinct filename)>1)""").fetchall()[0][0]:
            raise ValueError("분할 간 그룹 중복")
        leakage={}
        for name,key,attack_only in [
            ("same_process","host||':'||lower(process_id)",False),
            ("same_raw_message","sha256(message)",False),
            ("same_normalized_text","sha256(text)",False),
            ("class1_command_lines","sha256(lower(command_line))",True),
            ("class1_executable_paths","sha256(lower(executable))",True),
            ("class1_executable_basenames",r"regexp_extract(lower(executable), '[^/\\]+$')",True),
        ]:
            # Count distinct nonempty keys, with a separate tally of keys shared across splits.
            where = "where label=1" if attack_only else ""
            query=f"""select count(*),count(*) filter(where splits>1) from (
                select {key} k,count(distinct filename) splits from parts {where}
                group by 1 having k is not null and k<>'' and k<>sha256(''))"""
            keys,shared=con.sql(query).fetchall()[0]
            leakage[name]=dict(keys=keys,cross_split=shared)
        keys,shared=con.sql(r"""select count(*),count(*) filter(where splits>1) from (
            select token,count(distinct filename) splits from (
                select filename,unnest(regexp_extract_all(lower(command_line),
                    '\b(?:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|[0-9a-f]{32}|[0-9a-f]{40}|[0-9a-f]{64})\b')) token
                from parts where label=1
            ) group by token
        )""").fetchall()[0]
        leakage["class1_command_guid_or_hash"]=dict(keys=keys,cross_split=shared)
        save(out/"split_manifest.json",dict(groups=groups,counts=counts.to_dict("records"),leakage=leakage,
             ratios=(counts.groupby("split").n.sum()/total).to_dict(),
             class2_excluded={s:int(counts.loc[counts.split.eq(s)&counts.label.eq(2),"n"].sum()) for s in SPLITS}))
        print("분할 간 중복 검사",leakage,flush=True)

