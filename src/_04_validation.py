from ._02_preprocess import bounds
import numpy as np
import pyarrow.parquet as pq

def verify_inputs(out, cfg, split_counts):
    edges = [int(t.timestamp() * 1_000_000) for t in bounds(cfg["start"])]
    result = []
    for step, split in enumerate(("train", "val", "test")):
        for host in ("client1", "client2"):
            path = out / f"{split}_{host}.parquet"
            expected = sum(r["n"] for r in split_counts if r["split"] == split and r["host"] == host)
            cols = ["ts_us","label","template_id","target_index","sequence_start","quantity_start"]
            rows = targets = unknown = unknown_window = 0
            last_unknown, previous_time = -40, edges[step]
            classes = np.zeros(3, dtype=np.int64)
            for batch in pq.ParquetFile(path).iter_batches(batch_size=65536, columns=cols):
                ts, label, template, index, order_start, count_start = [a.to_numpy() for a in batch.columns]
                assert np.array_equal(index, np.arange(rows, rows + len(index)))
                assert (ts[0] >= previous_time and (np.diff(ts) >= 0).all() and ts[-1] < edges[step + 1])
                assert (index - order_start == 20).all() and (index - count_start == 39).all()
                assert np.isin(label, [0,1,2]).all() and (split == "test" or not label.any())
                valid = count_start >= 0
                recent = np.maximum.accumulate(np.maximum(last_unknown, np.where(template == 0, index, -40)))
                unknown_window += ((recent >= count_start) & valid).sum()
                unknown += ((template == 0) & valid).sum()
                classes += np.bincount(label[valid], minlength=3)
                targets += valid.sum()
                rows += len(index)
                previous_time, last_unknown = ts[-1], recent[-1]
            assert rows == expected and targets == rows - 39
            result.append(dict(split=split, host=host, events=rows, targets=int(targets),
                               class0=int(classes[0]), class1=int(classes[1]), class2=int(classes[2]),
                               target_oov_rate=float(unknown/targets), history_or_target_oov_rate=float(unknown_window/targets)))
    return result

