"""Compare train RMSE at a common deadline and at fixed training lengths."""

import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent / "data"
codes = ("G1", "G2", "G4", "G16", "G32", "G4L")
axes = "EFV"


def read(name):
    if name == "curves":
        stream = gzip.open(root / "curves.csv.gz", "rt")
    else:
        stream = (root / (name + ".csv")).open()
    with stream:
        for row in csv.DictReader(stream):
            for key in ("wall", "sec", "E", "F", "V"):
                if key in row and row[key]:
                    row[key] = float(row[key])
                    assert math.isfinite(row[key]) and row[key] > 0
            if "step" in row:
                row["step"] = int(row["step"])
            yield row


def save(name, rows):
    with (root / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def meets(row, target, axes):
    return all(row[q] <= target[q] for q in axes)


def first(rows, target, axes):
    return next((r for r in rows if meets(r, target, axes)), None)


def compare():
    traces = defaultdict(list)
    for row in read("curves"):
        traces[row["data"], row["seed"], row["code"]].append(row)
    assert sum(map(len, traces.values())) == 61200
    frozen = {(r["data"], r["seed"], r["code"]): r for r in read("final")}
    assert set(traces) == set(frozen) and len(frozen) == 117
    for key, rows in traces.items():
        final = frozen[key]
        interval = 100 if key[2] == "N" else 1
        assert [r["step"] for r in rows] == list(range(interval, final["step"] + 1, interval))
        assert all(a["sec"] < b["sec"] for a, b in zip(rows, rows[1:]))
        assert rows[-1]["model"] == final["model"]
        assert final["sec"] == rows[-1]["sec"] < rows[-1]["wall"] == final["wall"]
        assert all(float(final["log_" + q]) == rows[-1][q] for q in axes)

    refs = {(k, s): rows for (k, s, c), rows in traces.items() if c == "N"}
    for row in read("untimed"):
        key = row["data"], row["seed"]
        assert (*key, "N") not in traces
        refs.setdefault(key, []).append(row)
    assert len(refs) == 12 and sum("sec" in n[0] for n in refs.values()) == 9

    matched, fixed, logged = [], [], []
    for (k, s), n in refs.items():
        timed = "sec" in n[0]
        for code in codes:
            g = traces[k, s, code]
            end = frozen[k, s, code]
            budget = g[-1]["wall"]
            pair = dict(data=k, seed=s, code=code, G_wall=budget)
            for q in axes:
                pair["G_" + q] = end[q]
            if timed:
                # Also report the first later NEP checkpoint to show the effect of its cadence.
                i = next(i for i, r in enumerate(n) if r["sec"] > budget)
                for side, r in [("by", n[i - 1] if i else None), ("after", n[i])]:
                    record = dict(**pair, report=side)
                    for key in ("step", "sec", *axes):
                        record["N_" + key] = r[key] if r else ""
                    for q in axes:
                        record["ratio_" + q] = r[q] / end[q] if r else ""
                    matched.append(record)
            for step in (10000, 100000):
                if n[-1]["step"] < step:
                    continue
                target = n[step // 100 - 1]
                assert target["step"] == step
                record = dict(**pair, generation=step, N_sec=target.get("sec", ""))
                for q in axes:
                    record["N_" + q] = target[q]
                record["ratio_time"] = target["sec"] / budget if timed else ""
                for metric in ("E", "F", "V", "EFV"):
                    record["meets_" + metric] = int(meets(end, target, metric))
                    if timed:
                        a, b = (first(rows, target, metric) for rows in (g, n))
                        assert b and b["step"] <= step
                        logged.append(
                            dict(
                                data=k,
                                seed=s,
                                code=code,
                                generation=step,
                                metric=metric,
                                G_epoch=a["step"] if a else "",
                                G_sec=a["sec"] if a else "",
                                N_step=b["step"],
                                N_sec=b["sec"],
                                ratio=b["sec"] / a["sec"] if a else "",
                            )
                        )
                fixed.append(record)
    assert (len(matched), len(fixed), len(logged)) == (108, 114, 384)
    save("matched", matched)
    save("checkpoints", fixed)
    save("first_report", logged)


if __name__ == "__main__":
    sample = [dict(E=1, F=2, V=3), dict(E=2, F=1, V=3)]
    assert first(sample, sample[1], "EFV") == sample[1]
    assert first(sample, dict(E=1, F=1, V=3), "EFV") is None
    compare()
