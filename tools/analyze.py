import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from geometry import matches, measure

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LABEL = {"A1": "NC", "HAMP_PRM": "HAMP-PRM"}
TESTS = [
    ("external", "procedural", "F1", "HAMP-PRM", 33, 33.98),
    ("external", "Site01", "F1", "HAMP-PRM", 45, 17.13),
    ("controlled", "procedural", "F1", "S", 110, 2.21),
    ("controlled", "procedural", "F1", "NC", 110, 1.44),
    ("controlled", "procedural", "F1", "F0", 110, 0.88),
    ("controlled", "procedural", "NC", "A0", 110, 0.58),
    ("lunar", "Site01", "F1", "NC", 44, 0.07),
]


def require(condition, label):
    if not condition:
        raise ValueError(label)


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


def save(folder, name, rows):
    with (folder / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def records():
    checks = load("checks.json")
    jobs = load("jobs.json")
    scenes = load("scenes.json")
    groups = defaultdict(dict)
    paths = {}
    expected = set()
    rows = []
    with ZipFile(DATA / "records.zip") as z:
        for job in jobs:
            key = job["id"]
            study = key.split("/")[0]
            expected.add(key + ".json")
            r = json.loads(z.read(key + ".json"))
            scene, seed, raw = r["scene"], r["seed"], r["method"]
            require((scene, seed, raw, r["budget"], r.get("cpu", r.get("core"))) ==
                    tuple(job[k] for k in ("scene", "seed", "method", "budget", "core")), key)
            require(scenes[scene]["id"] == scene, key)
            domain = "Site01" if scene.startswith("dem_") else "procedural"
            if domain == "Site01":
                tile = ROOT / "src" / job["source"] / scenes[scene]["terrain"]["npz"]
                meta = scenes[scene]["dem_window"]
                require(sha256(tile.read_bytes()).hexdigest() == meta["sha256"], key)
            method = LABEL.get(raw, raw)
            success = r["success"]
            require(success == (key in checks), key)
            J = first = new = None
            if success:
                ck = checks[key]
                expected.add(key + ".npy")
                binary = z.read(key + ".npy")
                require(ck["valid"] and ck["cost_consistent"] and
                        sha256(binary).hexdigest() == ck["sha256"], key)
                q = np.load(BytesIO(binary), allow_pickle=False)
                require(q.ndim == 2 and q.shape[1] == 9 and np.isfinite(q).all(), key)
                if raw == "HAMP_PRM":
                    require(r["best_cost"] is None and ck["reported_cost"] is None, key)
                else:
                    require(abs(ck["cost"] - r["best_cost"]) < 1e-6, key)
                J = ck["cost"] if study == "external" else r["best_cost"]
                first = r["first_time"]
                if study == "external":
                    paths[key] = (q, np.asarray(r["best_entry_state"]))
                else:
                    accepted = {e["node_id"] for e in r.get("proposal_events", [])
                                if e["status"] == "accepted" and e.get("new_entry_role", e.get("new_node", True))}
                    new = int(r.get("best_entry") in accepted)
            row = dict(id=key, study=study, domain=domain, scene=scene, seed=seed,
                       method=method, core=job["core"], budget_s=r["budget"],
                       success=int(success), status=r["status"], first_s=first, cost=J,
                       new_entry=new, navigation_s=r["phases"].get("navigation"),
                       search_s=r["phases"].get("local", r["phases"].get("local_and_entry_stream")))
            group = groups[study, domain, method]
            require((scene, seed) not in group, key)
            group[scene, seed] = row
            rows.append(row)
        require(set(z.namelist()) == expected and len(z.namelist()) == len(expected), "Archive inventory")
    require((len(rows), len(checks), len(scenes)) == (912, 795, 24), "Study counts")
    return groups, rows, paths


def interval(pairs, study, rng):
    blocks = defaultdict(list)
    for a, b in pairs:
        blocks[a["scene"]].append((a["cost"], b["cost"]))
    if study != "lunar":
        blocks = dict(sorted(blocks.items()))
    totals = np.array([np.sum(v, axis=0) for v in blocks.values()])
    sizes = np.array([len(v) for v in blocks.values()])
    ix = rng.integers(len(sizes), size=(10000, len(sizes)))
    means = totals[ix].sum(axis=1) / sizes[ix].sum(axis=1)[:, None]
    if study == "external":
        sample = 100 * (1 - means[:, 0] / means[:, 1])
    else:
        sample = means[:, 0] - means[:, 1]
    return np.quantile(sample, [.025, .975])


def analyze(out):
    groups, rows, paths = records()
    comparisons, summary, travel, curves = [], [], [], []
    for (study, domain, method), group in sorted(groups.items()):
        ok = [r for r in group.values() if r["success"]]
        summary.append(dict(study=study, domain=domain, method=method, attempted=len(group),
                            solved=len(ok), mean_cost=np.mean([r["cost"] for r in ok]),
                            mean_first_s=np.mean([r["first_s"] for r in ok]),
                            new_entries=None if study == "external" else sum(r["new_entry"] for r in ok)))
        for t in np.arange(0, 20.01, .25):
            curves.append(dict(study=study, domain=domain, method=method, seconds=t,
                               solved=sum(r["first_s"] <= t for r in ok), attempted=len(group)))
    external_rng = np.random.default_rng(20261118)
    for study, domain, left, right, n, target in TESTS:
        A, B = (groups[study, domain, m] for m in (left, right))
        require(A.keys() == B.keys() and all(A[k]["core"] == B[k]["core"] for k in A), study)
        pairs = [(a, B[k]) for k, a in A.items() if a["success"] and B[k]["success"]]
        x, y = np.array([(a["cost"], b["cost"]) for a, b in pairs]).T
        reduction = 100 * (1 - x.mean()/y.mean())
        require(len(pairs) == n and round(reduction, 2) == target, (study, n, reduction))
        rng = external_rng if study == "external" else np.random.default_rng(
            20261110 if study == "controlled" else 202611114)
        lo, hi = interval(pairs, study, rng)
        diff = x - y
        comparisons.append(dict(study=study, domain=domain, left=left, right=right, paired=n,
                                left_mean=x.mean(), right_mean=y.mean(), reduction_pct=reduction,
                                delta=diff.mean(), lower=sum(diff < -1e-8), tied=sum(abs(diff) <= 1e-8),
                                higher=sum(diff > 1e-8), ci_metric="reduction_pct" if study == "external"
                                else "delta", ci_low=lo, ci_high=hi))
        print(f"{study:10} {domain:10} {left} vs {right:8} n={n:3}  {reduction:.2f}%  "
              f"95% CI ({comparisons[-1]['ci_metric']}) [{lo:.5f}, {hi:.5f}]")
        if study == "external":
            for a, b in pairs:
                q, entry = paths[a["id"]]
                other, base = paths[b["id"]]
                v, w = measure(q, entry), measure(other, base)
                travel.append(dict(domain=domain, scene=a["scene"], seed=a["seed"],
                                   changed_entry=int(not len(matches([base], entry))),
                                   changed_terminal=int(not len(matches([other[-1]], q[-1]))),
                                   f1_prefix=v["prefix"], f1_approach=v["approach"],
                                   hamp_prefix=w["prefix"], hamp_approach=w["approach"],
                                   travel_saved_m=w["prefix"]+w["approach"]-v["prefix"]-v["approach"],
                                   cost_saved=b["cost"]-a["cost"]))
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [("runs", rows), ("summary", summary), ("comparisons", comparisons),
                        ("travel", travel), ("solved", curves)]:
        save(out, name, table)
    print(f"Verified {len(rows)} logs and {len(paths) + sum(r['success'] for r in rows if r['study'] != 'external')} archived trajectories.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    analyze(parser.parse_args().out)
