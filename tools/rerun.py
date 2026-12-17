"""List, run or validate archived planning queries on Linux."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCE = ROOT / "src"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


def save(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2)


def worker(job, folder, replay, core):
    import numpy as np
    spec = load("scenes.json")[job["scene"]]
    name = job["id"]
    if replay:
        sys.path.insert(0, str(SOURCE / "hamp"))
        from recheck import check
        with ZipFile(DATA / "records.zip") as z:
            r = json.loads(z.read(name + ".json"))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / (Path(name).name + ".npy")
                path.write_bytes(z.read(name + ".npy"))
                result = check((spec, path, r["best_cost"], r["best_entry_state"]))
        original = load("checks.json")[name]
        if (not result["valid"] or abs(result["cost"]-original["cost"]) > 1e-6 or
                result["sha256"] != original["sha256"]):
            raise RuntimeError("Path validation failed for " + name)
        save(folder / (name + ".json"), result)
        return
    sys.path.insert(0, str(SOURCE / job["source"]))
    from roverplan_v3.dem import preload
    preload(spec["terrain"])
    if job["method"] == "HAMP_PRM":
        from roverplan_v3.hamp import run
        result, path = run(spec, job["seed"], job["budget"], job["config"])
    else:
        from roverplan_v3.run import run
        result, path = run(spec, job["method"], job["seed"], job["budget"], job["config"])
    result.update(reproduction_id=name, cpu=core)
    if path is not None:
        with (folder / (name + ".npy")).open("xb") as f:
            np.save(f, path, allow_pickle=False)
    save(folder / (name + ".json"), result)


def validate_new(job, folder):
    sys.path.insert(0, str(SOURCE / "hamp"))
    from recheck import check
    prefix = folder / job["id"]
    result = json.loads(prefix.with_suffix(".json").read_text(encoding="utf8"))
    if result["success"]:
        spec = load("scenes.json")[job["scene"]]
        ck = check((spec, prefix.with_suffix(".npy"), result["best_cost"], result["best_entry_state"]))
        save(prefix.with_suffix(".check.json"), ck)
        if not ck["valid"]:
            raise RuntimeError("Invalid new result for " + job["id"])
        print(f"Offline cost {ck['cost']:.6f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["list", "run", "recheck"])
    p.add_argument("--id", help="Exact id from results/runs.csv")
    p.add_argument("--study", choices=["external", "controlled", "lunar"])
    p.add_argument("--all", action="store_true", help="Select all studies")
    p.add_argument("--core", type=int, help="Use one allowed logical CPU instead of the recorded core")
    p.add_argument("--out", type=Path)
    p.add_argument("--validate-new", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.action != "list" and sum(bool(x) for x in (a.id, a.study, a.all)) != 1:
        p.error("Select one of --id, --study or --all")
    jobs = load("jobs.json")
    if a.id:
        jobs = [j for j in jobs if j["id"] == a.id]
    if a.study:
        jobs = [j for j in jobs if j["id"].startswith(a.study + "/")]
    if a.action == "recheck":
        checks = load("checks.json")
        jobs = [j for j in jobs if j["id"] in checks]
    if not jobs:
        p.error("No matching record. Only successes have a saved path to recheck.")
    if a.action == "list":
        for j in jobs:
            print(j["id"])
        return
    if not sys.platform.startswith("linux"):
        p.error("Use Linux for planning or collision checks. tools/analyze.py is cross-platform.")
    folder = (a.out or ROOT / "output" / a.action).resolve()
    if a.worker:
        if len(jobs) != 1:
            p.error("Worker requires one job")
        job = jobs[0]
        allowed = os.sched_getaffinity(0)
        core = a.core if a.core is not None else job["core"]
        if core not in allowed:
            p.error(f"CPU {core} unavailable. Choose --core from {sorted(allowed)}")
        os.sched_setaffinity(0, {core})
        if a.validate_new:
            validate_new(job, folder)
        else:
            worker(job, folder, a.action == "recheck", core)
        return
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    for j in jobs:
        name = j["id"]
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        if any((folder / (name + ext)).exists() for ext in [".json", ".npy", ".check.json"]):
            p.error("Output already exists for " + name + ". Choose a fresh --out directory.")
        print(a.action, name, flush=True)
        cmd = [sys.executable, "-B", __file__, a.action, "--id", name, "--out", str(folder), "--worker"]
        if a.core is not None:
            cmd += ["--core", str(a.core)]
        subprocess.run(cmd, env=env, check=True)
        if a.action == "run":
            subprocess.run(cmd + ["--validate-new"], env=env, check=True)


if __name__ == "__main__":
    main()
