# Planning and validation on Linux

Use the project root as the working directory. The reference environment used Python 3.10, NumPy 1.26.4, SciPy 1.15.3 and python-fcl 0.7.0.10. The scripts run directly on the URDF and terrain inputs.

## Environment

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-planner.txt
python tools/rerun.py list --study controlled
```

Each job runs in a separate process. The source field in `data/jobs.json` selects a directory under `src/`.

| Directory | Purpose |
|---|---|
| f1 | First-solution runs of F1 |
| hamp | HAMP-PRM and the common path validator |
| controlled | Five methods on procedural terrain |
| lunar | Earlier Site01 feedback ablation |

## Run an F1 query or replay a stored trajectory

```bash
python tools/rerun.py run --id controlled/v3_B2_F1_8100
python tools/rerun.py run --id external/dem_low_01_9100_fast
python tools/rerun.py recheck --id external/dem_low_01_HAMP_PRM_9100
```

Rechecking an archived path uses a fresh reference model and the final motion validator. This step requires python-fcl. Compiling OMPL is only needed for new HAMP-PRM planning runs and the baseline tests. The recheck command checks the saved SHA-256, physical constraints and reported cost within 1e−6. Use `python tools/rerun.py recheck --all` for all 795 saved paths.

## Build HAMP-PRM

On Ubuntu, install Git, CMake, a C++ compiler, Eigen3 and the Boost development libraries. The build script fetches the recorded OMPL commit over HTTPS, applies the archived patch, builds the library and links the PRM adapter. The OMPL patch affects RRTstar, which the PRM adapter does not invoke.

```bash
sudo apt-get install build-essential cmake git libeigen3-dev libboost-all-dev libode-dev
bash src/hamp/native/build.sh
(cd src/hamp && python -m pytest -q test_replication.py)
python tools/rerun.py run --id external/dem_low_01_HAMP_PRM_9100
```

The five tests exercise arm-path avoidance, a clear edge with unchanged posture, reconfiguration on a blocked edge, rejection of an invalid goal and immediate success when connected.

## Batch execution

```bash
python tools/rerun.py run --study external
python tools/rerun.py run --study controlled
python tools/rerun.py run --study lunar
```

Run batches in a fresh output directory if individual examples are already present, for example `python tools/rerun.py run --all --out output/full`. By default the launcher writes under output/run or output/recheck and refuses to overwrite runs. Each new success produces a log, a path and an independent .check.json containing the offline cost. In particular, read the latter for HAMP-PRM. Use --core followed by an allowed CPU number to override recorded affinity when necessary.

The launcher runs jobs sequentially. CPU load and scheduling can change the number of search steps completed within a time budget. Use the archived runs to reproduce the reference tables.
