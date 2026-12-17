# Joint transition selection for planetary rover–arm path planning

This repository contains the planning code and 912 runs on 12 procedural layouts and 12 lunar terrain windows. The archive includes all 795 successful trajectories and the logs for 117 unsuccessful runs.

## Reproduce the results

Run these commands from the repository root with Python 3.10–3.12.

```bash
python tools/verify.py
python -m pip install -r requirements.txt
python tools/analyze.py
```

The analysis reads [records.zip](data/records.zip) directly and writes five CSV files to `output/`. Compare them with the [reference tables](results/). Only NumPy is required for this step.

## Paired comparisons

| Terrain | Endpoint | Comparison | Paired successes / queries | Mean cost reduction |
|---|---|---|---:|---:|
| Procedural | First solution | F1 vs HAMP-PRM | 33 / 36 | 33.98% |
| Site01 | First solution | F1 vs HAMP-PRM | 45 / 60 | 17.13% |
| Procedural | 20 s | F1 vs S | 110 / 120 | 2.21% |
| Procedural | 20 s | F1 vs NC | 110 / 120 | 1.44% |
| Procedural | 20 s | F1 vs F0 | 110 / 120 | 0.88% |
| Procedural | 20 s | NC vs A0 | 110 / 120 | 0.58% |
| Site01 | 20 s | F1 vs NC | 44 / 60 | 0.07% |

The first two rows compare complete planners. F1 and NC differ in their use of connectivity feedback. The Site01 ablation used an earlier implementation. Its 95% interval for the paired cost difference includes zero.

## Documentation

- [Data dictionary and analysis methods](docs/DATA.md)
- [Linux build, planner runs and trajectory validation](docs/REPRODUCTION.md)
- [Terrain sources and software attribution](SOURCES.md)
- [Run index](results/runs.csv) and [paired estimates](results/comparisons.csv)
