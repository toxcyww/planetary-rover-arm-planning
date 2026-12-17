# Data dictionary

## Study keys

| Study | Source folder under src | Inputs | Endpoint |
|---|---|---|---|
| external | f1 and hamp | 12 procedural layouts × 3 seeds (8300–8302) and 12 Site01 windows × 5 seeds (9100–9104), two methods | First solution, 300 s cap |
| controlled | controlled | 12 layouts × 10 seeds (8100–8109), five methods | Best accepted path at 20 s |
| lunar | lunar | 12 windows × 5 seeds (9100–9104), two methods | Best accepted path at 20 s in the earlier ablation |

External runs were matched across batches by study, domain, scene, seed and CPU core. The 36 procedural and 60 Site01 external queries produced 78 common successes. All methods failed on procedural layout D1. The external lunar failures were L3, V2 and V3. In the earlier lunar ablation, F1 solved 44 queries and NC solved 45. Keep the 44 shared successes for cost comparisons.

S has a static entry set. A0 and F0 use the original candidate processing without and with feedback. NC and F1 use enhanced processing without and with feedback. Raw method names A1 and HAMP_PRM appear in the CSV tables as NC and HAMP-PRM. Layouts v3_A1 through v3_D3 correspond to A1 through D3. Windows dem_low_01, dem_medium_01 and dem_variable_01 correspond to L1, M1 and V1, respectively.

## Lookup

1. Find the run in `results/runs.csv`. For example, `controlled/v3_B2_F1_8100` identifies the B2 example. The two L1 paths are `external/dem_low_01_9100_fast` and `external/dem_low_01_HAMP_PRM_9100`.
2. Look up that id in `data/jobs.json` for source snapshot, raw method name, scene, seed, core, budget in seconds and configuration overrides. `data/scenes.json` holds the exact inputs keyed by scene. Distances are in metres and angles in radians unless a key specifies degrees. Coordinates refer to the local scene origin.
3. Read the id with extension .json from `data/records.zip` for the original log. Each success also has a .npy file containing path knots. Columns are local x, local y, base yaw and six joint angles in robot model order. Failure records have no trajectory. Use the archive member name including study to disambiguate batches.
4. `data/checks.json` indexes the original final-path checks by id, including SHA-256, start, stowed prefix, motion constraints, end-effector errors and validated cost. The original logs retain the hashes recorded during the experiments. The model key includes the source bytes of model.py, motion.py and the URDF, so even comment changes affect this key. SHA256SUMS identifies the files in this distribution.

```python
import io, json, zipfile
import numpy as np
key = "external/dem_low_01_9100_fast"
with zipfile.ZipFile("data/records.zip") as archive:
    log = json.loads(archive.read(key + ".json"))
    path = np.load(io.BytesIO(archive.read(key + ".npy")), allow_pickle=False)
print(log["first_time"], path.shape)
```

## Results

- `runs.csv` gives success (1 or 0), status, time to first solution, cost and phase times in seconds for timing fields. For the external comparison both methods use offline validation cost. HAMP-PRM leaves the online best_cost null. For the two ablations use best_cost from the log. The new_entry flag is 1 if the selected entry was added during planning. Blanks indicate unavailable or inapplicable values. For HAMP-PRM search_s includes local planning and entry generation.
- `summary.csv` uses each method's own successes for mean cost and mean time to first solution. `comparisons.csv` uses only joint successes. Reduction is 100 × (1 − mean left cost / mean right cost). Delta is mean left cost minus mean right cost. A lower cost favors the left method. The tie tolerance is 1e−8.
- The unadjusted 95% percentile intervals use 10,000 bootstrap resamples of whole layouts or windows with joint successes. The ci_metric column identifies percentage reductions for the external comparison and absolute cost differences for ablations. NumPy default_rng uses seed 20261118 sequentially for procedural and lunar external data, 20261110 separately for each controlled comparison, and 202611114 for the earlier lunar ablation. The latter follows original F1 manifest order.
- `solved.csv` counts first solutions by 0.25 s steps through 20 s. Divide by attempted for the cumulative fraction including failures. Full event times are in runs.csv.
- `travel.csv` splits the 78 external pairs at the selected stowed entry. Prefix and approach are base travel in metres. Savings subtract F1 from HAMP-PRM. Sum travel_saved_m and divide by summed cost_saved within each domain for the base travel contribution (93.5% and 86.5%). State comparisons wrap base yaw and use tolerance 1e−7. Entry and terminal changed in 42 and 71 pairs, respectively.

## Site01

The NASA inputs have 5 m spacing. Each 200 m context contains 40 × 40 native samples. The active square extends 20 m on either side of the centre. Simulation uses a 0.25 m interpolated surface. The targets and box obstacles are synthetic. Each NPZ contains local ascending pixel centres xs and ys, relative elevation z in metres, and the co-registered counts raster. Add dem_window.z_offset_m to recover native heights. The original crop uses a top-down row index. The NPZ reverses the rows for increasing y.

The files dem_selection_rule.json and dem_windows.json give selection thresholds, window centres, geometry and raster statistics. Pixel offsets in window_pixels refer to the central 8 km crop. The crop starts at column 800 and row 800 of the 3200 × 3200 source files. The per-file hashes in provenance.json describe that intermediate crop. Original source hashes are in SOURCES.md.
