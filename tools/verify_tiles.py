"""Compare the terrain windows with the original Site01 GeoTIFFs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path, help="Directory containing both NASA GeoTIFF files")
args = parser.parse_args()
info = json.loads((ROOT / "data/provenance.json").read_text(encoding="utf8"))
scenes = json.loads((ROOT / "data/scenes.json").read_text(encoding="utf8"))
off = info["source_window_pixels"]
arrays = {}
for key in ("dem", "counts"):
    filename = info["files"][key]["source_url"].split("/")[-1]
    path = args.directory / filename
    arrays[key] = tifffile.imread(path)
    if arrays[key].shape != (3200, 3200):
        raise ValueError("Unexpected shape in " + filename)
    print(filename, sha256(path.read_bytes()).hexdigest())
verified = 0
for scene, spec in scenes.items():
    if "dem_window" not in spec:
        continue
    w = spec["dem_window"]
    col, row, width, height = w["window_pixels"]
    col += off["column_offset"]
    row += off["row_offset"]
    crop = np.s_[row:row+height, col:col+width]
    raw = arrays["dem"][crop]
    with np.load(ROOT / "src/f1" / w["npz"], allow_pickle=False) as tile:
        np.testing.assert_equal(w["z_offset_m"], float(raw[20, 20]))
        np.testing.assert_array_equal(tile["z"], raw[::-1] - w["z_offset_m"])
        np.testing.assert_array_equal(tile["counts"], arrays["counts"][crop][::-1])
        np.testing.assert_array_equal(tile["xs"], (np.arange(width) - 19.5)*5)
        np.testing.assert_array_equal(tile["ys"], (np.arange(height) - 19.5)*5)
    verified += 1
if verified != 12:
    raise ValueError("Expected twelve scenes")
print("Matched all 12 elevation and count windows.")
