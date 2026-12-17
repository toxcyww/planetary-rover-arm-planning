from pathlib import Path
import hashlib

root = Path(__file__).resolve().parents[1]
lines = (root / "SHA256SUMS").read_text(encoding="utf8").splitlines()
for line in lines:
    digest, name = line.split("  ", 1)
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
        raise SystemExit("SHA-256 mismatch for " + name)
print(f"Verified {len(lines)} files.")
