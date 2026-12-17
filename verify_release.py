"""Check the files supplied with the repository."""
from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parent
lines = (root / "SHA256SUMS.txt").read_text().splitlines()
for line in lines:
    digest, filename = line.split("  ", 1)
    path = root / filename
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"File differs: {filename}")
print(f"{len(lines)} files match the release manifest.")
