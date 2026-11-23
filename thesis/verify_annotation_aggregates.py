"""Check the published annotation aggregates without third-party packages."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("data_dir", type=Path, help="path to data/thesis in the data release")
root = parser.parse_args().data_dir
files = {
    "e040/plot_data.json": "b2ed15391a5499ff1603033023d885586449eb7986234eb73ae3976b45b596fc",
    "production_annotations/label_counts.csv": "c4fa29fbadff6db77d8df94b2f7d03c8cb892c9c5420b4a68ed0a54679470248",
}
for name, expected in files.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
data = json.loads((root / "e040/plot_data.json").read_text())
assert data["bootstrap_samples"] == 2000 and data["bootstrap_seed"] == 20261020
for pair in data["human_pairs"].values():
    for source in pair.values():
        for label in source["labels"]:
            assert sum(map(sum, label["confusion"])) == label["items"]
with (root / "production_annotations/label_counts.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 18
expected_counts = {"note": 4436, "thinking_recovery": 6720, "fischer_reason": 4629}
assert {r["source"] for r in rows} == set(expected_counts)
assert len({(r["source"], r["label"]) for r in rows}) == len(rows)
for row in rows:
    n = int(row["n"])
    assert n == expected_counts[row["source"]]
    assert sum(int(row[k]) for k in ("present", "absent", "unclear")) == n
    assert math.isclose(float(row["percent_present"]), 100 * int(row["present"]) / n)
print("Annotation aggregates: hashes, confusion matrices and label totals verified.")
