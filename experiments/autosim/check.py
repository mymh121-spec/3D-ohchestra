"""Check the browser export using AutoSim's own data plane, without launching an agent."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import velocity

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("csv", type=Path)
args = parser.parse_args()
package = here.parents[1] / "work/autosim-check/node_modules/@sakana-ai/autosim/py"
if not (package / "autosim_eval").is_dir():
    parser.error("Install @sakana-ai/autosim@0.2.1 under work/autosim-check first. See README.md.")
validated = subprocess.run([
    sys.executable, "-X", "utf8", "-m", "autosim_eval", "problem-new", "--data", str(args.csv.resolve()),
    "--draft", str(here / "draft.json"), "--out", str(package.parents[3] / "check-output"), "--check",
], cwd=package, stdout=subprocess.PIPE, encoding="utf-8", check=True)
report = json.loads(validated.stdout)
print(json.dumps({key: report[key] for key in ("status", "splits", "leakage")}, indent=2))

# A local reference run for Windows, where the full agent evaluator is unsupported.
with args.csv.open(encoding="utf-8", newline="") as source:
    rows = list(csv.DictReader(source))
draft = json.loads((here / "draft.json").read_text(encoding="utf-8"))
for split in ("train", "val", "test"):
    subset = [r for r in rows if r["split"] == split]
    data = {role: {key: np.array([[float(row[key])] for row in subset]) for key in draft[role]}
            for role in ("inputs", "targets")}
    if split == "train":
        velocity.fit(data)
    predicted = velocity.predict(data["inputs"])
    for method, positions in (("hold", {"next_" + a: data["inputs"]["hand_" + a] for a in "xyz"}),
                              ("velocity", predicted)):
        rmse = np.sqrt(np.mean([(v - data["targets"][k]) ** 2 for k, v in positions.items()]))
        print(f"local {split:5} {method:8} RMSE {rmse:.6f}")
