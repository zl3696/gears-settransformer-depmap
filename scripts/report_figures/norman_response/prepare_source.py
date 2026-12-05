"""Validate the supplied table against the archived Norman response test."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

ROOT = Path(os.environ["REPORT_FIGURE_ROOT"]).resolve()
SOURCE = ROOT / "source"

MODELS = [
    dict(key="additive", name="Additive", color="#808080"),
    dict(key="linear", name="Linear baseline", color="#978FBE"),
    dict(key="gears", name="Corrected GEARS", color="#F3946C"),
    dict(key="gears_set_transformer", name="GEARS + Set Transformer", color="#88CEBC"),
    dict(key="gears_residual_set_transformer", name="GEARS + Residual Set Transformer", color="#DC86B8"),
]
METRICS = [
    dict(key="pearson_delta", title="Pearson delta ↑", lower_is_better=False,
         min=0.50, max=1.00, major=0.10, tick_format="0.0"),
    dict(key="de_mse", title="DE MSE ↓", lower_is_better=True,
         min=0, max=0.50, major=0.10, tick_format="0.0"),
    dict(key="all_gene_mse", title="All-gene MSE ↓", lower_is_better=True,
         min=0, max=0.008, major=0.004, tick_format="0.000"),
]
TABLE = [
    [("0.913", "0.010"), ("0.0894", "0.0228"), ("0.00189", "0.00047")],
    [("0.639", "0.035"), ("0.400", "0.072"), ("0.00481", "0.00093")],
    [("0.675", "0.018"), ("0.134", "0.008"), ("0.00511", "0.00118")],
    [("0.605", "0.072"), ("0.214", "0.027"), ("0.00476", "0.00081")],
    [("0.672", "0.017"), ("0.139", "0.016"), ("0.00496", "0.00112")],
]
verification = json.loads((SOURCE / "verification.json").read_text())
assert verification["status"] == "passed"
assert verification["split_seeds"] == [1, 2, 3, 4, 5]
assert verification["test_pairs_per_split"] == 26
for name in ("norman_metric_summary.csv", "split_scores.csv"):
    assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == verification["artifact_sha256"][name]

with (SOURCE / "norman_metric_summary.csv").open(newline="") as file:
    summaries = list(csv.DictReader(file))
with (SOURCE / "split_scores.csv").open(newline="") as file:
    split_rows = list(csv.DictReader(file))
by_model = {record["model"]: record for record in summaries}
assert len(by_model) == len(summaries) == len(MODELS)
assert set(by_model) == {row["key"] for row in MODELS}

def format_as_table(value, label):
    return f"{value:.{len(label.split('.')[1])}f}"

for index, metric in enumerate(METRICS):
    key = metric["key"]
    estimates = []
    for model, row in zip(MODELS, TABLE, strict=True):
        record = by_model[model["key"]]
        trials = [run for run in split_rows if run["model"] == model["key"]]
        assert sorted(int(run["split_seed"]) for run in trials) == verification["split_seeds"]
        values = [float(run[key]) for run in trials]
        assert all(int(run["pairs"]) == verification["test_pairs_per_split"] for run in trials)
        mean, sd = float(record[f"{key}_mean"]), float(record[f"{key}_sd"])
        assert math.isclose(mean, statistics.mean(values), rel_tol=1e-12)
        assert math.isclose(sd, statistics.stdev(values), rel_tol=1e-12)
        label, sd_label = row[index]
        assert format_as_table(mean, label) == label
        assert format_as_table(sd, sd_label) == sd_label
        assert metric["min"] < mean - sd < mean + sd < metric["max"]
        estimates.append(dict(model, mean=mean, sd=sd, n_splits=5, label=label))
    choose = min if metric["lower_is_better"] else max
    winner = choose(row["mean"] for row in estimates)
    for row in estimates:
        row["best"] = row["mean"] == winner
    metric["estimates"] = estimates

data = {
    "title": "Held-out perturbation prediction on the Norman dataset",
    "comparison": "Norman held-out perturbation response test",
    "source_csv": "Codex Outputs/outputs/norman-response-test/norman_metric_summary.csv",
    "scope": "Five matched test splits, each with 26 held-out perturbation pairs.",
    "interval": "Mean ± 1 sample SD across the five split scores (ddof=1).",
    "metric_context": " ".join(verification["metrics"][key] for key in ("pearson_delta", "de_mse", "all_gene_mse")),
    "coordinate_precision_decimal_places": 12,
    "metrics": METRICS,
}
(SOURCE / "figure_data.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
print("All 15 means and sample SDs match the supplied table and the five split scores.")
