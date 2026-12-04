"""Norman Pearson-delta and residual-from-additive test metrics.

Adds four metrics to the unchanged five-model Norman final tests (additive,
fitted linear, corrected GEARS, Set Transformer, residual Set Transformer):

  pearson_delta        corr(pred - ctrl, truth - ctrl) over all 5,045 genes
  pearson_delta_de     the same on each pair's 20 DE genes
  residual_pearson     corr(pred - additive, truth - additive) over all genes
  residual_pearson_de  the same on the 20 DE genes

ctrl is the committed training-control mean used by the additive baseline;
additive is the committed additive prediction. Truth, DE indices, cells and
controls are the verified additive test targets used by every committed score.
The original four GEARS metrics are recomputed with the pinned scorer and must
reproduce each model's committed test score, which validates every prediction
before a new metric is reported. Undefined correlations stay missing and are
counted, instead of the scorer's zero substitution. No fitting, checkpoint
selection or test-dependent tuning occurs.

Commands (all outputs under <runtime-root>/outputs/norman-delta-metrics):
  predict  CPU inference of the 15 published neural checkpoints (filterable)
  score    eight metrics per model and split, with reproduction checks
  summary  five-split mean/SD and paired differences
"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import importlib.util
import json
import sys

import h5py
import numpy as np
import torch

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "scripts"))
from norman_neural_test import (  # noqa: E402  (also binds scripts/norman_additive helpers)
    CPUUnpickler, METRICS, assigned_controls, check_artifact, check_bundle, check_frozen_bundle, digest,
    independent_scores, json_bytes, predict_means, read_column, read_control_rows, read_csv, read_json,
    require, select_test_cells, shared, tensor_digest,
)

CONTRACT_PATH = REPOSITORY / "configs/norman_corrected_neural_test.json"
TRAINING_PATH = REPOSITORY / "configs/norman_training.json"
SPLITS = REPOSITORY / "splits/norman"
ADDITIVE = REPOSITORY / "results/norman/additive"
LINEAR = REPOSITORY / "results/norman/linear"
NEURAL_TEST = REPOSITORY / "results/norman/corrected-neural/evaluation"
OUTPUT = "outputs/norman-delta-metrics"
NEURAL = ("gears", "gears_set_transformer", "gears_residual_set_transformer")
MODELS = ("additive", "linear") + NEURAL
NEW_METRICS = ("pearson_delta", "pearson_delta_de", "residual_pearson", "residual_pearson_de")
ALL_METRICS = METRICS + NEW_METRICS
REPRODUCTION_TOLERANCE = 1e-6


def run_id(model, seed):
    return f"{model}_split{seed}_train101"


def load_targets(runtime, seed, contract, scorer_path):
    """Verified additive test targets for one split (same checks as the corrected runner)."""
    target_dir = runtime / f"outputs/norman-additive-evaluation/seed_{seed}/test"
    summary = check_bundle(target_dir)
    config = read_json(target_dir / "evaluation_config.json")
    require(read_json(target_dir / "verification_report.json")["status"] == "passed",
            f"Baseline targets have not been verified: {target_dir}")
    require(config["partition"] == "test" and config["split_seed"] == seed and config["metrics"] == list(METRICS),
            "Wrong baseline test panel")
    require(config["source_sha256"] == contract["source_h5ad_sha256"] and
            config["split_bundle_sha256"] == contract["split_bundle_sha256"], "Baseline source/split mismatch")
    # main's gears/inference.py adds a training-only helper; score with the pinned scorer file itself.
    require(config["original_scorer_sha256"] == config["team_scorer_sha256"] ==
            contract["scorer_sha256"] == digest(scorer_path), "Scorer differs from the pinned test contract")
    manifest = read_json(SPLITS / f"seed_{seed}/manifest.json")
    pairs, cells = select_test_cells(read_csv(SPLITS / f"seed_{seed}/cell_assignments.csv.gz"), manifest)
    require(cells == read_csv(target_dir / "evaluation_cells.csv.gz") and pairs == config["conditions"],
            "Baseline test cell/condition selection differs")
    genes = read_csv(SPLITS / "expression_genes.csv")
    ids, names = np.array([r["gene_id"] for r in genes]), np.array([r["gene_name"] for r in genes])
    with np.load(target_dir / "scoring_inputs.npz", allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    require(np.array_equal(arrays["pert_cat"], pairs) and np.array_equal(arrays["gene_ids"], ids) and
            np.array_equal(arrays["gene_names"], names), "Baseline target axes changed")
    require(np.array_equal(arrays["truth_de"], np.take_along_axis(arrays["truth"], arrays["de_indices"], axis=1)),
            "Baseline DE slice differs")
    committed = read_json(ADDITIVE / f"evaluation/seed_{seed}/test/summary.json")["metrics"]
    require(summary["metrics"] == committed, "Runtime additive targets differ from the committed additive test")
    return pairs, cells, ids, arrays


def committed_rows(path, conditions, gene_ids, key):
    """Rows of a committed (condition x gene) prediction file, aligned to the requested conditions."""
    with np.load(path, allow_pickle=False) as saved:
        require(np.array_equal(saved["gene_ids"], gene_ids), f"Gene axis differs: {path}")
        lookup = {str(c): i for i, c in enumerate(saved["conditions"])}
        require(all(c in lookup for c in conditions), f"Missing conditions: {path}")
        return saved[key][[lookup[c] for c in conditions]].astype(np.float64)


def checkpoint_source(contract, model):
    matches = [s for s in contract["sources"] if model in s["models"]]
    require(len(matches) == 1, f"Expected exactly one checkpoint source for {model}")
    return matches[0]


def load_checkpoint(contract, model_name, seed):
    """Published corrected checkpoint, byte-checked against the corrected-neural contract pins."""
    source = checkpoint_source(contract, model_name)
    name = run_id(model_name, seed)
    directory = REPOSITORY / "results/norman" / source["result_namespace"] / name
    pinned = {a["path"]: a for a in source["artifacts"]}
    for file in ("config.pkl", "model.pt", "results.json"):
        relative = f"results/norman/{source['result_namespace']}/{name}/{file}"
        require(relative in pinned, f"Checkpoint file is not pinned by the contract: {relative}")
        check_artifact(directory / file, pinned[relative])
    record = read_json(directory / "results.json")
    history = record["validation_history"]
    require(record["run_id"] == name and record["model"] == model_name and record["split_seed"] == seed and
            record["training_seed"] == 101 and record["split_bundle_sha256"] == contract["split_bundle_sha256"],
            f"Checkpoint identity differs: {directory}")
    require(len(history) == 20 and record["selection_metric"] == contract["selection_metric"] and
            not record["test_evaluated"], f"Checkpoint budget/selection/exposure differs: {directory}")
    best = int(np.argmin([row["mse_de"] for row in history]))
    require(record["best_epoch"] == best + 1 and record["selected_validation"] == history[best],
            f"Checkpoint is not the recorded validation minimum: {directory}")
    with (directory / "config.pkl").open("rb") as stream:
        config = CPUUnpickler(stream).load()
    pert_agg = read_json(TRAINING_PATH)["models"][model_name]["pert_agg"]
    require(config["num_genes"] == 5045 and config["num_perts"] == 9853 and config["hidden_size"] == 64 and
            config["pert_agg"] == pert_agg and config["coexpression_batching"] == contract["coexpression_batching"],
            "Checkpoint configuration differs")
    for graph, prefix in (("coexpress", "G_coexpress"), ("go", "G_go")):
        require(tensor_digest(config[prefix], config[prefix + "_weight"]) == record["graph_sha256"][graph],
                "Checkpoint graph differs from training record")
    config["device"] = "cpu"
    spec = importlib.util.spec_from_file_location("norman_delta_model", REPOSITORY / "gears/model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.GEARS_Model(config)
    weights = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    if next(iter(weights)).startswith("module."):
        weights = {key[7:]: value for key, value in weights.items()}
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model


def check_reproduction(scorer, pairs, prediction, arrays, committed, label):
    scoring = shared.make_scorer_inputs(pairs, prediction, arrays["truth"], arrays["de_indices"])
    scores, per_pair, _, _ = shared.score_inputs(scorer, scoring)
    independent_scores(scoring, scores)
    gap = max(abs(scores[k] - committed[k]) for k in METRICS)
    require(gap <= REPRODUCTION_TOLERANCE, f"{label} did not reproduce its committed test score (gap {gap:.3g})")
    return scores, per_pair, gap


def predict(runtime, source, scorer_path, models, seeds, overwrite):
    contract = read_json(CONTRACT_PATH)
    require(check_frozen_bundle(SPLITS)["bundle_sha256"] == contract["split_bundle_sha256"], "Frozen splits changed")
    require(digest(source) == contract["source_h5ad_sha256"], "Source H5AD differs from the test contract")
    inference = contract["inference"]
    torch.set_num_threads(inference["threads"])
    torch.manual_seed(101)
    scorer = shared.load_scorer(reference=scorer_path, team=scorer_path)
    nodes = [row["gene_name"] for row in read_csv(SPLITS / "perturbation_nodes.csv")]
    output = runtime / OUTPUT / "predictions"
    output.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        todo = [m for m in models if overwrite or not (output / f"{run_id(m, seed)}.npz").exists()]
        if not todo:
            continue
        pairs, cells, genes, arrays = load_targets(runtime, seed, contract, scorer_path)
        with h5py.File(source, "r") as h:
            require(np.array_equal(read_column(h["var"], "gene_id"), genes), "Source gene axis differs")
            inputs, _ = assigned_controls(cells, read_csv(SPLITS / "evaluation_control_schedule.csv.gz"),
                                          read_csv(SPLITS / "control_assignments.csv.gz"),
                                          read_column(h["obs"], "cell_barcode"), read_column(h["obs"], "condition"))
            control_rows = np.unique(inputs)
            controls, _ = read_control_rows(h["X"], control_rows)
        for model_name in todo:
            name = run_id(model_name, seed)
            model = load_checkpoint(contract, model_name, seed)
            prediction, counts, _, _, seconds = predict_means(model, controls, control_rows, inputs, cells, pairs,
                                                              nodes, inference["batch_size"])
            committed = read_json(NEURAL_TEST / name / "summary.json")["metrics"]
            _, _, gap = check_reproduction(scorer, pairs, prediction, arrays, committed, name)
            np.savez_compressed(output / f"{name}.npz", prediction=prediction, counts=counts, pairs=np.asarray(pairs))
            print(json.dumps({"predicted": name, "reproduction_gap": gap, "inference_seconds": round(seconds, 1)}),
                  flush=True)
            del model


def pearson(a, b):
    """Pearson correlation, or NaN when either vector is constant."""
    ac, bc = a - a.mean(), b - b.mean()
    denominator = np.linalg.norm(ac) * np.linalg.norm(bc)
    return float(ac @ bc / denominator) if denominator > 0 else float("nan")


def new_metrics(prediction, truth, de_indices, control, additive, residual_defined):
    rows = []
    for i in range(len(prediction)):
        p, t, de = prediction[i], truth[i], de_indices[i]
        row = {"pearson_delta": pearson(p - control, t - control),
               "pearson_delta_de": pearson((p - control)[de], (t - control)[de])}
        if residual_defined:
            row["residual_pearson"] = pearson(p - additive[i], t - additive[i])
            row["residual_pearson_de"] = pearson((p - additive[i])[de], (t - additive[i])[de])
        else:
            row["residual_pearson"] = row["residual_pearson_de"] = float("nan")
        rows.append(row)
    return rows


def check_new_metrics(prediction, truth, de_indices, control, additive, residual_defined, rows):
    """Recompute with np.corrcoef as an independent implementation."""
    def corr(a, b):
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])
    for i, row in enumerate(rows):
        p, t, de = prediction[i], truth[i], de_indices[i]
        expected = {"pearson_delta": corr(p - control, t - control),
                    "pearson_delta_de": corr((p - control)[de], (t - control)[de])}
        if residual_defined:
            expected["residual_pearson"] = corr(p - additive[i], t - additive[i])
            expected["residual_pearson_de"] = corr((p - additive[i])[de], (t - additive[i])[de])
        for key, value in expected.items():
            require(np.isclose(row[key], value, rtol=1e-10, atol=1e-12, equal_nan=True),
                    f"Independent {key} check failed for pair {i}")


def score(runtime, scorer_path, sensitivity_dir, seeds):
    contract = read_json(CONTRACT_PATH)
    require(check_frozen_bundle(SPLITS)["bundle_sha256"] == contract["split_bundle_sha256"], "Frozen splits changed")
    scorer = shared.load_scorer(reference=scorer_path, team=scorer_path)
    output = runtime / OUTPUT
    (output / "per_condition").mkdir(parents=True, exist_ok=True)
    split_rows, reproduction = [], {}
    for seed in seeds:
        pairs, _, genes, arrays = load_targets(runtime, seed, contract, scorer_path)
        additive = committed_rows(ADDITIVE / "predictions/predictions.npz", pairs, genes, "additive_mean")
        require(np.array_equal(additive, arrays["pred"]), "Committed additive prediction differs from scored targets")
        with np.load(ADDITIVE / "predictions/predictions.npz", allow_pickle=False) as saved:
            control = saved["control_mean"].astype(np.float64)
        candidates = [("additive", "published", additive, ADDITIVE / f"evaluation/seed_{seed}/test/summary.json"),
                      ("linear", "published",
                       committed_rows(LINEAR / f"fits/seed_{seed}/predictions.npz", pairs, genes, "predicted_mean"),
                       LINEAR / f"evaluation/seed_{seed}/test/summary.json")]
        for model_name in NEURAL:
            path = output / "predictions" / f"{run_id(model_name, seed)}.npz"
            require(path.exists(), f"Missing neural prediction (run predict first): {path}")
            with np.load(path, allow_pickle=False) as saved:
                require(np.array_equal(saved["pairs"], pairs), f"Prediction condition axis differs: {path}")
                candidates.append((model_name, "published", saved["prediction"].astype(np.float64),
                                   NEURAL_TEST / run_id(model_name, seed) / "summary.json"))
        if sensitivity_dir is not None and seed == 1:
            for model_name in ("gears", "gears_residual_set_transformer"):
                path = sensitivity_dir / f"gamma0.9_{run_id(model_name, seed)}_predicted_means.npz"
                if path.exists():
                    with np.load(path, allow_pickle=False) as saved:
                        candidates.append((model_name, "gamma0.9", saved["prediction"].astype(np.float64), None))

        for model_name, variant, prediction, committed_path in candidates:
            label = f"{model_name}_{variant}_split{seed}"
            if committed_path is not None:
                scores, per_pair, gap = check_reproduction(scorer, pairs, prediction, arrays,
                                                           read_json(committed_path)["metrics"], label)
                reproduction[label] = gap
            else:
                scoring = shared.make_scorer_inputs(pairs, prediction, arrays["truth"], arrays["de_indices"])
                scores, per_pair, _, _ = shared.score_inputs(scorer, scoring)
                independent_scores(scoring, scores)
            residual_defined = model_name != "additive"
            rows = new_metrics(prediction, arrays["truth"], arrays["de_indices"], control, additive, residual_defined)
            check_new_metrics(prediction, arrays["truth"], arrays["de_indices"], control, additive,
                              residual_defined, rows)
            per_condition = [{"model": model_name, "variant": variant, "split_seed": seed, "canonical_condition": pair,
                              **per_pair[pair], **rows[i]} for i, pair in enumerate(pairs)]
            shared.write_csv(output / "per_condition" / f"{label}.csv", per_condition)
            split_row = {"model": model_name, "variant": variant, "split_seed": seed, "n_pairs": len(pairs), **scores}
            for key in NEW_METRICS:
                values = np.array([r[key] for r in rows])
                defined = np.isfinite(values)
                split_row[key] = float(values[defined].mean()) if defined.any() else float("nan")
                split_row[f"{key}_undefined"] = int((~defined).sum()) if residual_defined or "delta" in key else ""
            split_rows.append(split_row)
            print(json.dumps({"scored": label, **{k: round(split_row[k], 6) for k in ALL_METRICS}}), flush=True)

    shared.write_csv(output / "split_metrics.csv", split_rows)
    record = {"status": "scored", "reproduction_gap": reproduction,
              "max_reproduction_gap": max(reproduction.values()),
              "contract_sha256": digest(CONTRACT_PATH), "scorer_sha256": digest(scorer_path),
              "runner_sha256": digest(Path(__file__)),
              "created_at": datetime.now(ZoneInfo("America/New_York")).isoformat()}
    (output / "score_record.json").write_bytes(json_bytes(record))


def mean_sd(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        return float("nan"), float("nan")
    return float(values.mean()), float(values.std(ddof=1))


def summary(runtime):
    output = runtime / OUTPUT
    rows = read_csv(output / "split_metrics.csv")
    published = {(r["model"], int(r["split_seed"])): r for r in rows if r["variant"] == "published"}
    require(set(published) == {(m, s) for m in MODELS for s in range(1, 6)}, "Every model needs all five splits")

    def values(model, metric):
        return [float(published[(model, s)][metric]) if published[(model, s)][metric] != "" else float("nan")
                for s in range(1, 6)]

    stats = []
    for model in MODELS:
        for metric in ALL_METRICS:
            if model == "additive" and metric.startswith("residual"):
                continue
            mean, sd = mean_sd(values(model, metric))
            undefined = sum(int(published[(model, s)][f"{metric}_undefined"] or 0) for s in range(1, 6)) \
                if metric in NEW_METRICS else ""
            stats.append({"model": model, "metric": metric, "n_splits": 5, "mean": mean,
                          "sample_standard_deviation": sd, "undefined_pairs": undefined})
    differences = []
    for model, reference, metrics in ([(m, "additive", METRICS + NEW_METRICS[:2]) for m in MODELS[1:]] +
                                      [(m, "gears", ALL_METRICS) for m in NEURAL[1:]]):
        for metric in metrics:
            delta = np.array(values(model, metric)) - np.array(values(reference, metric))
            mean, sd = mean_sd(delta)
            differences.append({"model": model, "reference": reference, "metric": metric, "n_splits": 5,
                                "mean_difference": mean, "sample_standard_deviation": sd,
                                "splits_model_higher": int((delta > 0).sum())})
    shared.write_csv(output / "metric_summary.csv", stats)
    shared.write_csv(output / "paired_difference_summary.csv", differences)

    by = {(r["model"], r["metric"]): r for r in stats}

    def cell(model, metric):
        r = by.get((model, metric))
        return "n/a" if r is None else f"{r['mean']:.4f} ± {r['sample_standard_deviation']:.4f}"

    lines = ["# Norman Pearson-delta and residual metrics (five-split final test)", "",
             "Mean ± sample SD across the five frozen splits (26 test pairs each). Delta metrics subtract the "
             "training-control mean; residual metrics subtract the additive prediction (not applicable to additive).",
             "", "| Model | " + " | ".join(ALL_METRICS) + " |", "|---|" + "---:|" * len(ALL_METRICS)]
    lines += [f"| {m} | " + " | ".join(cell(m, k) for k in ALL_METRICS) + " |" for m in MODELS]
    gamma = [r for r in rows if r["variant"] == "gamma0.9"]
    if gamma:
        lines += ["", "## Learning-rate sensitivity (split 1 only)", "",
                  "| Model | Schedule | " + " | ".join(ALL_METRICS) + " |", "|---|---|" + "---:|" * len(ALL_METRICS)]
        for r in [published[(r["model"], 1)] for r in gamma] + gamma:
            schedule = "gamma 0.5 (published)" if r["variant"] == "published" else "gamma 0.9"
            lines.append(f"| {r['model']} | {schedule} | " + " | ".join(f"{float(r[k]):.4f}" for k in ALL_METRICS) + " |")
    lines += ["", "Original four metrics are recomputed with the pinned GEARS scorer and reproduce every committed "
              f"test score (max gap {read_json(output / 'score_record.json')['max_reproduction_gap']:.2e}). "
              "Undefined correlations are excluded and counted in metric_summary.csv. Split-level statistics are "
              "descriptive; five splits do not support a formal significance test.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("predict", "score", "summary"))
    parser.add_argument("--runtime-root", type=Path, required=True,
                        help="Holds verified additive targets (outputs/norman-additive-evaluation) and receives outputs")
    parser.add_argument("--source", type=Path, help="Norman perturb_processed.h5ad (predict only)")
    parser.add_argument("--scorer", type=Path, help="gears/inference.py matching the contract scorer_sha256")
    parser.add_argument("--models", nargs="+", choices=NEURAL, default=list(NEURAL), help="predict: models to infer")
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)),
                        help="predict/score: split seeds (summary always needs all five)")
    parser.add_argument("--overwrite", action="store_true", help="predict: redo existing predictions")
    parser.add_argument("--sensitivity-dir", type=Path,
                        help="score: norman_lr_sensitivity_test.py split-1 output, to add gamma=0.9 rows if present")
    args = parser.parse_args()
    runtime = args.runtime_root.resolve()
    require(not runtime.is_relative_to(REPOSITORY) and not REPOSITORY.is_relative_to(runtime),
            "Runtime must be separate from the source checkout")
    shared.ROOT = runtime
    if args.command == "predict":
        require(args.source is not None and args.scorer is not None, "predict needs --source and --scorer")
        predict(runtime, args.source.resolve(), args.scorer.resolve(), args.models, args.seeds, args.overwrite)
    elif args.command == "score":
        require(args.scorer is not None, "score needs --scorer")
        score(runtime, args.scorer.resolve(), args.sensitivity_dir.resolve() if args.sensitivity_dir else None,
              args.seeds)
    else:
        summary(runtime)


if __name__ == "__main__":
    main()
