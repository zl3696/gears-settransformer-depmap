"""Learning-rate schedule sensitivity: matched Norman split-1 final-test scoring.

Scores the published split-1 GEARS and residual Set Transformer checkpoints and
their retrained gamma=0.9 counterparts (configs/norman_training_lr_sensitivity.json)
under the unchanged corrected-neural test contract: the same verified additive
test targets, cells, frozen controls, genes, DE indices, CPU batch-32 inference
and four-metric GEARS scorer. Published checkpoints must reproduce their committed
corrected-neural test scores, which validates this runner before new scores are
reported. No reselection, refit or test-dependent tuning occurs.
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
    CPUUnpickler, METRICS, assigned_controls, check_bundle, check_frozen_bundle, digest,
    independent_scores, json_bytes, predict_means, read_column, read_control_rows, read_csv,
    read_json, require, select_test_cells, shared, tensor_digest,
)

CONTRACT_PATH = REPOSITORY / "configs/norman_corrected_neural_test.json"
SENSITIVITY_PATH = REPOSITORY / "configs/norman_training_lr_sensitivity.json"
SEED = 1
MODELS = ("gears", "gears_residual_set_transformer")
PUBLISHED = {"gears": "results/norman/coexpression_shared_v1",
             "gears_residual_set_transformer": "results/norman/residual_comparison_v1"}
NAMESPACE = "outputs/norman-benchmark/lr_gamma0.9_v1"
COMMITTED_TEST = REPOSITORY / "results/norman/corrected-neural/evaluation"
OUTPUT = "outputs/norman-lr-sensitivity-test/split1"


def load_targets(runtime, splits, contract, scorer_path):
    """Exact verified additive split-1 test targets (same checks as the historical runner)."""
    target_dir = runtime / f"outputs/norman-additive-evaluation/seed_{SEED}/test"
    summary = check_bundle(target_dir)
    config = read_json(target_dir / "evaluation_config.json")
    require(read_json(target_dir / "verification_report.json")["status"] == "passed",
            "Baseline targets have not been verified")
    require(config["partition"] == "test" and config["split_seed"] == SEED and config["metrics"] == list(METRICS),
            "Wrong baseline test panel")
    require(config["source_sha256"] == contract["source_h5ad_sha256"] and
            config["split_bundle_sha256"] == contract["split_bundle_sha256"], "Baseline source/split mismatch")
    # main's gears/inference.py adds a training-only helper; score with the pinned scorer file itself.
    require(config["original_scorer_sha256"] == config["team_scorer_sha256"] ==
            contract["scorer_sha256"] == digest(scorer_path), "Scorer differs from the pinned test contract")
    manifest = read_json(splits / f"seed_{SEED}/manifest.json")
    pairs, cells = select_test_cells(read_csv(splits / f"seed_{SEED}/cell_assignments.csv.gz"), manifest)
    require(cells == read_csv(target_dir / "evaluation_cells.csv.gz") and pairs == config["conditions"],
            "Baseline test cell/condition selection differs")
    genes = read_csv(splits / "expression_genes.csv")
    ids, names = np.array([r["gene_id"] for r in genes]), np.array([r["gene_name"] for r in genes])
    with np.load(target_dir / "scoring_inputs.npz", allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    require(np.array_equal(arrays["pert_cat"], pairs) and np.array_equal(arrays["gene_ids"], ids) and
            np.array_equal(arrays["gene_names"], names), "Baseline target axes changed")
    return summary, pairs, cells, ids, names, arrays


def load_checkpoint(directory, model_name, variant):
    record = read_json(directory / "results.json")
    history = record["validation_history"]
    require(record["model"] == model_name and record["split_seed"] == SEED and record["training_seed"] == 101,
            f"Checkpoint identity differs: {directory}")
    require(len(history) == 20 and record["selection_metric"] == "mse_de" and not record["test_evaluated"],
            f"Checkpoint budget/selection/exposure differs: {directory}")
    best = int(np.argmin([row["mse_de"] for row in history]))
    require(record["best_epoch"] == best + 1 and record["selected_validation"] == history[best],
            f"Checkpoint is not the recorded validation minimum: {directory}")
    if variant == "gamma0.9":
        require(record["protocol_sha256"] == digest(SENSITIVITY_PATH) and record["scheduler_gamma"] == 0.9,
                "Retrained checkpoint does not use the sensitivity protocol")
    with (directory / "config.pkl").open("rb") as stream:
        config = CPUUnpickler(stream).load()
    pert_agg = read_json(SENSITIVITY_PATH)["models"][model_name]["pert_agg"]
    require(config["num_genes"] == 5045 and config["num_perts"] == 9853 and config["hidden_size"] == 64 and
            config["pert_agg"] == pert_agg and config["coexpression_batching"] == "shared",
            "Checkpoint configuration differs")
    for name, prefix in (("coexpress", "G_coexpress"), ("go", "G_go")):
        require(tensor_digest(config[prefix], config[prefix + "_weight"]) == record["graph_sha256"][name],
                "Checkpoint graph differs from training record")
    config["device"] = "cpu"
    spec = importlib.util.spec_from_file_location("norman_sensitivity_model", REPOSITORY / "gears/model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.GEARS_Model(config)
    weights = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    if next(iter(weights)).startswith("module."):
        weights = {key[7:]: value for key, value in weights.items()}
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model, record


def run(runtime, training_root, source, scorer_path, allow_missing):
    contract = read_json(CONTRACT_PATH)
    splits = REPOSITORY / "splits/norman"
    require(check_frozen_bundle(splits)["bundle_sha256"] == contract["split_bundle_sha256"], "Frozen splits changed")
    require(digest(source) == contract["source_h5ad_sha256"], "Source H5AD differs from baseline")
    inference = contract["inference"]
    torch.set_num_threads(inference["threads"])
    torch.manual_seed(101)
    baseline, pairs, cells, genes, names, arrays = load_targets(runtime, splits, contract, scorer_path)
    scorer = shared.load_scorer(reference=scorer_path, team=scorer_path)
    original, _, _, _ = shared.score_inputs(scorer, arrays)
    require(original == baseline["metrics"], "Historical additive test score was not reproduced")
    nodes = [row["gene_name"] for row in read_csv(splits / "perturbation_nodes.csv")]
    with h5py.File(source, "r") as h:
        require(np.array_equal(read_column(h["var"], "gene_id"), genes) and
                np.array_equal(read_column(h["var"], "gene_name"), names), "Source gene axis differs")
        inputs, _ = assigned_controls(cells, read_csv(splits / "evaluation_control_schedule.csv.gz"),
                                      read_csv(splits / "control_assignments.csv.gz"),
                                      read_column(h["obs"], "cell_barcode"), read_column(h["obs"], "condition"))
        control_rows = np.unique(inputs)
        controls, _ = read_control_rows(h["X"], control_rows)

    output = runtime / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    rows = [{"model": "additive", "variant": "published", "best_epoch": "", "validation_mse_de": "",
             **baseline["metrics"]}]
    reproduction = {}
    for model_name in MODELS:
        run_id = f"{model_name}_split{SEED}_train101"
        for variant, directory in (("published", REPOSITORY / PUBLISHED[model_name] / run_id),
                                   ("gamma0.9", training_root / NAMESPACE / run_id)):
            if not (directory / "results.json").exists():
                require(allow_missing and variant == "gamma0.9", f"Missing checkpoint: {directory}")
                print(json.dumps({"skipped_missing": str(directory)}), flush=True)
                continue
            model, record = load_checkpoint(directory, model_name, variant)
            prediction, counts, _, _, seconds = predict_means(model, controls, control_rows, inputs, cells, pairs,
                                                              nodes, inference["batch_size"])
            scoring = shared.make_scorer_inputs(pairs, prediction, arrays["truth"], arrays["de_indices"])
            scores, per_pair, flags, _ = shared.score_inputs(scorer, scoring)
            independent_scores(scoring, scores)
            if variant == "published":
                committed = read_json(COMMITTED_TEST / run_id / "summary.json")["metrics"]
                gap = max(abs(scores[k] - committed[k]) for k in METRICS)
                require(gap <= 1e-6, f"Published {run_id} did not reproduce its committed test score (gap {gap:.3g})")
                reproduction[run_id] = gap
            label = f"{variant}_{run_id}"
            np.savez_compressed(output / f"{label}_predicted_means.npz", prediction=prediction, counts=counts)
            shared.write_csv(output / f"{label}_per_condition_metrics.csv",
                             [{"model": model_name, "variant": variant, "canonical_condition": pair,
                               "target_cells": int(counts[i]), **per_pair[pair], **flags[pair]}
                              for i, pair in enumerate(pairs)])
            rows.append({"model": model_name, "variant": variant, "best_epoch": record["best_epoch"],
                         "validation_mse_de": record["selected_validation"]["mse_de"], **scores})
            print(json.dumps({"scored": label, "metrics": scores, "inference_seconds": round(seconds, 1)}), flush=True)
            del model

    shared.write_csv(output / "split1_metrics.csv", rows)
    table = ["# Norman learning-rate sensitivity (split 1, final test)", "",
             "Original GEARS schedule: StepLR gamma=0.5 per epoch (lr ~1e-9 by epoch 20). Sensitivity: gamma=0.9 "
             "(lr ~1.4e-4 by epoch 20), every other training setting unchanged; gamma fixed before training.", "",
             "| Model | Schedule | Best epoch | Val DE MSE | Test MSE | Test DE MSE | Test Pearson | Test DE Pearson |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        schedule = "-" if r["model"] == "additive" else ("gamma 0.5 (published)" if r["variant"] == "published" else "gamma 0.9")
        val = f"{r['validation_mse_de']:.4f}" if r["validation_mse_de"] != "" else "-"
        table.append(f"| {r['model']} | {schedule} | {r['best_epoch'] or '-'} | {val} | " +
                     " | ".join(f"{r[k]:.6f}" for k in METRICS) + " |")
    table += ["", "Scored with the unchanged corrected-neural contract (same cells, frozen controls, 5,045 genes, "
              "20 DE indices, CPU batch 32, pinned scorer). Published checkpoints reproduced their committed test "
              f"scores (max absolute gap {max(reproduction.values(), default=0):.2e}). One split only: descriptive, "
              "not a significance test. Split-1 test outcomes were previously exposed.", ""]
    (output / "report.md").write_text("\n".join(table), encoding="utf-8")
    summary = {"status": "complete", "split_seed": SEED, "rows": rows, "published_reproduction_gap": reproduction,
               "contract_sha256": digest(CONTRACT_PATH), "sensitivity_protocol_sha256": digest(SENSITIVITY_PATH),
               "runner_sha256": digest(Path(__file__)), "scorer_sha256": digest(scorer_path),
               "created_at": datetime.now(ZoneInfo("America/New_York")).isoformat()}
    (output / "summary.json").write_bytes(json_bytes(summary))
    print("\n".join(table), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True,
                        help="Holds verified additive targets (outputs/norman-additive-evaluation) and receives outputs")
    parser.add_argument("--training-root", type=Path, required=True, help="Output root used by norman_train.py")
    parser.add_argument("--source", type=Path, required=True, help="Norman perturb_processed.h5ad")
    parser.add_argument("--scorer", type=Path, required=True,
                        help="gears/inference.py file matching the contract scorer_sha256")
    parser.add_argument("--allow-missing", action="store_true", help="Skip retrained checkpoints not yet trained")
    args = parser.parse_args()
    runtime = args.runtime_root.resolve()
    require(not runtime.is_relative_to(REPOSITORY) and not REPOSITORY.is_relative_to(runtime),
            "Runtime must be separate from the source checkout")
    shared.ROOT = runtime
    run(runtime, args.training_root.resolve(), args.source.resolve(), args.scorer.resolve(), args.allow_missing)


if __name__ == "__main__":
    main()
