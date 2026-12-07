"""Isolated D1 Rec4 training, held-out prediction, and final-model save/load test."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import joblib
from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit
from threadpoolctl import threadpool_limits

from predict_ensemble import load_ensemble, predict_ensemble

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Notebooks/nested_cv"))
from nested_krr import (ValidationConfig, calculate_metrics, feature_names_for_level,
                        load_dataset, original_parameter_grid, tune_training_only)


def json_value(value):
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_value(data), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historical_metrics(repo: Path) -> pd.DataFrame:
    folder = repo / "KRR_ensamble_ML_model/krr_with_82_datapoints_ensemble"
    rows = []
    for level in range(9):
        token = "rec_none" if level == 0 else f"ab{level}"
        source = folder / f"ensemble_cv_metrics_{token}.csv"
        table = pd.read_csv(source)
        row = table.loc[table.Set == "Test"].iloc[0].to_dict()
        rows.append({"recursion_order": level, "source": str(source.relative_to(repo)), **row})
    return pd.DataFrame(rows)


def fit_member(number, X, y, train, holdout, config, grid):
    """Only this phase's training data reach feature selection and tuning."""
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        fitted, audit = tune_training_only(X.iloc[train], y.iloc[train], config, grid)
        model = fitted[config.levels[0]]
        prediction = model["model"].predict(X.iloc[holdout].loc[:, model["features"]])
        if not np.isfinite(prediction).all():
            raise RuntimeError(f"Nonfinite member-holdout prediction: member {number}")
        model["member_holdout_mse"] = float(np.mean((prediction - y.iloc[holdout].to_numpy()) ** 2))
    return {
        "member": number, **model,
        "fit_compounds": X.iloc[train].index.tolist(),
        "weighting_holdout_compounds": X.iloc[holdout].index.tolist(),
        "tuning_folds": audit,
        "elapsed_seconds": time.perf_counter() - start,
    }


def train_phase(X, y, config, grid, folder, workers, protocol):
    folder.mkdir(parents=True, exist_ok=True)
    checkpoints = folder / "members"
    checkpoints.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256()
    fingerprint.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    fingerprint.update(pd.util.hash_pandas_object(y, index=True).to_numpy().tobytes())
    fingerprint.update(json.dumps(X.columns.tolist()).encode())
    signature = json_value({"training_compounds": X.index.tolist(), "data_sha256": fingerprint.hexdigest(),
                            "config": asdict(config),
                            "grid": grid, "protocol": protocol})
    manifest = folder / "training_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            raise RuntimeError("Phase inputs or protocol changed; refusing to reuse checkpoints")
    else:
        write_json(manifest, signature)
    split = ShuffleSplit(n_splits=config.members, test_size=config.member_test_size,
                         random_state=config.seed)
    fitted = {}
    tasks = []
    for number, (train, holdout) in enumerate(split.split(X)):
        checkpoint = checkpoints / f"member_{number:02d}.joblib"
        if checkpoint.exists():
            fitted[number] = joblib.load(checkpoint)
        else:
            tasks.append((number, train, holdout))
    logging.info("%s: %d members complete, fitting %d using %d workers",
                 folder.name, len(fitted), len(tasks), workers)
    if tasks:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            generator = Parallel(n_jobs=workers, return_as="generator_unordered")(
                delayed(fit_member)(number, X, y, train, holdout, config, grid)
                for number, train, holdout in tasks)
            for member in generator:
                number = member["member"]
                temporary = checkpoints / f"member_{number:02d}.joblib.tmp"
                joblib.dump(member, temporary, compress=3)
                temporary.replace(checkpoints / f"member_{number:02d}.joblib")
                fitted[number] = member
                logging.info("%s: member %02d complete (%d/%d), %d features, %.1fs",
                             folder.name, number, len(fitted), config.members,
                             len(member["features"]), member["elapsed_seconds"])
    members = [fitted[number] for number in range(config.members)]
    mse = np.array([0.7 * member["inner_cv_mse"] + 0.3 * member["member_holdout_mse"]
                    for member in members])
    weights = 1.0 / (mse + 1e-6)
    weights /= weights.sum()
    schema = feature_names_for_level(X.columns, config.levels[0])
    union = set().union(*(set(member["features"]) for member in members))
    bundle = {
        "format_version": 1, "dataset": "D1", "recursion_order": config.levels[0],
        "training_compounds": X.index.tolist(),
        "required_features": [feature for feature in schema if feature in union],
        "candidate_features": schema, "protocol": protocol,
        "members": [{"member": member["member"], "model": member["model"],
                     "features": member["features"], "weight": float(weight)}
                    for member, weight in zip(members, weights)],
    }
    joblib.dump(bundle, folder / "ensemble.joblib", compress=3)
    records, audit = [], []
    for member, weight in zip(members, weights):
        records.append({"member": member["member"], "n_features": len(member["features"]),
                        "features": ";".join(member["features"]), "weight": float(weight),
                        "inner_cv_mse": member["inner_cv_mse"],
                        "member_holdout_mse": member["member_holdout_mse"],
                        **member["best_params"]})
        audit.append({key: value for key, value in member.items() if key != "model"})
    pd.DataFrame(records).to_csv(folder / "selected_features_and_weights.csv", index=False)
    write_json(folder / "training_audit.json", {"members": audit})
    write_json(folder / "input_schema.json", {
        "candidate_features": schema, "required_features": bundle["required_features"],
        "target_required_at_prediction": False,
    })
    pd.DataFrame(columns=schema).rename_axis("compound").to_csv(folder / "new_case_template.csv")
    return bundle


def verify_fresh_process(bundle, folder, X):
    X.to_csv(folder / "prediction_inputs.csv", index_label="compound")
    expected, _ = predict_ensemble(bundle, X)
    model = load_ensemble(folder / "ensemble.joblib")
    reloaded, _ = predict_ensemble(model, X)
    np.testing.assert_array_equal(expected.predicted_energy_diff_eV, reloaded.predicted_energy_diff_eV)
    command = [sys.executable, str(Path(__file__).resolve().with_name("predict_ensemble.py")),
               "--model", str(folder / "ensemble.joblib"),
               "--input", str(folder / "prediction_inputs.csv"),
               "--output", str(folder / "predictions_fresh_process.csv"),
               "--member-output", str(folder / "member_predictions.csv"), "--overwrite"]
    # Run outside the code directory, with no targets and no training-module path.
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    subprocess.run(command, cwd=folder, env=environment, check=True)
    external = pd.read_csv(folder / "predictions_fresh_process.csv", index_col=0)
    external.index = external.index.astype(str)
    np.testing.assert_allclose(expected.predicted_energy_diff_eV,
                               external.predicted_energy_diff_eV, rtol=1e-12, atol=1e-12)
    return external


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--level", type=int, default=4, choices=range(9))
    parser.add_argument("--members", type=int, default=20)
    parser.add_argument("--tuning-splits", type=int, default=2)
    parser.add_argument("--sfs-folds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument("--max-features", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    if output.exists() and not args.resume:
        parser.error("Output exists; use another directory or --resume")
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(output / "training.log"), logging.StreamHandler()])
    config = ValidationConfig(outer_splits=1, members=args.members,
                              tuning_splits=args.tuning_splits, sfs_folds=args.sfs_folds,
                              levels=(args.level,), max_features=args.max_features, sfs_jobs=1)
    X, y, dataset = load_dataset(repo, "D1")
    assert len(X) == 82 and not dataset["excluded_compounds"]
    grid = original_parameter_grid("D1")
    hashes = {str(path.relative_to(repo)): sha256(path) for path in [
        repo / "data/all_atomic_features.csv", repo / "data/Diff_&_ratio_rec_coeff_wo.csv",
        repo / "Notebooks/nested_cv/nested_krr.py",
        Path(__file__).resolve(), Path(__file__).with_name("predict_ensemble.py").resolve()]}
    protocol = json_value({
        "purpose": "fixed_historical_candidate_training_and_target_free_prediction_test",
        "candidate": f"AtomF+Rec{args.level}" if args.level else "AtomF",
        "selection_basis": "paper_chosen_D1_Rec4" if args.level == 4 else "explicit_fixed_candidate",
        "fresh_nine_way_model_selection": False,
        "independent_assessment_of_historical_order_selection": False,
        "config": asdict(config), "workers": args.workers,
        "versions": {name: importlib.metadata.version(name)
                     for name in ["numpy", "pandas", "scikit-learn", "mlxtend", "joblib", "scipy"]},
        "source_sha256": hashes,
    })
    root_manifest = output / "run_manifest.json"
    if root_manifest.exists() and json.loads(root_manifest.read_text())["protocol"] != protocol:
        parser.error("Code, data, or protocol changed; refusing checkpoint reuse")
    write_json(root_manifest, {"protocol": protocol, "dataset": dataset,
               "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running"})
    historical_metrics(repo).to_csv(output / "historical_all_metrics.csv", index=False)
    logging.info("D1: all 82 compounds retained; fixed Rec%d; %d members; full SFS search=%s",
                 args.level, config.members, config.max_features is None)
    logging.info("Tuning splits=%d; SFS CV folds=%d; candidate KRR settings=%d",
                 config.tuning_splits, config.sfs_folds, len(grid[args.level]))
    train, test = next(ShuffleSplit(n_splits=1, test_size=0.10, random_state=42).split(X))
    split = {"training_compounds": X.iloc[train].index.tolist(),
             "held_out_compounds": X.iloc[test].index.tolist()}
    write_json(output / "holdout_split.json", split)
    holdout = output / "holdout_73_train_9_test"
    bundle = train_phase(X.iloc[train], y.iloc[train], config, grid, holdout, args.workers, protocol)
    inputs = X.iloc[test].loc[:, feature_names_for_level(X.columns, args.level)]
    predictions = verify_fresh_process(bundle, holdout, inputs)
    assert not predictions.in_training_dataset.any()
    assessment = predictions.copy()
    assessment["reference_energy_diff_eV"] = y.iloc[test]
    assessment["residual_eV"] = assessment.predicted_energy_diff_eV - assessment.reference_energy_diff_eV
    assessment["absolute_error_eV"] = assessment.residual_eV.abs()
    assessment.to_csv(holdout / "assessment.csv")
    metrics = calculate_metrics(y.iloc[test], predictions.predicted_energy_diff_eV)
    write_json(holdout / "metrics.json", {
        "n_train": len(train), "n_test": len(test), "metrics": metrics,
        "scope": "single_holdout_for_fixed_historically_selected_order; not a fresh nine-way benchmark",
        "fresh_process_predictions_match": True,
    })
    logging.info("Held-out inference verified: MAE=%.6f, RMSE=%.6f, R2=%.6f, MaxAE=%.6f eV",
                 metrics["MAE"], metrics["RMSE"], metrics["R2"], metrics["MaxAE"])
    final = output / "final_D1_82"
    deployed = train_phase(X, y, config, grid, final, args.workers, protocol)
    examples = verify_fresh_process(deployed, final, inputs)
    assert examples.in_training_dataset.all()
    write_json(final / "model_info.json", {
        "training_compounds": X.index.tolist(), "n_training_compounds": len(X),
        "members": len(deployed["members"]), "recursion_order": args.level,
        "fresh_process_predictions_match": True,
        "example_inputs_scope": "known training compounds for usage demonstration only; no test metric is computed here",
    })
    manifest = json.loads(root_manifest.read_text())
    manifest.update({"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat()})
    write_json(root_manifest, manifest)
    (output / "RUN_SUMMARY.txt").write_text(
        f"D1 fixed Rec{args.level} deployment test completed.\n"
        f"All 82 compounds retained. {config.members} members per ensemble.\n"
        f"Training-side tuning splits: {config.tuning_splits}; SFS folds: {config.sfs_folds}.\n"
        f"SFS feature cap: {config.max_features}; candidate features: {len(deployed['candidate_features'])}.\n"
        f"Held-out 73/9 metrics: {json.dumps(metrics)}\n"
        "These metrics are conditional on the historically selected recursion order.\n"
        "Both ensembles passed save/load and target-free fresh-process prediction checks.\n"
        "Final deployable model: final_D1_82/ensemble.joblib (trained using all 82 compounds).\n"
        "Known-case examples for that final model are usage demonstrations, not independent tests.\n")
    logging.info("Complete. Final 82-compound model saved at %s", final / "ensemble.joblib")


if __name__ == "__main__":
    main()
