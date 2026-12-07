"""Target-free prediction from a saved ensemble; no feature selection or training."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def load_ensemble(path: Path) -> dict:
    bundle = joblib.load(path)
    if bundle.get("format_version") != 1:
        raise ValueError("Unsupported ensemble file format")
    if not bundle.get("members"):
        raise ValueError("The saved ensemble has no members")
    weights = np.asarray([member["weight"] for member in bundle["members"]], dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError("The saved ensemble weights are invalid")
    expected = set().union(*(set(m["features"]) for m in bundle["members"]))
    if set(bundle["required_features"]) != expected:
        raise ValueError("The saved feature schema is inconsistent with the members")
    return bundle


def predict_ensemble(bundle: dict, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Route each compound's descriptors to each member's fixed feature subset."""
    if "energy_diff" in X.columns:
        raise ValueError("Prediction input must contain descriptors only; remove energy_diff")
    if not X.index.is_unique:
        raise ValueError("Compound identifiers must be unique")
    missing = sorted(set(bundle["required_features"]) - set(X.columns))
    if missing:
        raise ValueError("Missing required descriptor columns: " + ", ".join(missing))
    columns, predictions, weights = [], [], []
    for member in bundle["members"]:
        features = X.loc[:, member["features"]].astype(float).replace([np.inf, -np.inf], np.nan)
        prediction = np.asarray(member["model"].predict(features), dtype=float)
        if not np.isfinite(prediction).all():
            raise ValueError(f"Nonfinite prediction from member {member['member']}")
        predictions.append(prediction)
        columns.append(f"member_{member['member']:02d}_eV")
        weights.append(member["weight"])
    matrix = np.vstack(predictions).T
    result = pd.DataFrame({
        "predicted_energy_diff_eV": matrix @ np.asarray(weights),
        "in_training_dataset": [str(case) in set(bundle["training_compounds"]) for case in X.index],
    }, index=X.index)
    result.index.name = "compound"
    components = pd.DataFrame(matrix, index=X.index, columns=columns)
    components.index.name = "compound"
    return result, components


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True,
                        help="CSV: compound ID in the first column, descriptor values in the other columns")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--member-output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for output in (args.output, args.member_output):
        if output is not None and output.exists() and not args.overwrite:
            parser.error(f"Output exists: {output}; use another path or --overwrite")
    bundle = load_ensemble(args.model)
    X = pd.read_csv(args.input, index_col=0)
    result, components = predict_ensemble(bundle, X)
    result.to_csv(args.output)
    if args.member_output:
        components.to_csv(args.member_output)
    print(f"Predicted {len(X)} compounds with {len(bundle['members'])} fixed ensemble members.")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
