import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit


# -----------------------------------------------------------------------------
# AIRFOIL SINGLE-MODEL EXPERIMENT
#
# AI Scientist may improve the Random Forest by editing the configuration below
# between runs. The output directory controls only where files are written.
# It must never determine the model configuration.
# -----------------------------------------------------------------------------

DATASET_ID = 291
SPLIT_SEED = 42
MODEL_SEEDS = (0, 1, 2, 3, 4)
FINAL_RUN_NAME = "run_5"

# Editable scientific configuration: keep one Random Forest model family.
RF_N_ESTIMATORS = 300
RF_MAX_DEPTH = None
RF_MIN_SAMPLES_LEAF = 2
RF_MAX_FEATURES = 1.0
RF_BOOTSTRAP = True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the single-model Airfoil Noise experiment."
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="run_0",
        help="Output directory; its name does not select model settings.",
    )
    return parser.parse_args()


def strict_json_dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, indent=2, allow_nan=False)
    path.write_text(encoded + "\n", encoding="utf-8")


def make_model(seed):
    """Construct the one model family used throughout the study."""
    return RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        max_features=RF_MAX_FEATURES,
        bootstrap=RF_BOOTSTRAP,
        random_state=seed,
        n_jobs=-1,
    )


def calculate_metrics(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def summarize_seed_metrics(seed_metrics):
    final_info = {}
    for metric_name in ("rmse", "mae", "r2"):
        values = np.asarray(
            [metrics[metric_name] for metrics in seed_metrics], dtype=float
        )
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"Non-finite {metric_name} values were produced.")
        final_info[metric_name] = {
            "means": float(np.mean(values)),
            "stds": float(np.std(values)),
        }
    return final_info


def grouped_splits(X, angle_groups):
    outer = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=SPLIT_SEED,
    )
    development_idx, test_idx = next(
        outer.split(X, groups=angle_groups)
    )

    inner = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=SPLIT_SEED,
    )
    train_relative, validation_relative = next(
        inner.split(
            X[development_idx],
            groups=angle_groups[development_idx],
        )
    )
    train_idx = development_idx[train_relative]
    validation_idx = development_idx[validation_relative]
    return train_idx, validation_idx, development_idx, test_idx


def model_configuration():
    return {
        "model_family": "RandomForestRegressor",
        "n_estimators": RF_N_ESTIMATORS,
        "max_depth": RF_MAX_DEPTH,
        "min_samples_leaf": RF_MIN_SAMPLES_LEAF,
        "max_features": RF_MAX_FEATURES,
        "bootstrap": RF_BOOTSTRAP,
        "model_seeds": list(MODEL_SEEDS),
    }


def acquire_final_state(out_dir):
    """Allow one final-evaluation attempt within this generated study folder."""
    state_path = Path(out_dir).resolve().parent / "FINAL_EVALUATION_STATE.json"
    payload = {
        "status": "started",
        "run_name": FINAL_RUN_NAME,
        "dataset_id": DATASET_ID,
        "split_seed": SPLIT_SEED,
        "model_configuration": model_configuration(),
    }
    try:
        descriptor = os.open(
            state_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o644,
        )
    except FileExistsError as error:
        raise RuntimeError(
            f"Final evaluation is already consumed or in progress: {state_path}"
        ) from error

    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, allow_nan=False)
        file.write("\n")
    return state_path, payload


def main():
    args = parse_args()
    from ucimlrepo import fetch_ucirepo

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = out_dir.resolve().name
    is_final = run_name == FINAL_RUN_NAME

    dataset = fetch_ucirepo(id=DATASET_ID)
    X = dataset.data.features.to_numpy(dtype=float)
    y = dataset.data.targets.to_numpy(dtype=float).ravel()
    if X.ndim != 2 or X.shape[1] != 5:
        raise RuntimeError(f"Expected five Airfoil features, received {X.shape}.")
    if len(X) != len(y):
        raise RuntimeError("Feature and target lengths do not match.")

    # UCI Airfoil feature order: frequency, angle of attack, chord length,
    # free-stream velocity, suction-side displacement thickness.
    angle_groups = X[:, 1]
    train_idx, validation_idx, development_idx, test_idx = grouped_splits(
        X, angle_groups
    )

    final_state_path = None
    final_state = None
    if is_final:
        # Acquire durable state before indexing held-out labels.
        final_state_path, final_state = acquire_final_state(out_dir)
        fit_idx = development_idx
        evaluation_idx = test_idx
        phase = "final_test"
    else:
        fit_idx = train_idx
        evaluation_idx = validation_idx
        phase = "validation"

    predictions_by_seed = []
    metrics_by_seed = []
    for seed in MODEL_SEEDS:
        model = make_model(seed)
        model.fit(X[fit_idx], y[fit_idx])
        predictions = np.asarray(model.predict(X[evaluation_idx]), dtype=float)
        if not np.all(np.isfinite(predictions)):
            raise RuntimeError(f"Seed {seed} produced non-finite predictions.")
        predictions_by_seed.append(predictions)
        metrics_by_seed.append(calculate_metrics(y[evaluation_idx], predictions))

    mean_prediction = np.mean(np.vstack(predictions_by_seed), axis=0)
    final_info = summarize_seed_metrics(metrics_by_seed)

    evaluation_data = {
        "phase": phase,
        "run_name": run_name,
        "dataset_id": DATASET_ID,
        "split_seed": SPLIT_SEED,
        "model_configuration": model_configuration(),
        "sample_count": int(len(evaluation_idx)),
        "angle_groups": angle_groups[evaluation_idx].tolist(),
        "frequency": X[evaluation_idx, 0].tolist(),
        "y_true": y[evaluation_idx].tolist(),
        "y_pred": mean_prediction.tolist(),
        "ensemble_metrics": calculate_metrics(
            y[evaluation_idx], mean_prediction
        ),
    }

    strict_json_dump(out_dir / "final_info.json", final_info)
    strict_json_dump(out_dir / "evaluation_data.json", evaluation_data)

    if is_final:
        final_state["status"] = "completed"
        final_state["final_info_path"] = str(
            (out_dir / "final_info.json").resolve()
        )
        strict_json_dump(final_state_path, final_state)

    print(json.dumps(final_info, indent=2, allow_nan=False))
    print(f"Completed {phase} evaluation in {out_dir}.")


if __name__ == "__main__":
    main()