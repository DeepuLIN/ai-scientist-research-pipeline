import argparse
import json
import os
import tempfile

import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


parser = argparse.ArgumentParser(
    description="Airfoil noise regression experiment"
)
parser.add_argument(
    "--out_dir",
    type=str,
    default="run_0",
)
args = parser.parse_args()


# ---------------------------------------------------------------------------
# IMMUTABLE EXPERIMENT PROTOCOL
#
# run_0: supplied validation baseline
# run_1–run_4: validation-only development
# run_5: automatic one-time held-out test evaluation
#
# Test results from run_5 must not be used for another development iteration.
# ---------------------------------------------------------------------------

DATASET_ID = 291
SPLIT_SEED = 42
MODEL_SEEDS = [0, 1, 2, 3, 4]
FINAL_RUN_NAME = "run_5"
FINAL_EVALUATION_STATE_FILENAME = "FINAL_EVALUATION_STATE.json"

def normalized_run_name(out_dir):
    return os.path.basename(
        os.path.normpath(out_dir)
    )


def is_final_run(out_dir):
    return normalized_run_name(out_dir) == FINAL_RUN_NAME


current_run_name = normalized_run_name(args.out_dir)
is_final_evaluation = is_final_run(args.out_dir)


def final_evaluation_state_path(project_root):
    return os.path.join(
        project_root,
        FINAL_EVALUATION_STATE_FILENAME,
    )


def final_evaluation_state(status):
    return {
        "status": status,
        "final_run_name": FINAL_RUN_NAME,
        "dataset_id": DATASET_ID,
        "split_seed": SPLIT_SEED,
    }


def fsync_directory(path):
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)

    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def describe_existing_final_state(state_path):
    try:
        with open(state_path, encoding="utf-8") as file:
            state = json.load(file)
    except (OSError, json.JSONDecodeError):
        return "unreadable or incomplete"

    status = state.get("status")

    if status in {"started", "completed"}:
        return status

    return "unrecognized"


def acquire_final_evaluation_state(project_root):
    state_path = final_evaluation_state_path(project_root)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL

    try:
        descriptor = os.open(state_path, flags, 0o600)
    except FileExistsError as error:
        status = describe_existing_final_state(state_path)
        raise RuntimeError(
            "Final evaluation is blocked because "
            f"{FINAL_EVALUATION_STATE_FILENAME} already exists "
            f"with status '{status}'. Recovery requires explicit "
            "human intervention; the state is never reset automatically."
        ) from error

    state = final_evaluation_state("started")

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(state, file, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

        fsync_directory(project_root)
    except BaseException:
        # The exclusively created file intentionally remains in place. Even
        # an incomplete state must block another final-evaluation attempt.
        raise

    return state_path


def complete_final_evaluation_state(state_path):
    project_root = os.path.dirname(state_path)
    completed_state = final_evaluation_state("completed")
    descriptor, temporary_path = tempfile.mkstemp(
        dir=project_root,
        prefix=f".{FINAL_EVALUATION_STATE_FILENAME}.",
        suffix=".tmp",
    )

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(completed_state, file, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, state_path)
        fsync_directory(project_root)
    except BaseException:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass
        raise


def calculate_metrics(y_true, y_pred):
    return {
        "rmse": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "r2": float(
            r2_score(y_true, y_pred)
        ),
    }


def summarize(metric_results):
    metric_names = ("rmse", "mae", "r2")

    return {
        "means": {
            metric: float(
                np.mean(
                    [
                        result[metric]
                        for result in metric_results
                    ]
                )
            )
            for metric in metric_names
        },
        "stds": {
            metric: float(
                np.std(
                    [
                        result[metric]
                        for result in metric_results
                    ]
                )
            )
            for metric in metric_names
        },
    }


def make_models(seed):
    """
    AI-Scientist may modify model definitions and feature engineering here.

    It must not modify:
    - DATASET_ID;
    - SPLIT_SEED;
    - the grouped split;
    - FINAL_RUN_NAME;
    - the validation/test separation;
    - the final-evaluation conditions.
    """
    return {
        "dummy": DummyRegressor(
            strategy="mean",
        ),
        "ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0),
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=seed,
            )
        ),
    }


def evaluate_models(
    X_fit,
    y_fit,
    X_evaluate,
    y_evaluate,
):
    metrics_by_model = {}
    predictions_by_model = {}

    for seed in MODEL_SEEDS:
        models = make_models(seed)

        for model_name, model in models.items():
            model.fit(X_fit, y_fit)

            predictions = np.asarray(
                model.predict(X_evaluate),
                dtype=float,
            )

            metrics_by_model.setdefault(
                model_name,
                [],
            ).append(
                calculate_metrics(
                    y_evaluate,
                    predictions,
                )
            )

            predictions_by_model.setdefault(
                model_name,
                [],
            ).append(predictions)

    final_info = {
        model_name: summarize(model_metrics)
        for model_name, model_metrics
        in metrics_by_model.items()
    }

    mean_predictions = {
        model_name: np.mean(
            np.vstack(model_predictions),
            axis=0,
        )
        for model_name, model_predictions
        in predictions_by_model.items()
    }

    return final_info, mean_predictions


def select_primary_model(validation_results):
    candidates = []

    for model_name, result in validation_results.items():
        if not isinstance(result, dict):
            continue

        means = result.get("means", {})

        if isinstance(means.get("rmse"), (int, float)):
            candidates.append(model_name)

    if not candidates:
        raise RuntimeError(
            "No model has a valid validation RMSE."
        )

    return min(
        candidates,
        key=lambda model_name: (
            validation_results[model_name]["means"]["rmse"],
            validation_results[model_name]["means"]["mae"],
            model_name,
        ),
    )


def write_json(path, content):
    with open(path, "w") as file:
        json.dump(content, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    os.makedirs(args.out_dir, exist_ok=True)

    final_state_path = None

    if is_final_evaluation:
        final_state_path = acquire_final_evaluation_state(
            os.getcwd()
        )

    dataset = fetch_ucirepo(id=DATASET_ID)

    X_frame = dataset.data.features.copy()
    y_frame = dataset.data.targets.copy()

    X = X_frame.to_numpy(dtype=float)
    y = y_frame.to_numpy(dtype=float).ravel()

    # Angle of attack is column 1.
    angle_groups = X[:, 1]

    # Fixed outer split. The test partition is never evaluated during
    # development runs.
    outer_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=SPLIT_SEED,
    )

    train_val_idx, test_idx = next(
        outer_split.split(
            X,
            y,
            groups=angle_groups,
        )
    )

    # Fixed inner split for development and model selection.
    inner_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=SPLIT_SEED,
    )

    train_relative, val_relative = next(
        inner_split.split(
            X[train_val_idx],
            y[train_val_idx],
            groups=angle_groups[train_val_idx],
        )
    )

    train_idx = train_val_idx[train_relative]
    val_idx = train_val_idx[val_relative]

    # Validation evaluation is always performed first and determines the
    # selected model without accessing test labels.
    validation_results, validation_predictions = (
        evaluate_models(
            X[train_idx],
            y[train_idx],
            X[val_idx],
            y[val_idx],
        )
    )

    selected_model = select_primary_model(
        validation_results
    )

    selection_results = {
        "selection_split": "validation",
        "selection_metric": "rmse",
        "tie_breaker": "mae",
        "selected_model": selected_model,
        "validation_results": validation_results,
        "test_labels_used_for_selection": False,
    }

    if not is_final_evaluation:
        # ---------------------------------------------------------------
        # DEVELOPMENT MODE
        # ---------------------------------------------------------------

        final_info = validation_results

        evaluation_data = {
            "evaluation_split": "validation",
            "y_true": y[val_idx].tolist(),
            "predictions": {
                model_name: predictions.tolist()
                for model_name, predictions
                in validation_predictions.items()
            },
            "primary_model": selected_model,
            "angle_of_attack": (
                angle_groups[val_idx].tolist()
            ),
            "frequency": X[val_idx, 0].tolist(),
        }

        experiment_metadata = {
            "dataset": "UCI Airfoil Self-Noise",
            "dataset_id": DATASET_ID,
            "phase": "development",
            "run_name": current_run_name,
            "evaluation": (
                "held-out validation angle groups"
            ),
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "train_samples": int(len(train_idx)),
            "validation_samples": int(len(val_idx)),
            "test_samples_hidden": int(len(test_idx)),
            "train_angles": sorted(
                np.unique(
                    angle_groups[train_idx]
                ).tolist()
            ),
            "validation_angles": sorted(
                np.unique(
                    angle_groups[val_idx]
                ).tolist()
            ),
            "model_seeds": MODEL_SEEDS,
            "test_labels_accessed": False,
            "final_evaluation": False,
        }

        write_json(
            os.path.join(
                args.out_dir,
                "final_info.json",
            ),
            final_info,
        )

        write_json(
            os.path.join(
                args.out_dir,
                "evaluation_data.json",
            ),
            evaluation_data,
        )

        write_json(
            os.path.join(
                args.out_dir,
                "experiment_metadata.json",
            ),
            experiment_metadata,
        )

        write_json(
            os.path.join(
                args.out_dir,
                "selection_results.json",
            ),
            selection_results,
        )

        print("DEVELOPMENT MODE")
        print("Test labels were not accessed.")
        print(
            json.dumps(
                final_info,
                indent=2,
            )
        )

    else:
        # ---------------------------------------------------------------
        # AUTOMATIC ONE-TIME FINAL TEST EVALUATION
        #
        # This branch executes only for an exact normalized run_5 basename.
        # No later model-development run may use these results.
        # ---------------------------------------------------------------

        final_test_results, final_test_predictions = (
            evaluate_models(
                X[train_val_idx],
                y[train_val_idx],
                X[test_idx],
                y[test_idx],
            )
        )

        evaluation_data = {
            "evaluation_split": "final_test",
            "y_true": y[test_idx].tolist(),
            "predictions": {
                model_name: predictions.tolist()
                for model_name, predictions
                in final_test_predictions.items()
            },
            "primary_model": selected_model,
            "angle_of_attack": (
                angle_groups[test_idx].tolist()
            ),
            "frequency": X[test_idx, 0].tolist(),
        }

        experiment_metadata = {
            "dataset": "UCI Airfoil Self-Noise",
            "dataset_id": DATASET_ID,
            "phase": "final_test",
            "run_name": current_run_name,
            "evaluation": (
                "one-time held-out test angle groups"
            ),
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "refit_samples": int(len(train_val_idx)),
            "test_samples": int(len(test_idx)),
            "training_and_validation_angles": sorted(
                np.unique(
                    angle_groups[train_val_idx]
                ).tolist()
            ),
            "test_angles": sorted(
                np.unique(
                    angle_groups[test_idx]
                ).tolist()
            ),
            "selected_model_from_validation": (
                selected_model
            ),
            "model_seeds": MODEL_SEEDS,
            "test_labels_accessed": True,
            "test_labels_used_for_selection": False,
            "final_evaluation": True,
        }

        selection_results[
            "test_evaluation_performed"
        ] = True

        selection_results[
            "test_access_reason"
        ] = "one-time final reporting"

        write_json(
            os.path.join(
                args.out_dir,
                "final_info.json",
            ),
            final_test_results,
        )

        write_json(
            os.path.join(
                args.out_dir,
                "evaluation_data.json",
            ),
            evaluation_data,
        )

        write_json(
            os.path.join(
                args.out_dir,
                "experiment_metadata.json",
            ),
            experiment_metadata,
        )

        write_json(
            os.path.join(
                args.out_dir,
                "selection_results.json",
            ),
            selection_results,
        )

        complete_final_evaluation_state(final_state_path)

        print("FINAL EVALUATION MODE")
        print(
            "The held-out test set has now been accessed."
        )
        print(
            "Do not use these results for another development run."
        )
        print(
            json.dumps(
                final_test_results,
                indent=2,
            )
        )
