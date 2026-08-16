import argparse
import json
import os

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
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


parser = argparse.ArgumentParser(
    description="Airfoil noise regression experiment"
)
parser.add_argument(
    "--out_dir",
    type=str,
    default="run_0",
)
parser.add_argument(
    "--final-eval",
    action="store_true",
    help="Explicitly execute the one-time final test evaluation.",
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

current_run_name = os.path.basename(
    os.path.normpath(args.out_dir)
)

is_final_evaluation = (
    args.final_eval
    or current_run_name == FINAL_RUN_NAME
)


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


class TensorSplineFeatures(
    BaseEstimator,
    TransformerMixin,
):
    """Additive spline features plus an optional frequency-angle interaction."""

    def __init__(
        self,
        n_knots=6,
        degree=3,
        include_interaction=True,
    ):
        self.n_knots = n_knots
        self.degree = degree
        self.include_interaction = include_interaction

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] < 5:
            raise ValueError(
                "TensorSplineFeatures requires five input features."
            )

        self.spline_transformers_ = [
            SplineTransformer(
                n_knots=self.n_knots,
                degree=self.degree,
                knots="quantile",
                extrapolation="linear",
                include_bias=False,
            ).fit(X[:, [feature_index]])
            for feature_index in range(5)
        ]

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)

        if not hasattr(self, "spline_transformers_"):
            raise RuntimeError(
                "TensorSplineFeatures must be fitted before transform."
            )

        spline_parts = [
            transformer.transform(X[:, [feature_index]])
            for feature_index, transformer
            in enumerate(self.spline_transformers_)
        ]

        features = [
            X[:, :5],
            *spline_parts,
        ]

        if self.include_interaction:
            interaction = (
                spline_parts[0][:, :, np.newaxis]
                * spline_parts[1][:, np.newaxis, :]
            ).reshape(X.shape[0], -1)

            features.append(interaction)

        return np.hstack(features)


def spline_model(config, alpha):
    return make_pipeline(
        TensorSplineFeatures(
            n_knots=config["n_knots"],
            degree=config["degree"],
            include_interaction=config[
                "include_interaction"
            ],
        ),
        StandardScaler(),
        Ridge(alpha=alpha),
    )


def make_models(seed, spline_config=None):
    """
    Build the fixed baselines and the selected spline candidate.

    The split constants and validation/test protocol are intentionally
    controlled outside this function.
    """
    models = {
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

    if spline_config is not None:
        models["tensor_spline"] = spline_model(
            spline_config["features"],
            spline_config["alpha"],
        )

    return models


def evaluate_models(
    X_fit,
    y_fit,
    X_evaluate,
    y_evaluate,
    spline_config=None,
):
    metrics_by_model = {}
    predictions_by_model = {}

    for seed in MODEL_SEEDS:
        models = make_models(
            seed,
            spline_config=spline_config,
        )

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


# Final configuration: use the Run 4 validation-selected spline grid and
# post-selection split-conformal reporting for the prescribed one-time
# held-out test evaluation. The output directory does not select behavior.
SPLINE_CANDIDATES = [
    {
        "n_knots": n_knots,
        "degree": degree,
        "include_interaction": include_interaction,
        "alpha": alpha,
    }
    for n_knots in (4, 6, 8)
    for degree in (2, 3)
    for include_interaction in (False, True)
    for alpha in (10.0, 25.0, 50.0, 100.0, 200.0)
]


def split_conformal_report(
    y_calibration,
    predictions_calibration,
    predictions_evaluation=None,
    miscoverage=0.10,
):
    """Build descriptive absolute-residual conformal intervals."""
    residuals = np.abs(
        np.asarray(predictions_calibration, dtype=float)
        - np.asarray(y_calibration, dtype=float)
    )

    n_calibration = len(residuals)

    if n_calibration == 0:
        raise ValueError(
            "Conformal calibration requires validation residuals."
        )

    quantile_level = min(
        1.0,
        np.ceil(
            (n_calibration + 1)
            * (1.0 - miscoverage)
        )
        / n_calibration,
    )
    radius = float(
        np.quantile(
            residuals,
            quantile_level,
            method="higher",
        )
    )

    report = {
        "miscoverage": float(miscoverage),
        "nominal_coverage": float(1.0 - miscoverage),
        "calibration_samples": int(n_calibration),
        "quantile_level": float(quantile_level),
        "interval_radius": radius,
    }

    if predictions_evaluation is not None:
        predictions_evaluation = np.asarray(
            predictions_evaluation,
            dtype=float,
        )
        report["lower"] = (
            predictions_evaluation - radius
        ).tolist()
        report["upper"] = (
            predictions_evaluation + radius
        ).tolist()

    return report


def evaluate_spline_candidates(
    X_fit,
    y_fit,
    X_evaluate,
    y_evaluate,
):
    results = {}

    for index, candidate in enumerate(SPLINE_CANDIDATES):
        config = {
            "features": candidate,
            "alpha": candidate["alpha"],
        }

        candidate_info, _ = evaluate_models(
            X_fit,
            y_fit,
            X_evaluate,
            y_evaluate,
            spline_config=config,
        )

        results[f"candidate_{index:02d}"] = {
            "configuration": candidate,
            "metrics": candidate_info["tensor_spline"],
        }

    return results


def select_spline_candidate(candidate_results):
    return min(
        candidate_results,
        key=lambda candidate_name: (
            candidate_results[candidate_name]
            ["metrics"]["means"]["rmse"],
            candidate_results[candidate_name]
            ["metrics"]["means"]["mae"],
            candidate_name,
        ),
    )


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


def per_group_metrics(y_true, y_pred, groups):
    metrics = {}

    for group in sorted(np.unique(groups).tolist()):
        mask = groups == group
        metrics[str(group)] = calculate_metrics(
            y_true[mask],
            y_pred[mask],
        )

    return metrics


def frequency_bin_metrics(y_true, y_pred, frequency):
    bins = np.quantile(
        frequency,
        [0.0, 0.25, 0.5, 0.75, 1.0],
    )
    bins = np.unique(bins)
    metrics = {}

    for index in range(len(bins) - 1):
        lower = bins[index]
        upper = bins[index + 1]
        mask = (
            (frequency >= lower)
            & (
                (frequency <= upper)
                if index == len(bins) - 2
                else (frequency < upper)
            )
        )

        if np.any(mask):
            metrics[
                f"{lower:.6g}-{upper:.6g}"
            ] = calculate_metrics(
                y_true[mask],
                y_pred[mask],
            )

    return metrics


def group_bootstrap_metrics(
    y_true,
    y_pred,
    groups,
    n_bootstrap=1000,
):
    unique_groups = np.unique(groups)
    rng = np.random.default_rng(SPLIT_SEED)
    bootstrap_values = {
        metric: []
        for metric in ("rmse", "mae", "r2")
    }

    for _ in range(n_bootstrap):
        sampled_groups = rng.choice(
            unique_groups,
            size=len(unique_groups),
            replace=True,
        )
        mask = np.concatenate(
            [
                np.flatnonzero(groups == group)
                for group in sampled_groups
            ]
        )
        metrics = calculate_metrics(
            y_true[mask],
            y_pred[mask],
        )

        for metric, value in metrics.items():
            bootstrap_values[metric].append(value)

    return {
        metric: {
            "lower_95": float(np.percentile(values, 2.5)),
            "upper_95": float(np.percentile(values, 97.5)),
        }
        for metric, values in bootstrap_values.items()
    }


def write_json(path, content):
    with open(path, "w") as file:
        json.dump(content, file, indent=2)


if __name__ == "__main__":
    os.makedirs(args.out_dir, exist_ok=True)

    final_marker = os.path.join(
        args.out_dir,
        "FINAL_EVALUATION_COMPLETE",
    )

    if (
        is_final_evaluation
        and os.path.exists(final_marker)
    ):
        raise RuntimeError(
            "The final test evaluation has already been completed "
            f"in {args.out_dir}. Do not repeatedly inspect the test set."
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

    # Evaluate all baseline models and every spline candidate using only
    # train_idx and val_idx. Test labels are not accessed in this phase.
    validation_results, validation_predictions = (
        evaluate_models(
            X[train_idx],
            y[train_idx],
            X[val_idx],
            y[val_idx],
        )
    )

    candidate_results = evaluate_spline_candidates(
        X[train_idx],
        y[train_idx],
        X[val_idx],
        y[val_idx],
    )

    selected_candidate_name = select_spline_candidate(
        candidate_results
    )
    selected_candidate = candidate_results[
        selected_candidate_name
    ]["configuration"]

    selected_spline_config = {
        "features": selected_candidate,
        "alpha": selected_candidate["alpha"],
    }

    validation_results["tensor_spline"] = (
        candidate_results[selected_candidate_name]
        ["metrics"]
    )

    _, selected_spline_predictions = evaluate_models(
        X[train_idx],
        y[train_idx],
        X[val_idx],
        y[val_idx],
        spline_config=selected_spline_config,
    )
    validation_predictions["tensor_spline"] = (
        selected_spline_predictions["tensor_spline"]
    )

    selected_model = select_primary_model(
        validation_results
    )

    validation_conformal = split_conformal_report(
        y[val_idx],
        validation_predictions[selected_model],
    )

    selection_results = {
        "selection_split": "validation",
        "selection_metric": "rmse",
        "tie_breaker": "mae",
        "selected_model": selected_model,
        "selected_spline_candidate": selected_candidate_name,
        "selected_spline_configuration": selected_candidate,
        "validation_results": validation_results,
        "candidate_validation_results": candidate_results,
        "conformal_calibration": validation_conformal,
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
        # This branch executes for the explicit final evaluation run or when
        # --final-eval is passed. Selection remains validation-only.
        # No later model-development run may use these results.
        # ---------------------------------------------------------------

        final_test_results, final_test_predictions = (
            evaluate_models(
                X[train_val_idx],
                y[train_val_idx],
                X[test_idx],
                y[test_idx],
                spline_config=selected_spline_config,
            )
        )

        primary_test_predictions = final_test_predictions[
            selected_model
        ]

        conformal_test = split_conformal_report(
            y[val_idx],
            validation_predictions[selected_model],
            predictions_evaluation=primary_test_predictions,
        )

        test_predictions = np.asarray(
            primary_test_predictions,
            dtype=float,
        )
        test_values = np.asarray(
            y[test_idx],
            dtype=float,
        )
        test_lower = np.asarray(
            conformal_test["lower"],
            dtype=float,
        )
        test_upper = np.asarray(
            conformal_test["upper"],
            dtype=float,
        )
        conformal_test["empirical_coverage"] = float(
            np.mean(
                (test_values >= test_lower)
                & (test_values <= test_upper)
            )
        )
        conformal_test["mean_interval_width"] = float(
            np.mean(test_upper - test_lower)
        )

        test_report = {
            "overall": final_test_results[selected_model],
            "conformal_intervals": conformal_test,
            "per_angle": per_group_metrics(
                y[test_idx],
                primary_test_predictions,
                angle_groups[test_idx],
            ),
            "frequency_bins": frequency_bin_metrics(
                y[test_idx],
                primary_test_predictions,
                X[test_idx, 0],
            ),
            "group_bootstrap_95_percent_intervals": (
                group_bootstrap_metrics(
                    y[test_idx],
                    primary_test_predictions,
                    angle_groups[test_idx],
                )
            ),
        }

        evaluation_data = {
            "evaluation_split": "final_test",
            "y_true": y[test_idx].tolist(),
            "predictions": {
                model_name: predictions.tolist()
                for model_name, predictions
                in final_test_predictions.items()
            },
            "test_report": test_report,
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

        write_json(
            os.path.join(
                args.out_dir,
                "test_report.json",
            ),
            test_report,
        )

        with open(final_marker, "w") as file:
            file.write(
                "One-time held-out test evaluation completed.\n"
            )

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
