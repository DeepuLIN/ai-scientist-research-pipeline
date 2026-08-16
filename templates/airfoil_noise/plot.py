import argparse
import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np


parser = argparse.ArgumentParser(
    description="Plot Airfoil AI-Scientist experiment results"
)
parser.add_argument(
    "--out_dir",
    type=str,
    default=None,
    help=(
        "Optional single run directory. Without this argument, "
        "all run_* directories are discovered."
    ),
)
args = parser.parse_args()


def natural_run_key(path):
    match = re.search(
        r"run_(\d+)$",
        path.rstrip("/"),
    )

    return int(match.group(1)) if match else -1


def load_json(path, required=False):
    try:
        with open(path) as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        if required:
            print(
                f"Skipping required unreadable file {path}: {error}"
            )
        return None


def metric_models(final_info):
    models = []

    if not isinstance(final_info, dict):
        return models

    for model_name, result in final_info.items():
        if not isinstance(result, dict):
            continue

        means = result.get("means", {})

        if isinstance(means.get("rmse"), (int, float)):
            models.append(model_name)

    return models


def discover_runs():
    if args.out_dir:
        candidates = [args.out_dir]
    else:
        candidates = glob.glob("run_*")

    runs = []

    for directory in candidates:
        if os.path.isfile(
            os.path.join(
                directory,
                "final_info.json",
            )
        ):
            runs.append(directory)

    return sorted(
        runs,
        key=natural_run_key,
    )


def load_run(directory):
    final_info = load_json(
        os.path.join(
            directory,
            "final_info.json",
        ),
        required=True,
    )

    evaluation_data = load_json(
        os.path.join(
            directory,
            "evaluation_data.json",
        ),
        required=True,
    )

    metadata = load_json(
        os.path.join(
            directory,
            "experiment_metadata.json",
        )
    )

    if final_info is None or evaluation_data is None:
        return None

    if metadata is None:
        metadata = {
            "phase": evaluation_data.get(
                "evaluation_split",
                "unknown",
            )
        }

    return {
        "final_info": final_info,
        "evaluation_data": evaluation_data,
        "metadata": metadata,
    }


def extract_predictions(run):
    evaluation_data = run["evaluation_data"]
    final_info = run["final_info"]

    y_true = np.asarray(
        evaluation_data.get("y_true", []),
        dtype=float,
    )

    predictions = evaluation_data.get(
        "predictions",
        {},
    )

    # Backward compatibility only.
    if not isinstance(predictions, dict):
        predictions = {}

    if not predictions:
        legacy_prediction = evaluation_data.get(
            "y_pred"
        )

        if legacy_prediction is not None:
            predictions = {
                evaluation_data.get(
                    "primary_model",
                    "model",
                ): legacy_prediction
            }

    predictions = {
        model_name: np.asarray(
            values,
            dtype=float,
        )
        for model_name, values in predictions.items()
        if len(values) == len(y_true)
    }

    primary_model = evaluation_data.get(
        "primary_model"
    )

    if primary_model not in predictions:
        available = [
            model_name
            for model_name in metric_models(final_info)
            if model_name in predictions
        ]

        if available:
            primary_model = min(
                available,
                key=lambda model_name: (
                    final_info[model_name]
                    ["means"]["rmse"]
                ),
            )
        elif predictions:
            primary_model = next(iter(predictions))
        else:
            primary_model = None

    return y_true, predictions, primary_model


def model_label(model_name):
    return model_name.replace("_", " ").title()


def save_prediction_scatter(
    y_true,
    y_pred,
    model_name,
    filename,
    title,
):
    lower = float(
        min(
            y_true.min(),
            y_pred.min(),
        )
    )

    upper = float(
        max(
            y_true.max(),
            y_pred.max(),
        )
    )

    plt.figure(figsize=(6, 5))

    plt.scatter(
        y_true,
        y_pred,
        alpha=0.7,
        edgecolor="none",
    )

    plt.plot(
        [lower, upper],
        [lower, upper],
        "--",
        color="black",
        linewidth=1.2,
    )

    plt.xlabel(
        "Measured sound pressure level (dB)"
    )

    plt.ylabel(
        "Predicted sound pressure level (dB)"
    )

    plt.title(
        f"{title}\n{model_label(model_name)}"
    )

    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()


def save_residual_scatter(
    y_true,
    y_pred,
    angles,
    model_name,
    filename,
    title,
):
    residuals = y_pred - y_true

    plt.figure(figsize=(7, 5))

    if len(angles) == len(y_true):
        scatter = plt.scatter(
            y_pred,
            residuals,
            c=angles,
            cmap="viridis",
            alpha=0.75,
            edgecolor="none",
        )

        plt.colorbar(
            scatter,
            label="Angle of attack (degrees)",
        )
    else:
        plt.scatter(
            y_pred,
            residuals,
            alpha=0.75,
            edgecolor="none",
        )

    plt.axhline(
        0,
        linestyle="--",
        color="black",
        linewidth=1.2,
    )

    plt.xlabel(
        "Predicted sound pressure level (dB)"
    )

    plt.ylabel(
        "Residual: predicted − measured (dB)"
    )

    plt.title(
        f"{title}\n{model_label(model_name)}"
    )

    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()


def save_rmse_by_angle(
    y_true,
    y_pred,
    angles,
    filename,
    title,
):
    if len(angles) != len(y_true):
        return

    unique_angles = sorted(
        np.unique(angles).tolist()
    )

    rmse_values = []

    for angle in unique_angles:
        mask = angles == angle

        rmse = np.sqrt(
            np.mean(
                (
                    y_true[mask]
                    - y_pred[mask]
                )
                ** 2
            )
        )

        rmse_values.append(float(rmse))

    positions = np.arange(
        len(unique_angles)
    )

    plt.figure(figsize=(8, 5))

    plt.bar(
        positions,
        rmse_values,
    )

    plt.xticks(
        positions,
        [str(angle) for angle in unique_angles],
    )

    plt.xlabel("Angle of attack (degrees)")
    plt.ylabel("RMSE (dB)")
    plt.title(title)

    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()


def save_model_comparison(
    final_info,
    filename,
    title,
):
    models = metric_models(final_info)

    if not models:
        return

    means = [
        final_info[model]["means"]["rmse"]
        for model in models
    ]

    errors = [
        final_info[model]
        .get("stds", {})
        .get("rmse", 0.0)
        for model in models
    ]

    positions = np.arange(len(models))

    plt.figure(figsize=(9, 5))

    plt.bar(
        positions,
        means,
        yerr=errors,
        capsize=4,
    )

    plt.xticks(
        positions,
        [model_label(model) for model in models],
        rotation=25,
        ha="right",
    )

    plt.ylabel("RMSE (dB)")
    plt.title(title)

    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()


def save_validation_progress(
    development_runs,
):
    model_names = sorted(
        {
            model_name
            for run in development_runs.values()
            for model_name in metric_models(
                run["final_info"]
            )
        }
    )

    if not model_names:
        return

    plt.figure(figsize=(10, 6))
    plotted = False

    for model_name in model_names:
        x_values = []
        y_values = []
        error_values = []

        for run_directory, run in development_runs.items():
            result = run["final_info"].get(
                model_name,
                {},
            )

            means = result.get("means", {})
            stds = result.get("stds", {})

            rmse = means.get("rmse")

            if not isinstance(rmse, (int, float)):
                continue

            x_values.append(
                natural_run_key(run_directory)
            )

            y_values.append(rmse)

            rmse_std = stds.get("rmse", 0.0)

            error_values.append(
                rmse_std
                if isinstance(
                    rmse_std,
                    (int, float),
                )
                else 0.0
            )

        if x_values:
            plt.errorbar(
                x_values,
                y_values,
                yerr=error_values,
                marker="o",
                capsize=3,
                label=model_label(model_name),
            )

            plotted = True

    if not plotted:
        plt.close()
        return

    plt.xlabel("Development run")
    plt.ylabel("Validation RMSE (dB)")
    plt.title(
        "Validation performance across development runs"
    )

    plt.legend(fontsize=8)
    plt.tight_layout()

    plt.savefig(
        "validation_rmse_across_runs.png",
        dpi=200,
    )

    plt.close()


if __name__ == "__main__":
    run_directories = discover_runs()

    if not run_directories:
        raise SystemExit(
            "No completed run directories were found."
        )

    print(
        "Discovered runs:",
        run_directories,
    )

    loaded_runs = {}

    for run_directory in run_directories:
        run = load_run(run_directory)

        if run is not None:
            loaded_runs[run_directory] = run

    development_runs = {}
    final_runs = {}

    for run_directory, run in loaded_runs.items():
        phase = run["metadata"].get(
            "phase",
            run["evaluation_data"].get(
                "evaluation_split",
                "unknown",
            ),
        )

        if phase == "final_test":
            final_runs[run_directory] = run
        else:
            development_runs[run_directory] = run

    # ---------------------------------------------------------------
    # DEVELOPMENT FIGURES
    # ---------------------------------------------------------------

    save_validation_progress(
        development_runs
    )

    for run_directory, run in development_runs.items():
        y_true, predictions, primary_model = (
            extract_predictions(run)
        )

        if (
            primary_model is None
            or len(y_true) == 0
        ):
            continue

        y_pred = predictions[primary_model]

        angles = np.asarray(
            run["evaluation_data"].get(
                "angle_of_attack",
                [],
            ),
            dtype=float,
        )

        run_name = os.path.basename(
            run_directory
        )

        save_prediction_scatter(
            y_true,
            y_pred,
            primary_model,
            f"validation_prediction_scatter_{run_name}.png",
            f"Held-out validation predictions: {run_name}",
        )

        save_residual_scatter(
            y_true,
            y_pred,
            angles,
            primary_model,
            f"validation_residual_scatter_{run_name}.png",
            f"Held-out validation residuals: {run_name}",
        )

    # ---------------------------------------------------------------
    # FINAL TEST FIGURES
    # ---------------------------------------------------------------

    for run_directory, run in final_runs.items():
        y_true, predictions, primary_model = (
            extract_predictions(run)
        )

        if (
            primary_model is None
            or len(y_true) == 0
        ):
            continue

        y_pred = predictions[primary_model]

        angles = np.asarray(
            run["evaluation_data"].get(
                "angle_of_attack",
                [],
            ),
            dtype=float,
        )

        save_model_comparison(
            run["final_info"],
            "final_test_model_comparison.png",
            "One-time held-out test performance",
        )

        save_prediction_scatter(
            y_true,
            y_pred,
            primary_model,
            "final_test_prediction_scatter.png",
            "One-time held-out test predictions",
        )

        save_residual_scatter(
            y_true,
            y_pred,
            angles,
            primary_model,
            "final_test_residual_scatter.png",
            "One-time held-out test residuals",
        )

        save_rmse_by_angle(
            y_true,
            y_pred,
            angles,
            "final_test_rmse_by_angle.png",
            "Final-test RMSE by held-out angle",
        )

    generated = sorted(
        glob.glob("*.png")
    )

    print("Generated figures:")

    for filename in generated:
        print(f"  {filename}")