import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RUN_PATTERN = re.compile(r"^run_(\d+)$")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot single-model Airfoil experiment outputs."
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=".",
        help="Directory containing run_0, run_1, ... outputs.",
    )
    return parser.parse_args()


def load_json(path):
    def reject_constant(value):
        raise ValueError(f"Non-standard JSON constant {value} in {path}")

    with Path(path).open(encoding="utf-8") as file:
        return json.load(file, parse_constant=reject_constant)


def run_number(path):
    match = RUN_PATTERN.fullmatch(path.name)
    return int(match.group(1)) if match else None


def load_runs(results_dir):
    runs = []
    for path in Path(results_dir).iterdir():
        number = run_number(path)
        if number is None or not path.is_dir():
            continue
        final_info_path = path / "final_info.json"
        evaluation_path = path / "evaluation_data.json"
        if not final_info_path.exists() or not evaluation_path.exists():
            continue
        final_info = load_json(final_info_path)
        evaluation = load_json(evaluation_path)
        runs.append(
            {
                "number": number,
                "path": path,
                "final_info": final_info,
                "evaluation": evaluation,
            }
        )
    return sorted(runs, key=lambda item: item["number"])


def validate_vectors(run):
    evaluation = run["evaluation"]
    y_true = np.asarray(evaluation["y_true"], dtype=float)
    y_pred = np.asarray(evaluation["y_pred"], dtype=float)
    angles = np.asarray(evaluation["angle_groups"], dtype=float)
    if not (len(y_true) == len(y_pred) == len(angles)):
        raise ValueError(f"Vector-length mismatch in {run['path']}")
    if len(y_true) == 0:
        raise ValueError(f"Empty evaluation vectors in {run['path']}")
    if not all(np.all(np.isfinite(array)) for array in (y_true, y_pred, angles)):
        raise ValueError(f"Non-finite evaluation data in {run['path']}")
    return y_true, y_pred, angles


def split_label(run):
    return (
        "Final test"
        if run["evaluation"].get("phase") == "final_test"
        else "Validation"
    )


def plot_prediction_scatter(run, output_dir):
    y_true, y_pred, _ = validate_vectors(run)
    lower = float(min(np.min(y_true), np.min(y_pred)))
    upper = float(max(np.max(y_true), np.max(y_pred)))

    fig, axis = plt.subplots(figsize=(6.2, 5.2))
    axis.scatter(y_true, y_pred, alpha=0.70, edgecolor="none")
    axis.plot([lower, upper], [lower, upper], "k--", linewidth=1.2)
    axis.set_xlabel("Measured sound pressure level (dB)")
    axis.set_ylabel("Predicted sound pressure level (dB)")
    axis.set_title(
        f"{split_label(run)} predictions â€” Random Forest â€” run_{run['number']}"
    )
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        output_dir / f"prediction_scatter_run_{run['number']}.png",
        dpi=180,
    )
    plt.close(fig)


def plot_residual_scatter(run, output_dir):
    y_true, y_pred, angles = validate_vectors(run)
    residuals = y_true - y_pred

    fig, axis = plt.subplots(figsize=(6.5, 5.0))
    points = axis.scatter(
        y_pred,
        residuals,
        c=angles,
        cmap="viridis",
        alpha=0.75,
        edgecolor="none",
    )
    axis.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    axis.set_xlabel("Predicted sound pressure level (dB)")
    axis.set_ylabel("Residual: measured âˆ’ predicted (dB)")
    axis.set_title(
        f"{split_label(run)} residuals â€” Random Forest â€” run_{run['number']}"
    )
    axis.grid(alpha=0.25)
    fig.colorbar(points, ax=axis, label="Angle of attack")
    fig.tight_layout()
    fig.savefig(
        output_dir / f"residual_scatter_run_{run['number']}.png",
        dpi=180,
    )
    plt.close(fig)


def plot_rmse_by_angle(run, output_dir):
    y_true, y_pred, angles = validate_vectors(run)
    unique_angles = np.sort(np.unique(angles))
    values = []
    for angle in unique_angles:
        mask = angles == angle
        values.append(float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2))))

    fig, axis = plt.subplots(figsize=(7.0, 4.8))
    axis.bar([str(value) for value in unique_angles], values)
    axis.set_xlabel("Angle of attack")
    axis.set_ylabel("RMSE (dB)")
    axis.set_title(
        f"{split_label(run)} RMSE by angle â€” Random Forest â€” run_{run['number']}"
    )
    axis.tick_params(axis="x", rotation=45)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        output_dir / f"rmse_by_angle_run_{run['number']}.png",
        dpi=180,
    )
    plt.close(fig)


def plot_development_comparison(runs, output_dir):
    development_runs = [
        run for run in runs if run["evaluation"].get("phase") == "validation"
    ]
    if not development_runs:
        return

    labels = [f"run_{run['number']}" for run in development_runs]
    means = [run["final_info"]["rmse"]["means"] for run in development_runs]
    stds = [run["final_info"]["rmse"]["stds"] for run in development_runs]

    fig, axis = plt.subplots(figsize=(7.0, 4.8))
    axis.errorbar(labels, means, yerr=stds, marker="o", capsize=4)
    axis.set_xlabel("Development run")
    axis.set_ylabel("Validation RMSE (dB)")
    axis.set_title("Random Forest development performance")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "development_rmse_by_run.png", dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    runs = load_runs(results_dir)
    if not runs:
        raise RuntimeError(f"No complete run directories found in {results_dir}")

    for run in runs:
        plot_prediction_scatter(run, results_dir)
        plot_residual_scatter(run, results_dir)
        plot_rmse_by_angle(run, results_dir)
    plot_development_comparison(runs, results_dir)
    print(f"Created plots for {len(runs)} runs in {results_dir}.")


if __name__ == "__main__":
    main()