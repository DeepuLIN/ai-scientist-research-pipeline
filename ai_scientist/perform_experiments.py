import json
import os
import os.path as osp
import shutil
import subprocess
import sys
from subprocess import TimeoutExpired


MAX_ITERS = 4
MAX_RUNS = 5
MAX_STDERR_OUTPUT = 1500
FINAL_EVALUATION_STATE_FILENAME = "FINAL_EVALUATION_STATE.json"
EXPERIMENT_PROTOCOL_FILENAME = "experiment_protocol.json"
FAILURE_INFO_FILENAME = "failure_info.json"


coder_prompt = """Your goal is to implement the following idea: {title}.
The proposed experiment is as follows: {idea}.
You are given a total of up to {max_runs} runs to complete the necessary experiments. You do not need to use all {max_runs}.

First, plan the list of experiments you would like to run. For example, if you are sweeping over a specific hyperparameter, plan each value you would like to test for each run.

Note that we already provide the vanilla baseline results, so you do not need to re-run it.

For reference, the baseline results are as follows:

{baseline_results}

After you complete each change, we will run the command `python experiment.py --out_dir=run_i` where i is the run number and evaluate the results.
YOUR PROPOSED CHANGE MUST USE THIS COMMAND FORMAT, DO NOT ADD ADDITIONAL COMMAND LINE ARGS.

Implement the proposed experiment by editing the existing `experiment.py`.

Modify the existing experiment in place.
Do not append a second complete implementation of the experiment.
Do not duplicate the full file, imports, main function, or command-line entry point.

The output directory name (`run_i`) is only an orchestration identifier.

Do not make experimental behavior depend on the output directory or run number.
Do not branch on values such as `run_1`, `run_2`, `run_3`, etc.

Each new experimental configuration must be implemented by directly editing
`experiment.py` between runs. The current `experiment.py` must define the
scientific configuration that is executed when we call:

`python experiment.py --out_dir=run_i`

The `--out_dir` argument must control only where outputs are saved, not which
scientific method, ablation, hyperparameter, or experimental condition is run.

Every successful run must create:

`run_i/final_info.json`

The primary metrics in `final_info.json` must use the existing structure:

{{
    "metric_name": {{
        "means": <numeric value>,
        "stds": <numeric value>
    }}
}}

You may create additional experiment-specific output files when needed, but they must not replace `final_info.json`.

You can then implement the next thing on your list.
"""


# ================================================================
# RUN EXPERIMENT
# ================================================================

def run_paths(cwd, run_num):
    run_name = f"run_{run_num}"
    run_dir = osp.abspath(osp.join(cwd, run_name))
    snapshot_path = osp.abspath(osp.join(cwd, f"{run_name}.py"))

    if (
        osp.dirname(run_dir) != cwd
        or osp.basename(run_dir) != run_name
        or osp.dirname(snapshot_path) != cwd
        or osp.basename(snapshot_path) != f"{run_name}.py"
    ):
        raise RuntimeError(f"Refusing unsafe run targets for {run_name}.")

    return run_name, run_dir, snapshot_path


def refuse_existing_run_targets(cwd, run_num):
    run_name, run_dir, snapshot_path = run_paths(cwd, run_num)

    if osp.lexists(run_dir):
        raise RuntimeError(
            f"Refusing to start {run_name}: canonical target {run_dir} "
            "already exists. It may be complete or incomplete; review and "
            "resolve it manually before retrying."
        )

    if osp.lexists(snapshot_path):
        raise RuntimeError(
            f"Refusing to start {run_name}: code snapshot {snapshot_path} "
            "already exists. Review and resolve it manually before retrying."
        )

    return run_name, run_dir, snapshot_path


def create_run_snapshot(source_path, snapshot_path):
    """Copy source bytes to a new snapshot without overwrite races."""
    descriptor = os.open(
        snapshot_path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )

    try:
        with open(source_path, "rb") as source, os.fdopen(
            descriptor,
            "wb",
        ) as snapshot:
            shutil.copyfileobj(source, snapshot)
            snapshot.flush()
            os.fsync(snapshot.fileno())
    except BaseException:
        # Keep a partial snapshot as evidence and to block an unsafe retry.
        raise


def preserve_failed_run(cwd, run_num, failure_kind, details):
    """Move failed artifacts into a unique directory without deleting them."""
    run_name, run_dir, snapshot_path = run_paths(cwd, run_num)

    attempt_number = 1
    while True:
        failure_dir = osp.join(
            cwd,
            f"failed_{run_name}_attempt_{attempt_number:03d}",
        )
        try:
            os.mkdir(failure_dir)
            break
        except FileExistsError:
            attempt_number += 1

    if osp.lexists(run_dir):
        os.replace(run_dir, osp.join(failure_dir, run_name))

    if osp.lexists(snapshot_path):
        os.replace(snapshot_path, osp.join(failure_dir, f"{run_name}.py"))

    with open(
        osp.join(failure_dir, FAILURE_INFO_FILENAME),
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "run_name": run_name,
                "failure_kind": failure_kind,
                **details,
            },
            file,
            indent=2,
        )
        file.write("\n")

    print(f"Preserved failed {run_name} attempt at {failure_dir}.")
    return failure_dir


def load_experiment_protocol(folder_name):
    protocol_path = osp.join(
        folder_name,
        EXPERIMENT_PROTOCOL_FILENAME,
    )

    if not osp.exists(protocol_path):
        return None

    try:
        with open(protocol_path, encoding="utf-8") as file:
            protocol = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Malformed {EXPERIMENT_PROTOCOL_FILENAME}: {error}"
        ) from error

    if not isinstance(protocol, dict):
        raise ValueError(
            f"Malformed {EXPERIMENT_PROTOCOL_FILENAME}: root must be an object."
        )

    required_fields = {
        "baseline_run_number",
        "baseline_required",
        "development_run_numbers",
        "final_run_number",
        "final_evaluation_required",
        "final_metadata_filename",
        "final_state_filename",
    }
    missing_fields = sorted(required_fields - protocol.keys())

    if missing_fields:
        raise ValueError(
            f"Malformed {EXPERIMENT_PROTOCOL_FILENAME}: missing fields "
            f"{missing_fields}."
        )

    baseline_run_number = protocol["baseline_run_number"]
    if (
        not isinstance(baseline_run_number, int)
        or isinstance(baseline_run_number, bool)
        or baseline_run_number < 0
    ):
        raise ValueError(
            f"Malformed {EXPERIMENT_PROTOCOL_FILENAME}: "
            "baseline_run_number must be a non-negative integer."
        )

    if not isinstance(protocol["baseline_required"], bool):
        raise ValueError(
            f"Malformed {EXPERIMENT_PROTOCOL_FILENAME}: "
            "baseline_required must be a boolean."
        )

    development_runs = protocol["development_run_numbers"]

    if (
        not isinstance(development_runs, list)
        or not development_runs
        or any(
            not isinstance(run_number, int)
            or isinstance(run_number, bool)
            or run_number < 1
            for run_number in development_runs
        )
        or development_runs != sorted(set(development_runs))
        or baseline_run_number in development_runs
    ):
        raise ValueError(
            f"Malformed {EXPERIMENT_PROTOCOL_FILENAME}: "
            "development_run_numbers must be a non-empty, sorted list "
            "of unique positive integers excluding baseline_run_number."
        )

    final_run_number = protocol["final_run_number"]

    if (
        not isinstance(final_run_number, int)
        or isinstance(final_run_number, bool)
        or final_run_number < 1
        or final_run_number in development_runs
        or final_run_number == baseline_run_number
    ):
        raise ValueError(
            f"Malformed {EXPERIMENT_PROTOCOL_FILENAME}: final_run_number "
            "must be a positive integer outside development_run_numbers."
        )

    if not isinstance(protocol["final_evaluation_required"], bool):
        raise ValueError(
            f"Malformed {EXPERIMENT_PROTOCOL_FILENAME}: "
            "final_evaluation_required must be a boolean."
        )

    for field in ("final_metadata_filename", "final_state_filename"):
        value = protocol[field]

        if (
            not isinstance(value, str)
            or not value
            or osp.basename(value) != value
        ):
            raise ValueError(
                f"Malformed {EXPERIMENT_PROTOCOL_FILENAME}: {field} "
                "must be a non-empty filename without directory components."
            )

    return protocol


def validate_baseline(folder_name, protocol):
    baseline_run_number = protocol["baseline_run_number"]
    baseline_run_name = f"run_{baseline_run_number}"
    baseline_dir = osp.join(folder_name, baseline_run_name)
    final_info_path = osp.join(baseline_dir, "final_info.json")
    metadata_path = osp.join(
        baseline_dir,
        protocol["final_metadata_filename"],
    )

    try:
        with open(final_info_path, encoding="utf-8") as file:
            final_info = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"invalid baseline results at {final_info_path}: {error}"
        ) from error

    if not isinstance(final_info, dict):
        raise ValueError(
            f"invalid baseline results at {final_info_path}: root must be an object"
        )

    try:
        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"invalid baseline metadata at {metadata_path}: {error}"
        ) from error

    if not isinstance(metadata, dict):
        raise ValueError(
            f"invalid baseline metadata at {metadata_path}: root must be an object"
        )

    expected_metadata = {
        "phase": "development",
        "run_name": baseline_run_name,
        "final_evaluation": False,
    }
    for field, expected_value in expected_metadata.items():
        if metadata.get(field) != expected_value:
            raise ValueError(
                f"invalid baseline metadata: {field!r} must equal "
                f"{expected_value!r}"
            )

    return final_info


def prepare_baseline(folder_name, protocol, timeout=7200):
    if protocol is None:
        raise ValueError(
            "Baseline preparation requires an explicit experiment protocol."
        )

    return_code, _ = run_experiment(
        folder_name,
        protocol["baseline_run_number"],
        timeout=timeout,
        return_feedback=False,
    )
    if return_code != 0:
        return False

    validate_baseline(folder_name, protocol)
    return True


def is_all_completed(coder_output):
    return coder_output.strip() == "ALL_COMPLETED"


def validate_final_postconditions(folder_name, protocol):
    final_run_number = protocol["final_run_number"]
    final_run_name = f"run_{final_run_number}"
    final_run_dir = osp.join(folder_name, final_run_name)
    final_info_path = osp.join(final_run_dir, "final_info.json")
    metadata_path = osp.join(
        final_run_dir,
        protocol["final_metadata_filename"],
    )
    state_path = osp.join(
        folder_name,
        protocol["final_state_filename"],
    )

    try:
        with open(final_info_path, encoding="utf-8") as file:
            json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        print(
            f"Final postcondition failed: invalid {final_info_path}: {error}"
        )
        return False

    try:
        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        print(
            f"Final postcondition failed: invalid {metadata_path}: {error}"
        )
        return False

    if not isinstance(metadata, dict):
        print("Final postcondition failed: final metadata must be an object.")
        return False

    expected_metadata = {
        "phase": "final_test",
        "run_name": final_run_name,
        "final_evaluation": True,
    }

    for field, expected_value in expected_metadata.items():
        if metadata.get(field) != expected_value:
            print(
                "Final postcondition failed: metadata field "
                f"{field!r} must equal {expected_value!r}."
            )
            return False

    try:
        with open(state_path, encoding="utf-8") as file:
            state = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        print(
            f"Final postcondition failed: invalid {state_path}: {error}"
        )
        return False

    if not isinstance(state, dict) or state.get("status") != "completed":
        print(
            "Final postcondition failed: root final-evaluation state "
            "must have status 'completed'."
        )
        return False

    return True

def run_experiment(
    folder_name,
    run_num,
    timeout=7200,
    return_feedback=True,
):

    cwd = osp.abspath(
        folder_name
    )

    run_name, run_dir, snapshot_path = refuse_existing_run_targets(
        cwd,
        run_num,
    )
    create_run_snapshot(
        osp.join(cwd, "experiment.py"),
        snapshot_path,
    )

    # ------------------------------------------------------------
    # LAUNCH EXPERIMENT
    # ------------------------------------------------------------

    command = [
        "python",
        "experiment.py",
        f"--out_dir=run_{run_num}",
    ]

    try:

        result = subprocess.run(
            command,
            cwd=cwd,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )

        if result.stderr:
            print(
                result.stderr,
                file=sys.stderr,
            )

        # --------------------------------------------------------
        # FAILED RUN
        # --------------------------------------------------------

        if result.returncode != 0:

            print(
                f"Run {run_num} failed with return code "
                f"{result.returncode}"
            )

            preserve_failed_run(
                cwd,
                run_num,
                "nonzero_exit",
                {
                    "return_code": result.returncode,
                    "stderr": result.stderr[-MAX_STDERR_OUTPUT:],
                },
            )

            stderr_output = (
                result.stderr
            )

            if (
                len(stderr_output)
                > MAX_STDERR_OUTPUT
            ):
                stderr_output = (
                    "..."
                    + stderr_output[
                        -MAX_STDERR_OUTPUT:
                    ]
                )

            next_prompt = (
                "Run failed with the following error:\n\n"
                f"{stderr_output}\n\n"
                "Fix the error in `experiment.py` while preserving "
                "the intended experiment."
            )

            return (
                result.returncode,
                next_prompt,
            )

        # --------------------------------------------------------
        # SUCCESSFUL RUN
        # --------------------------------------------------------

        final_info_path = osp.join(run_dir, "final_info.json")

        # --------------------------------------------------------
        # FINAL_INFO GUARD
        # --------------------------------------------------------

        if not osp.exists(
            final_info_path
        ):

            print(
                f"Run {run_num} completed but did not produce "
                "the required final_info.json."
            )

            preserve_failed_run(
                cwd,
                run_num,
                "missing_final_info",
                {"return_code": result.returncode},
            )

            next_prompt = f"""
Run {run_num} executed successfully, but the required file

`run_{run_num}/final_info.json`

was not created.

This violates the experiment output contract.

Fix `experiment.py` so that every successful run creates
`final_info.json`.

Preserve the experimental logic that was just implemented.

Do not redesign or replace the experiment.

You may keep any supplementary experiment-specific JSON files.

`final_info.json` must contain the primary evaluation metrics using:

{{
    "metric_name": {{
        "means": <numeric value>,
        "stds": <numeric value>
    }}
}}

Fix only the missing or incompatible final output generation.
"""

            return (
                1,
                next_prompt,
            )

        # --------------------------------------------------------
        # READ ALL PRIMARY METRICS
        # --------------------------------------------------------

        try:
            with open(final_info_path, "r", encoding="utf-8") as f:
                results = json.load(f)
        except (OSError, json.JSONDecodeError) as error:
            preserve_failed_run(
                cwd,
                run_num,
                "invalid_final_info",
                {
                    "return_code": result.returncode,
                    "error": str(error),
                },
            )
            return (
                1,
                "Run produced an invalid final_info.json. Fix its JSON output "
                "while preserving the intended experiment.",
            )

        if not isinstance(results, dict):
            preserve_failed_run(
                cwd,
                run_num,
                "invalid_final_info",
                {
                    "return_code": result.returncode,
                    "error": "JSON root must be an object",
                },
            )
            return (
                1,
                "Run produced an invalid final_info.json: its JSON root must "
                "be an object. Fix the output while preserving the intended "
                "experiment.",
            )

        if not return_feedback:
            return (
                result.returncode,
                "",
            )

        # Extract means for feedback to the scientist.
        # Keep every metric present in final_info.json.
        result_means = {}

        for key, value in results.items():

            if (
                isinstance(
                    value,
                    dict,
                )
                and "means" in value
            ):
                result_means[
                    key
                ] = value[
                    "means"
                ]

        next_prompt = f"""Run {run_num} completed. Here are the results:

{result_means}

Decide if you need to re-plan your experiments given the result
(you often will not need to).

Someone else will be using `notes.txt` to perform a writeup on this
in the future. Please include all relevant information for the writeup
on Run {run_num}, including the experiment description, results, and
important scientific interpretation.

Then implement the next thing on your list.

Implement the next experimental configuration directly in `experiment.py`.

Do not make the scientific behavior depend on
`run_{run_num + 1}` or any other output-directory name.
The output directory is only used to save the results.

We will then run the command
`python experiment.py --out_dir=run_{run_num + 1}`.

YOUR PROPOSED CHANGE MUST USE THIS COMMAND FORMAT,
DO NOT ADD ADDITIONAL COMMAND LINE ARGS.

If you are finished with experiments, respond with 'ALL_COMPLETED'."""

        return (
            result.returncode,
            next_prompt,
        )

    except TimeoutExpired:

        print(
            f"Run {run_num} timed out "
            f"after {timeout} seconds"
        )

        preserve_failed_run(
            cwd,
            run_num,
            "timeout",
            {"timeout_seconds": timeout},
        )

        next_prompt = f"""
Run {run_num} timed out after {timeout} seconds.

Modify `experiment.py` so the intended experiment can complete within
the available runtime.

Preserve the scientific purpose of the experiment.
"""

        return (
            1,
            next_prompt,
        )


# ================================================================
# RUN PLOTTING
# ================================================================

def run_plotting(
    folder_name,
    timeout=600,
):

    cwd = osp.abspath(
        folder_name
    )

    command = [
        "python",
        "plot.py",
    ]

    try:

        result = subprocess.run(
            command,
            cwd=cwd,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )

        if result.stderr:
            print(
                result.stderr,
                file=sys.stderr,
            )

        if result.returncode != 0:

            print(
                "Plotting failed with return code "
                f"{result.returncode}"
            )

            next_prompt = (
                "Plotting failed with the following error:\n\n"
                f"{result.stderr}"
            )

        else:

            next_prompt = ""

        return (
            result.returncode,
            next_prompt,
        )

    except TimeoutExpired:

        print(
            "Plotting timed out after "
            f"{timeout} seconds"
        )

        next_prompt = (
            "Plotting timed out after "
            f"{timeout} seconds"
        )

        return (
            1,
            next_prompt,
        )


# ================================================================
# PERFORM EXPERIMENTS
# ================================================================

def perform_experiments(
    idea,
    folder_name,
    coder,
    baseline_results,
) -> bool:

    protocol = load_experiment_protocol(folder_name)

    # ============================================================
    # EXPERIMENT LOOP
    # ============================================================

    current_iter = 0
    successful_development_runs = 0
    unresolved_development_failure = False

    if protocol is None:
        development_run_numbers = list(
            range(1, MAX_RUNS + 1)
        )
    else:
        development_run_numbers = protocol[
            "development_run_numbers"
        ]

    run_index = 0

    next_prompt = coder_prompt.format(
        title=idea[
            "Title"
        ],
        idea=idea[
            "Experiment"
        ],
        max_runs=len(development_run_numbers),
        baseline_results=baseline_results,
    )

    while (
        run_index
        < len(development_run_numbers)
    ):

        if (
            current_iter
            >= MAX_ITERS
        ):

            print(
                "Max iterations reached"
            )

            break

        # --------------------------------------------------------
        # SAVE EXPERIMENT.PY BEFORE AIDER EDIT
        # --------------------------------------------------------

        experiment_path = osp.join(
            folder_name,
            "experiment.py",
        )

        with open(
            experiment_path,
            "r",
            encoding="utf-8",
        ) as f:
            before_code = f.read()

        # --------------------------------------------------------
        # ASK SCIENTIST TO IMPLEMENT NEXT CHANGE
        # --------------------------------------------------------

        coder_out = coder.run(
            next_prompt
        )

        print(
            coder_out
        )

        if is_all_completed(coder_out):
            if protocol is None:
                break

            if unresolved_development_failure:
                print(
                    "Development cannot complete while the latest edit or "
                    "run failure remains unresolved."
                )
                return False

            if successful_development_runs < 1:
                print(
                    "ALL_COMPLETED is not accepted before at least one "
                    "successful development run."
                )
                next_prompt = (
                    "You must implement and successfully run at least one "
                    "development experiment before responding with the exact "
                    "completion token ALL_COMPLETED."
                )
                current_iter += 1
                continue

            break

        # --------------------------------------------------------
        # EXPERIMENT CHANGE GUARD
        # --------------------------------------------------------

        with open(
            experiment_path,
            "r",
            encoding="utf-8",
        ) as f:
            after_code = f.read()

        if (
            before_code
            == after_code
        ):

            print(
                "experiment.py was not modified."
            )

            next_prompt = (
                "You did not modify experiment.py. "
                "You must implement the proposed experiment by editing "
                "experiment.py now. "
                "Do not only describe your plan and do not ask for confirmation."
            )

            current_iter += 1
            unresolved_development_failure = True

            continue

        # --------------------------------------------------------
        # RUN IMPLEMENTED EXPERIMENT
        # --------------------------------------------------------

        (
            return_code,
            next_prompt,
        ) = run_experiment(
            folder_name,
            development_run_numbers[run_index],
        )

        if (
            return_code
            == 0
        ):

            run_index += 1
            successful_development_runs += 1
            current_iter = 0
            unresolved_development_failure = False

        else:
            current_iter += 1
            unresolved_development_failure = True

    # ------------------------------------------------------------
    # FAILED TO COMPLETE EXPERIMENT LOOP
    # ------------------------------------------------------------

    if (
        current_iter
        >= MAX_ITERS
    ):

        print(
            "Not all experiments completed."
        )

        return False

    if protocol is not None:
        if unresolved_development_failure:
            print("Development ended with an unresolved failure.")
            return False

        if successful_development_runs < 1:
            print("No development run completed successfully.")
            return False

        if protocol["final_evaluation_required"]:
            final_run_number = protocol["final_run_number"]

            # run_experiment snapshots the frozen experiment.py as run_5.py
            # before launching it. The experiment coder is never called again.
            final_return_code, _ = run_experiment(
                folder_name,
                final_run_number,
                return_feedback=False,
            )

            if final_return_code != 0:
                print(
                    f"Required final run {final_run_number} failed; "
                    "it will not be retried automatically."
                )
                return False

            if not validate_final_postconditions(
                folder_name,
                protocol,
            ):
                return False

            # The development coder is not called after final evaluation.
            # Run the frozen plotting implementation once, only after all
            # final postconditions have passed.
            plotting_return_code, _ = run_plotting(
                folder_name
            )

            if plotting_return_code != 0:
                print(
                    "Plotting failed after final evaluation; the final run "
                    "will not be retried."
                )
                return False

            return True

    # ============================================================
    # PLOTTING
    # ============================================================

    current_iter = 0

    plot_path = osp.join(
        folder_name,
        "plot.py",
    )

    # Save the original plotting code only for logging purposes.
    with open(
        plot_path,
        "r",
        encoding="utf-8",
    ) as f:
        before_plot_code = f.read()

    next_prompt = f"""
Great job! Please modify `plot.py` to generate the most relevant plots
for the final writeup of this experiment.

Research title:

{idea["Title"]}

Research idea:

{idea["Experiment"]}

Review the completed experimental runs, `notes.txt`, and the outputs
produced by the experiment.

Make sure `plot.py` reflects the experiment that was actually performed.
If the experiment introduced new results or comparisons that the existing
plots do not represent, update the plotting code accordingly.

When labeling experimental runs, derive each label from the actual
experiment history, `notes.txt`, and the code or configuration used for
that run.

Do not infer a run's scientific meaning from its run number alone.

Do not hardcode assumptions such as:
- run_1 = one method,
- run_2 = another method,
- run_3 = a specific hyperparameter value,

unless that exact mapping is supported by the completed experiment history.

If the exact scientific configuration of a run cannot be verified, use a
neutral label such as "Experimental configuration 1" rather than inventing
a scientific description.

Only include completed runs that are scientifically relevant to the final
figures.

Preserve useful existing plots.

Only use results that actually exist.
Do not fabricate missing results.

We will run:

`python plot.py`
"""

    while True:

        # --------------------------------------------------------
        # LET AIDER ADAPT/FIX PLOTTING
        # --------------------------------------------------------

        coder_out = coder.run(
            next_prompt
        )

        print(
            coder_out
        )

        # --------------------------------------------------------
        # LOG WHETHER PLOT.PY CHANGED
        # --------------------------------------------------------

        with open(
            plot_path,
            "r",
            encoding="utf-8",
        ) as f:
            after_plot_code = f.read()

        if (
            before_plot_code
            == after_plot_code
        ):

            print(
                "plot.py was not modified."
            )

        else:

            print(
                "plot.py was updated for the completed experiment."
            )

        # --------------------------------------------------------
        # RUN PLOTTING
        # --------------------------------------------------------

        (
            return_code,
            plotting_error,
        ) = run_plotting(
            folder_name
        )

        current_iter += 1

        if (
            return_code
            == 0
        ):

            break

        if (
            current_iter
            >= MAX_ITERS
        ):

            break

        # --------------------------------------------------------
        # PLOTTING ERROR REPAIR
        # -------------------------------------------------------
        next_prompt = f"""
`plot.py` failed with the following error:

{plotting_error}

Fix the plotting error in `plot.py`.

Preserve the scientifically relevant plots that have already been
implemented.

Do not remove experiment-specific plots simply to make the script run.

Preserve scientifically accurate run labels. Do not invent a run's
configuration from its run number.

Do not fabricate missing results.

We will run:

`python plot.py`
"""

        # Compare subsequent edits against the latest plot.py.
        with open(
            plot_path,
            "r",
            encoding="utf-8",
        ) as f:
            before_plot_code = f.read()

    if (
        current_iter
        >= MAX_ITERS
        and return_code != 0
    ):

        print(
            "Plotting did not complete successfully."
        )

    # ============================================================
    # NOTES
    # ============================================================

    generated_figures = sorted(
        filename
        for filename in os.listdir(folder_name)
        if filename.lower().endswith(".png")
    )

    next_prompt = f"""
Please modify `notes.txt` with an in-depth description of each generated
figure and its exact filename.

The following figure files were actually generated:

{generated_figures}

Describe only figures from this list.

For every figure, include:

- the exact filename,
- what the figure shows,
- what experimental setting, method, condition, or comparison it represents,
- what the important visual elements mean,
- the main scientific purpose or takeaway,
- and the manuscript section where the figure would be most appropriate.

Determine the appropriate manuscript section from the scientific role
of the figure.

Use your scientific judgment rather than relying on a fixed list of
plot types or experiment-specific assumptions.

Do not invent figure filenames, results, interpretations, or experimental
details.

Do not treat internal run names, directory names, or pipeline artifacts
as scientific concepts. When possible, describe the actual scientific
configuration represented by the figure.

Clearly state the recommended manuscript section for every figure.

Use a consistent format such as:

Figure: <exact filename>
Recommended section: <manuscript section>
Description: <what the figure shows>
Scientific takeaway: <why the figure matters>

Somebody else will use `notes.txt` to write the scientific report and place
the figures in the appropriate manuscript sections.
"""
    coder.run(
        next_prompt
    )

    return True
