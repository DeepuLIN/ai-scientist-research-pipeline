import argparse
import json
import multiprocessing
import openai
import os
import os.path as osp
import shutil
import sys
import time
import torch
from aider.coders import Coder
from aider.io import InputOutput
from aider.models import Model
from datetime import datetime

from ai_scientist.generate_ideas import generate_ideas, check_idea_novelty
from ai_scientist.llm import create_client, AVAILABLE_LLMS
from ai_scientist.perform_experiments import (
    load_experiment_protocol,
    load_final_info,
    perform_experiments,
    prepare_baseline,
    validate_baseline,
)
from ai_scientist.perform_review import perform_review, load_paper, perform_improvement
from ai_scientist.perform_writeup import perform_writeup, generate_latex

NUM_REFLECTIONS = 1
REQUIRED_IDEA_FIELDS = ("Name", "Title", "Experiment")


def print_time():
    print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run AI scientist experiments")
    parser.add_argument(
        "--skip-idea-generation",
        action="store_true",
        help="Skip idea generation and load existing ideas",
    )
    parser.add_argument(
        "--skip-novelty-check",
        action="store_true",
        help="Skip novelty check and use existing ideas",
    )
    # add type of experiment (nanoGPT, Boston, etc.)
    parser.add_argument(
        "--experiment",
        type=str,
        default="nanoGPT",
        help="Experiment to run AI Scientist on.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4.1",
        choices=AVAILABLE_LLMS,
        help="Model to use for AI Scientist.",
    )
    parser.add_argument(
        "--writeup",
        type=str,
        default="latex",
        choices=["latex"],
        help="What format to use for writeup",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=0,
        help="Number of parallel processes to run. 0 for sequential execution.",
    )
    parser.add_argument(
        "--cpu-parallel",
        action="store_true",
        help=(
            "Run parallel workers on CPU without GPU assignment. Valid only "
            "with --parallel greater than 0. The user is responsible for "
            "ensuring the selected template is CPU-compatible."
        ),
    )
    parser.add_argument(
        "--improvement",
        action="store_true",
        help="Improve based on reviews.",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated list of GPU IDs to use (e.g., '0,1,2'). If not specified, all available GPUs will be used.",
    )
    parser.add_argument(
        "--num-ideas",
        type=int,
        default=2,
        help="Number of ideas to generate",
    )
    parser.add_argument(
        "--engine",
        type=str,
        default="semanticscholar",
        choices=["semanticscholar", "openalex"],
        help="Scholar engine to use.",
    )
    parser.add_argument(
        "--prepare-baseline",
        action="store_true",
        help=(
            "Prepare and validate the configured baseline without generating "
            "ideas or creating an API client."
        ),
    )

    return parser.parse_args()


def get_available_gpus(gpu_ids=None):
    if gpu_ids is not None:
        return [int(gpu_id) for gpu_id in gpu_ids.split(",")]
    return list(range(torch.cuda.device_count()))


def validate_idea(idea, require_novel=False):
    if not isinstance(idea, dict):
        raise ValueError("Each idea must be a JSON object.")
    missing = [field for field in REQUIRED_IDEA_FIELDS if not idea.get(field)]
    if missing:
        raise ValueError(f"Idea is missing required fields: {missing}.")
    if require_novel and not isinstance(idea.get("novel"), bool):
        raise ValueError(
            f"Idea {idea['Name']!r} must contain a boolean 'novel' field."
        )


def get_aider_model_name(model):
    if model.startswith("deepseek-"):
        return f"deepseek/{model}"
    if model == "llama3.1-405b":
        return "openrouter/meta-llama/llama-3.1-405b-instruct"
    return model


def check_latex_dependencies():
    """
    Check if required LaTeX dependencies are installed on the system.
    Returns True if all dependencies are found, False otherwise.
    """
    import shutil
    import sys

    required_dependencies = ['pdflatex', 'chktex']
    missing_deps = []

    for dep in required_dependencies:
        if shutil.which(dep) is None:
            missing_deps.append(dep)
    
    if missing_deps:
        print("Error: Required LaTeX dependencies not found:", file=sys.stderr)
        return False
    
    return True
    
def worker(
    queue,
    base_dir,
    results_dir,
    model,
    writeup,
    improvement,
    gpu_id,
    args,
):
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    worker_name = f"GPU {gpu_id}" if gpu_id is not None else "CPU"
    print(f"Worker on {worker_name} started.")
    worker_failed = False

    try:
        client, client_model = create_client(model)
    except Exception as error:
        print(f"Worker client creation failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    while True:
        idea = queue.get()
        if idea is None:
            break
        try:
            validate_idea(idea)
            success = do_idea(
                base_dir,
                results_dir,
                idea,
                model,
                client,
                client_model,
                writeup,
                improvement,
                args,
                log_file=True,
            )
            print(f"Completed idea: {idea['Name']}, Success: {success}")
        except Exception as error:
            idea_name = (
                idea.get("Name", "<invalid>")
                if isinstance(idea, dict)
                else "<invalid>"
            )
            print(f"Failed idea {idea_name}: {error}", file=sys.stderr)
            success = False

        if not success:
            worker_failed = True

    print(f"Worker on {worker_name} finished.")

    if worker_failed:
        raise SystemExit(1)


def do_idea(
    base_dir,
    results_dir,
    idea,
    model,
    client,
    client_model,
    writeup,
    improvement,
    args,
    log_file=False,
):
    validate_idea(idea)
    ## CREATE PROJECT FOLDER
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    idea_name = f"{timestamp}_{idea['Name']}"
    folder_name = osp.join(results_dir, idea_name)
    assert not osp.exists(folder_name), f"Folder {folder_name} already exists."
    destination_dir = folder_name
    shutil.copytree(base_dir, destination_dir, dirs_exist_ok=True)
    baseline_protocol = load_experiment_protocol(base_dir)
    baseline_results = load_final_info(
        osp.join(base_dir, "run_0", "final_info.json"),
        required_metrics=(
            baseline_protocol.get("required_metrics", [])
            if baseline_protocol is not None
            else None
        ),
    )
    # Check if baseline_results is a dictionary before extracting means
    if isinstance(baseline_results, dict):
        baseline_results = {k: v["means"] for k, v in baseline_results.items()}
    exp_file = osp.join(folder_name, "experiment.py")
    vis_file = osp.join(folder_name, "plot.py")
    notes = osp.join(folder_name, "notes.txt")
    with open(notes, "w") as f:
        f.write(f"# Title: {idea['Title']}\n")
        f.write(f"# Experiment description: {idea['Experiment']}\n")
        f.write(f"## Run 0: Baseline\n")
        f.write(f"Results: {baseline_results}\n")
        f.write(f"Description: Baseline results.\n")
    if log_file:
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        log_path = osp.join(folder_name, "log.txt")
        log = open(log_path, "a")
        sys.stdout = log
        sys.stderr = log
    try:
        print_time()
        print(f"*Starting idea: {idea_name}*")
        ## PERFORM EXPERIMENTS
        fnames = [exp_file, vis_file, notes]
        io = InputOutput(
            yes=True, chat_history_file=f"{folder_name}/{idea_name}_aider.txt"
        )
        main_model = Model(get_aider_model_name(model))
        coder = Coder.create(
            main_model=main_model,
            fnames=fnames,
            io=io,
            stream=False,
            use_git=False,
            edit_format="diff",
            auto_lint=False,
        )

        print_time()
        print(f"*Starting Experiments*")
        try:
            success = perform_experiments(idea, folder_name, coder, baseline_results)
        except Exception as e:
            print(f"Error during experiments: {e}")
            print(f"Experiments failed for idea {idea_name}")
            return False

        if not success:
            print(f"Experiments failed for idea {idea_name}")
            return False

        with open(notes, "a") as f:
            for run_name in sorted(os.listdir(folder_name)):
                if not run_name.startswith("run_") or run_name == "run_0":
                    continue

                result_path = osp.join(folder_name, run_name, "final_info.json")

                if not osp.exists(result_path):
                    continue

                try:
                    with open(result_path, "r") as rf:
                        run_results = json.load(rf)

                    f.write(f"\n## {run_name}: Experimental Results\n")
                    f.write(json.dumps(run_results, indent=2))
                    f.write("\n")
                except Exception as e:
                    print(f"Could not add {run_name} results to notes: {e}")

        print_time()
        print(f"*Starting Writeup*")
        ## PERFORM WRITEUP
        if writeup == "latex":
            writeup_file = osp.join(folder_name, "latex", "template.tex")
            fnames = [exp_file, writeup_file, notes, vis_file]
            main_model = Model(get_aider_model_name(model))
            coder = Coder.create(
                main_model=main_model,
                fnames=fnames,
                io=io,
                stream=False,
                use_git=False,
                edit_format="diff",
                auto_lint=False,
            )
            try:
                writeup_success = perform_writeup(
                    idea,
                    folder_name,
                    coder,
                    client,
                    client_model,
                    engine=args.engine,
                )
            except Exception as e:
                print(f"Failed to perform writeup: {e}")
                return False
            if not writeup_success:
                print("Failed to generate the LaTeX paper.")
                return False
            print("Done writeup")
        else:
            raise ValueError(f"Writeup format {writeup} not supported.")

        print_time()
        print(f"*Starting Review*")
        ## REVIEW PAPER
        if writeup == "latex":
            try:
                paper_path = f"{folder_name}/{idea['Name']}.pdf"

                if not osp.exists(paper_path) or osp.getsize(paper_path) < 10_000:
                    print("Generated PDF is missing or incomplete.")
                    return False

                paper_text = load_paper(paper_path)

                review = perform_review(
                    paper_text,
                    model=client_model,
                    client=client,
                    num_reflections=3,
                    num_fs_examples=1,
                    num_reviews_ensemble=3,
                    temperature=0.1,
                )

                with open(osp.join(folder_name, "review.txt"), "w") as f:
                    f.write(json.dumps(review, indent=4))

            except Exception as e:
                print(f"Failed to perform review: {e}")
                return False

        ## IMPROVE WRITEUP
        if writeup == "latex" and improvement:
            print_time()
            print(f"*Starting Improvement*")
            try:
                perform_improvement(review, coder)
                improvement_success = generate_latex(
                    coder, folder_name, f"{folder_name}/{idea['Name']}_improved.pdf"
                )
                if not improvement_success:
                    print("Failed to generate the improved LaTeX paper.")
                    return False
                paper_text = load_paper(f"{folder_name}/{idea['Name']}_improved.pdf")
                review = perform_review(
                    paper_text,
                    model=client_model,
                    client=client,
                    num_reflections=3,
                    num_fs_examples=1,
                    num_reviews_ensemble=3,
                    temperature=0.1,
                )
                # Store the review in separate review.txt file
                with open(osp.join(folder_name, "review_improved.txt"), "w") as f:
                    f.write(json.dumps(review))
            except Exception as e:
                print(f"Failed to perform improvement: {e}")
                return False
        return True
    except Exception as e:
        print(f"Failed to evaluate idea {idea_name}: {str(e)}")
        return False
    finally:
        print("FINISHED IDEA")
        if log_file:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            log.close()


def main():
    args = parse_arguments()

    base_dir = osp.join("templates", args.experiment)
    protocol = load_experiment_protocol(base_dir)
    baseline_command = (
        "python launch_scientist.py "
        f"--experiment {args.experiment} --prepare-baseline"
    )

    if args.prepare_baseline:
        if protocol is None:
            print(
                "Baseline preparation is supported only for templates with "
                "an explicit experiment_protocol.json.",
                file=sys.stderr,
            )
            raise SystemExit(1)

        try:
            success = prepare_baseline(base_dir, protocol)
        except (OSError, RuntimeError, ValueError) as error:
            print(
                f"Baseline preparation refused or failed: {error}",
                file=sys.stderr,
            )
            raise SystemExit(1) from error

        if not success:
            print(
                "Baseline preparation failed. Preserved attempt evidence must "
                "be reviewed before retrying.",
                file=sys.stderr,
            )
            raise SystemExit(1)

        print("Baseline run_0 prepared and validated in development mode.")
        return

    if protocol is not None and protocol["baseline_required"]:
        try:
            validate_baseline(base_dir, protocol)
        except ValueError as error:
            print(
                f"Required baseline is missing or invalid: {error}\n"
                f"Prepare it explicitly with:\n  {baseline_command}",
                file=sys.stderr,
            )
            raise SystemExit(1) from error

    if args.parallel < 0:
        print("--parallel must be zero or a positive integer.", file=sys.stderr)
        raise SystemExit(1)
    if args.cpu_parallel and args.parallel <= 0:
        print(
            "--cpu-parallel requires --parallel to be greater than 0.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    worker_devices = []
    if args.parallel > 0:
        if args.cpu_parallel:
            worker_devices = [None] * args.parallel
        else:
            available_gpus = get_available_gpus(args.gpus)
            if not available_gpus:
                print(
                    "Parallel execution requires at least one GPU unless "
                    "--cpu-parallel is supplied.",
                    file=sys.stderr,
                )
                raise SystemExit(1)
            if args.parallel > len(available_gpus):
                print(
                    f"Warning: Requested {args.parallel} parallel processes, "
                    f"but only {len(available_gpus)} GPUs are available. "
                    f"Adjusting to {len(available_gpus)}."
                )
                args.parallel = len(available_gpus)
            worker_devices = available_gpus[: args.parallel]

    if worker_devices and all(device is None for device in worker_devices):
        print(f"Using {len(worker_devices)} CPU workers.")
    else:
        print(f"Using GPUs: {worker_devices}")

    # Check LaTeX dependencies before proceeding
    if args.writeup == "latex" and not check_latex_dependencies():
        sys.exit(1)

    # Create client
    client, client_model = create_client(args.model)

    results_dir = osp.join("results", args.experiment)
    ideas = generate_ideas(
        base_dir,
        client=client,
        model=client_model,
        skip_generation=args.skip_idea_generation,
        max_num_generations=args.num_ideas,
        num_reflections=NUM_REFLECTIONS,
    )
    for idea in ideas:
        validate_idea(idea)

    if not args.skip_novelty_check:
        ideas = check_idea_novelty(
            ideas,
            base_dir=base_dir,
            client=client,
            model=client_model,
            engine=args.engine,
        )

    for idea in ideas:
        validate_idea(idea, require_novel=True)

    with open(osp.join(base_dir, "ideas.json"), "w") as f:
        json.dump(ideas, f, indent=4)

    novel_ideas = [idea for idea in ideas if idea["novel"]]

    print(
        f"Generated {len(ideas)} ideas, "
        f"{len(novel_ideas)} were marked novel."
    )
    # novel_ideas = list(reversed(novel_ideas))

    if args.parallel > 0:
        print(f"Running {args.parallel} parallel processes")
        multiprocessing_context = multiprocessing.get_context("spawn")
        queue = multiprocessing_context.Queue()
        for idea in novel_ideas:
            queue.put(idea)

        processes = []
        for i in range(args.parallel):
            gpu_id = worker_devices[i]
            process = multiprocessing_context.Process(
                target=worker,
                args=(
                    queue,
                    base_dir,
                    results_dir,
                    args.model,
                    args.writeup,
                    args.improvement,
                    gpu_id,
                    args,
                ),
            )
            process.start()
            time.sleep(150)
            processes.append(process)

        # Signal workers to exit
        for _ in range(args.parallel):
            queue.put(None)

        for process in processes:
            process.join()

        failed_processes = [
            process
            for process in processes
            if process.exitcode != 0
        ]

        if failed_processes:
            exit_codes = [
                process.exitcode
                for process in failed_processes
            ]
            print(
                "Parallel execution failed; worker exit codes: "
                f"{exit_codes}",
                file=sys.stderr,
            )
            raise SystemExit(1)

        print("All parallel processes completed successfully.")
    else:
        sequential_failed = False
        for idea in novel_ideas:
            print(f"Processing idea: {idea['Name']}")
            try:
                success = do_idea(
                    base_dir,
                    results_dir,
                    idea,
                    args.model,
                    client,
                    client_model,
                    args.writeup,
                    args.improvement,
                    args,
                )
                print(f"Completed idea: {idea['Name']}, Success: {success}")
                if not success:
                    sequential_failed = True
            except Exception as e:
                print(f"Failed to evaluate idea {idea['Name']}: {str(e)}")
                import traceback
                print(traceback.format_exc())
                sequential_failed = True

        if sequential_failed:
            print("One or more ideas failed.", file=sys.stderr)
            raise SystemExit(1)

    print("All ideas evaluated successfully.")


if __name__ == "__main__":
    main()
