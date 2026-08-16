# AI Scientist Airfoil

This repository is a fork and experimental extension of
[SakanaAI/AI-Scientist](https://github.com/SakanaAI/AI-Scientist), the project
introduced by Sakana AI and its research collaborators in *The AI Scientist:
Towards Fully Automated Open-Ended Scientific Discovery*.

Sakana AI created the original AI Scientist system, orchestration, research
templates, paper-generation workflow, and review workflow. This fork adds an
Airfoil Self-Noise regression template and reliability controls around
experiment outputs, plotting, LaTeX builds, launcher failures, and a one-time
final-evaluation protocol. It is not affiliated with or endorsed by Sakana AI.

The original copyright and **The AI Scientist Source Code License** remain
applicable. Read [LICENSE](LICENSE) before using or distributing this work. In
particular, the license requires prominent disclosure when AI Scientist is used
to generate or disseminate a scientific manuscript, paper, or technical report.

> **Safety warning:** AI Scientist can execute LLM-written code, install or use
> packages, access the network, and spawn processes. Run it only in an isolated
> environment with appropriate filesystem, credential, process, and network
> controls. Human review remains necessary.

## Project status

This fork is research software under active development. It preserves the
original general AI Scientist workflow while adding an Airfoil Noise case study
whose active template is designed to separate model development from a
one-time held-out evaluation.

The repository also contains a sanitized recovery of an older Airfoil study.
That recovery is historical evidence only: it is not protocol-certified and is
not independent confirmatory evidence. See
[Recovered historical study](#recovered-historical-study) before interpreting
it.

## What comes from SakanaAI

The upstream project provides the core functionality for:

- LLM-assisted idea generation and novelty checking;
- iterative experiment-code editing and execution;
- plot and manuscript generation;
- automated paper review and optional manuscript improvement;
- the original NanoGPT, 2D Diffusion, and Grokking research templates; and
- additional community-contributed templates retained in this repository.

For upstream documentation, examples, and project history, visit the
[original repository](https://github.com/SakanaAI/AI-Scientist). The original
paper and citation are listed under [Citation](#citation).

## What this fork changes

The branch adds or strengthens:

- the `templates/airfoil_noise` regression template;
- an explicit baseline and development/final run protocol;
- durable, fail-closed state for one-time final evaluation;
- strict JSON, metadata, and metric validation;
- preservation of failed run artifacts instead of destructive cleanup;
- protocol-aware plot freshness checks;
- checked LaTeX and BibTeX command failures, timeouts, and PDF freshness;
- import-safe launcher execution and worker-local API client construction;
- nonzero launcher status when any sequential or parallel idea fails;
- explicit opt-in CPU parallelism through `--cpu-parallel`; and
- sanitized historical Airfoil artifacts with provenance and scientific
  caveats.

These controls are implemented for repository reliability, but they do not
make arbitrary LLM-generated code safe and do not retroactively certify older
experiments.

## Installation

Run these commands from the repository root. The Airfoil direct dependencies
are declared with ranges intended for Python 3.11 and 3.12. Other retained
upstream templates may have their own platform, CUDA, or Python constraints.

```bash
uv venv
uv pip install -r requirements.txt
uv pip install -r templates/airfoil_noise/requirements.txt
```

The Airfoil-specific file installs NumPy, scikit-learn, Matplotlib, and
`ucimlrepo`. It contains no GPU dependency; the active Airfoil template is
CPU-compatible. The root requirements install the shared AI Scientist stack,
including provider SDKs, Aider, plotting/PDF packages, and the dependencies
used by upstream templates.

Paper generation additionally requires the `chktex`, `pdflatex`, and `bibtex`
executables to be available on `PATH`. The repository does not install those
system programs.

The exact package versions used by the recovered historical Airfoil study are
unknown. The current dependency ranges must not be treated as a reconstruction
of that historical environment.

## API configuration

Set credentials only for the providers and services you choose. Do not commit
credentials to the repository.

| Service | Configuration used by the code |
| --- | --- |
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Amazon Bedrock | Standard AWS credentials and region supported by the Anthropic SDK |
| Anthropic on Vertex AI | Google Cloud/Anthropic Vertex configuration |
| DeepSeek | `DEEPSEEK_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |
| Gemini | `GEMINI_API_KEY` |
| Semantic Scholar | Optional `S2_API_KEY` |
| OpenAlex | Optional `OPENALEX_MAIL_ADDRESS` for polite-pool access |

Use `python launch_scientist.py --help` to see the model identifiers accepted by
this checkout. Some identifiers are retained as legacy CLI compatibility
aliases and may have been retired by their provider; selecting one produces a
warning rather than silently substituting a different model.

## Running the launcher

The examples below describe supported commands; they invoke external services
and can execute generated experiment code. Review the safety warning first.

### Idea generation and novelty checking

The default workflow generates ideas and checks novelty with Semantic Scholar:

```bash
python launch_scientist.py --experiment airfoil_noise --model gpt-4.1 --num-ideas 2
```

Select OpenAlex with:

```bash
python launch_scientist.py --experiment airfoil_noise --model gpt-4.1 --engine openalex
```

`--skip-idea-generation` loads the template's existing ideas instead of asking
the model to generate new ones. `--skip-novelty-check` reuses existing novelty
decisions instead of performing a new literature search. These flags preserve
their upstream meanings; they do not disable the remaining experiment,
write-up, review, or API workflow.

### Baseline preparation

The Airfoil protocol requires a valid `run_0` development baseline. Prepare it
explicitly with:

```bash
python launch_scientist.py --experiment airfoil_noise --prepare-baseline
```

This mode does not generate ideas or construct an API client, but it does run
the Airfoil experiment and may retrieve the configured UCI dataset. Existing or
failed baseline targets are not silently overwritten.

### Sequential execution

Sequential execution is the default (`--parallel 0`):

```bash
python launch_scientist.py --experiment airfoil_noise --model gpt-4.1
```

The launcher exits nonzero if an idea returns failure or raises an exception.
It reports complete success only if every selected idea succeeds.

### GPU parallel execution

Without `--cpu-parallel`, parallel execution requires GPUs. GPU IDs may be
selected explicitly:

```bash
python launch_scientist.py --experiment airfoil_noise --model gpt-4.1 \
  --parallel 2 --gpus 0,1
```

If `--gpus` is omitted, the launcher uses detected CUDA devices. It reduces the
worker count when fewer GPUs than requested are available and fails when none
are available.

### Explicit CPU parallel execution

CPU workers require explicit opt-in:

```bash
python launch_scientist.py --experiment airfoil_noise --model gpt-4.1 \
  --parallel 2 --cpu-parallel
```

`--cpu-parallel` is valid only with `--parallel` greater than zero. It assigns
no GPU ID to workers. The launcher does not infer CPU safety from dependency
files: the user is responsible for confirming that the selected template and
generated experiment are CPU-compatible. The active Airfoil template is
CPU-compatible; the retained upstream templates generally expect GPUs.

Parallel workers receive serializable settings rather than constructed API
clients. Each worker constructs its own client after process startup. The
parent checks every worker exit code and exits nonzero if any worker fails.

## Airfoil Noise template

The active template is under `templates/airfoil_noise`:

| Path | Purpose |
| --- | --- |
| `experiment.py` | Active baseline experiment and immutable split/final-state controls |
| `plot.py` | Validation and final-test plotting from saved run artifacts |
| `experiment_protocol.json` | Declares baseline, development, final run, required metrics, metadata, and expected final figures |
| `requirements.txt` | Airfoil-specific direct dependencies |
| `prompt.json` | Template description supplied to idea generation |
| `seed_ideas.json` and `ideas.json` | Seed and saved idea inputs |
| `latex/` | Manuscript template and style resources |
| `recovered_study/` | Sanitized historical evidence; not active experiment code |

The experiment uses UCI dataset ID 291, a deterministic grouped split with seed
42, and RMSE, MAE, and R² outputs. Dataset retrieval occurs only when the
experiment is executed; installation and `--help` do not constitute an Airfoil
evaluation.

### Development and final evaluation

The tracked protocol declares:

- `run_0`: required baseline, evaluated on the validation split;
- `run_1` through `run_4`: development runs, evaluated only on validation;
- `run_5`: the separate final-test run.

Validation metrics and final-test metrics come from different phases and must
not be presented as directly comparable measurements.

For protocol-aware orchestration, at least one development run must succeed.
Once development is declared complete, the orchestrator snapshots the frozen
`experiment.py` and invokes the declared final run without another experiment
editing step. Final mode is selected only when the normalized output-directory
basename is exactly `run_5`; names such as `run_50`, `RUN_5`, and
`run_5_extra` remain development runs.

Before the final run accesses held-out labels, it exclusively creates
`FINAL_EVALUATION_STATE.json` in the generated study root with status
`started`. Existing state—including incomplete or unreadable state—blocks
another attempt. The file is changed atomically to `completed` only after the
required final JSON outputs are written. It is never reset or removed
automatically. Recovery after a started or damaged state requires a separately
reviewed human procedure.

Do not delete or edit this state to obtain another look at the same held-out
data. A failed final evaluation remains consumed by design.

## Output and build reliability

Protocol-aware runs validate `final_info.json`, experiment metadata, and
`evaluation_data.json` before accepting success. JSON must be strict and
metrics must be finite. Development metadata must identify the validation
split; final metadata must identify the final-test split. Validation errors
describe structure without embedding row-level arrays in error messages.

Failed experiment attempts are preserved in uniquely named
`failed_run_<n>_attempt_<nnn>` directories with failure metadata. Cleanup of a
failed run cannot remove the root final-evaluation state.

After a valid final run, plotting must successfully create or refresh at least
one expected current-study figure declared in `experiment_protocol.json`:

- `final_test_model_comparison.png`
- `final_test_prediction_scatter.png`
- `final_test_residual_scatter.png`
- `final_test_rmse_by_angle.png`

Unrelated files and unchanged stale figures do not satisfy this check. Plotting
failure stops the workflow before write-up.

LaTeX generation checks `chktex`, then runs and verifies all four build steps:
`pdflatex`, `bibtex`, `pdflatex`, and `pdflatex`. A stale `template.pdf` is
moved aside before compilation, every command and timeout is checked, and an
existing target PDF is not overwritten. Missing, failed, stale, or implausibly
small PDFs cause the write-up to fail rather than allowing review of an older
artifact.

## Recovered historical study

`templates/airfoil_noise/recovered_study` preserves aggregate-only evidence
recovered from ignored local results. It contains:

- `RECOVERY.md`, with the scientific and provenance caveat;
- `development_runs.json`, with aggregate validation summaries for recovered
  development runs;
- `final_summary.json`, with aggregate historical final metrics and aggregate
  subgroup/uncertainty summaries;
- `provenance_manifest.json`, with source and artifact hashes; and
- `final_experiment_snapshot.py`, an exact historical code snapshot retained
  as evidence, not as the active template.

No experiment was rerun, no metric was recalculated, and no durable final state
was manufactured during recovery. Row-level labels, predictions, test indices,
residuals, conformal endpoints, logs, observation-level plots, and the generated
PDF were intentionally excluded from the tracked recovery artifacts.

An earlier exploratory study repeatedly accessed the same deterministic test
split. Consequently, the recovered later study is **not protocol-certified,
leakage-free, untouched, or independent final evidence**. Its aggregate numbers
are historical evidence only. A new confirmatory claim requires a preregistered
protocol and genuinely unobserved data.

## Repository structure

```text
ai_scientist/                     Core upstream workflow plus reliability changes
templates/                        Original, community, and Airfoil templates
templates/airfoil_noise/          Active Airfoil Noise template
templates/airfoil_noise/recovered_study/
                                  Sanitized historical Airfoil artifacts
tests/                            Synthetic output/build reliability tests
experimental/                     Retained upstream experimental utilities
review_ai_scientist/              Retained review resources
review_iclr_bench/                Retained review benchmark resources
results/                          Local/generated results (generally ignored)
launch_scientist.py               Main launcher
LICENSE                           Applicable source-code license
```

## Known limitations

- LLM-generated code is untrusted and can perform unsafe operations.
- Provider model availability and legacy identifiers change independently of
  this repository.
- Native launcher import and `--help` require the shared dependencies to be
  installed because provider and workflow modules are imported at startup.
- CPU parallelism is an explicit user assertion, not an automatic safety or
  performance guarantee.
- The one-time state protects the active Airfoil protocol but cannot make an
  already observed historical split unobserved again.
- A final attempt that reaches `started` remains blocked after failure; there
  is intentionally no automatic retry or reset.
- UCI availability and external LLM/literature services are network-dependent.
- LaTeX output requires external system executables not installed by pip or
  the Airfoil requirements file.
- The recovered historical environment and exact package versions are unknown.
- No fresh final evaluation was performed as part of the repository repair or
  documentation work.

## Citation

If you use the original AI Scientist system, cite the Sakana AI paper:

```bibtex
@article{lu2024aiscientist,
  title={The {AI} {S}cientist: Towards Fully Automated Open-Ended Scientific Discovery},
  author={Lu, Chris and Lu, Cong and Lange, Robert Tjarko and Foerster, Jakob and Clune, Jeff and Ha, David},
  journal={arXiv preprint arXiv:2408.06292},
  year={2024}
}
```

See the [paper](https://arxiv.org/abs/2408.06292), the
[Sakana AI project post](https://sakana.ai/ai-scientist/), and the
[original source repository](https://github.com/SakanaAI/AI-Scientist).

## License and attribution

This fork retains Sakana AI’s licensing and attribution. Sakana AI is identified
as the licensor in [LICENSE](LICENSE), and its copyright and license terms remain
applicable to the original software and this derivative work as specified by
that license. Nothing in this repository implies affiliation with, sponsorship
by, or endorsement from Sakana AI.
