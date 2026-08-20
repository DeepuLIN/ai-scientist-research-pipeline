# AI Scientist — Extended Research Automation Pipeline

An extended implementation of **The AI Scientist** for automated scientific experimentation, analysis, manuscript generation, citation discovery, and peer review.

This repository builds on the original **The AI Scientist** implementation by Lu et al. / Sakana AI and extends the research pipeline with additional safeguards for experiment execution, result validation, scientific writing, citation handling, review robustness, and modern LLM support.

The goal is not simply to generate experiments and papers, but to make the automated research workflow more reliable, reproducible, and resistant to unsupported scientific claims.

---

## Overview

The system automates a substantial portion of the research lifecycle:

```text
Research Template
      │
      ▼
Idea Generation
      │
      ▼
Novelty Search
      │
      ▼
Experiment Design
      │
      ▼
Code Modification
      │
      ▼
Experiment Execution
      │
      ▼
Result Validation
      │
      ▼
Plot Generation
      │
      ▼
Scientific Write-up
      │
      ▼
Literature / Citation Search
      │
      ▼
Manuscript Refinement
      │
      ▼
LaTeX / PDF Generation
      │
      ▼
Automated Peer Review
```

The repository retains the core autonomous-scientist architecture while introducing additional controls around some of the most failure-prone parts of automated research.

---

## Key Improvements

### Experiment Execution

Experiment execution has been made more defensive and predictable.

The pipeline includes:

- bounded experiment iterations;
- bounded numbers of experimental runs;
- experiment timeout handling;
- subprocess return-code validation;
- cleanup of failed run directories;
- controlled stderr propagation;
- explicit completion signalling;
- preservation of experiment code associated with individual runs.

These changes reduce the likelihood that failed experiments silently propagate into later stages of the research pipeline.

---

### Result Grounding

Scientific claims should originate from completed experimental artifacts rather than assumptions made by the language model.

The modified workflow therefore emphasizes:

- completed experiment outputs as the source of truth;
- `notes.txt` as an experiment-to-manuscript interface;
- explicit separation between experimental artifacts and scientific concepts;
- prevention of unsupported metrics or comparisons;
- matched experimental baselines where required;
- exclusion of incomplete experiments from reported findings.

The manuscript-generation prompts explicitly instruct the model not to invent:

- results;
- metrics;
- figures;
- comparisons;
- statistical significance;
- unsupported interpretations.

---

### Scientific Write-up

The write-up pipeline has been expanded to provide stronger control over how experimental evidence enters the manuscript.

Typical manuscript sections include:

```text
Abstract
Introduction
Related Work
Background
Method
Experimental Setup
Results
Conclusion / Future Work
```

The system uses completed experimental outputs, generated figures, and experiment notes when constructing the paper.

Additional safeguards encourage the writer to:

- use exact generated figure filenames;
- place figures only in scientifically appropriate sections;
- avoid referring to internal run names as scientific concepts;
- distinguish experimental results from interpretation;
- avoid unsupported claims;
- maintain consistency between results and conclusions.

---

### Citation Discovery

Literature search is integrated into the write-up pipeline.

Supported scholar backends include:

```text
OpenAlex
Semantic Scholar
```

OpenAlex can be selected from the command line:

```bash
--engine openalex
```

Citation discovery occurs after the initial manuscript structure has been created so that searches can be driven by specific claims and missing literature context.

The citation workflow is designed to ensure that:

- literature is discovered through the configured search backend;
- selected papers correspond to manuscript claims;
- BibTeX entries are inserted into the manuscript bibliography;
- citations use valid bibliography keys;
- duplicate references are avoided;
- unsupported citations are not fabricated.

---

### Review Robustness

Automated peer review supports multiple independent reviewer responses and optional reflection.

The review pipeline includes safeguards around:

- invalid JSON responses;
- failed review parsing;
- ensemble review aggregation;
- numerical review scores;
- meta-review generation;
- reflection rounds.

Rather than silently continuing when all reviewer outputs are invalid, the pipeline can fail explicitly so that an invalid review is not mistaken for a valid scientific assessment.

---

### Modern LLM Support

The model interface has been extended to support newer model families while preserving compatibility with the existing AI Scientist architecture.

Depending on configuration, the repository supports models from providers including:

- OpenAI;
- Anthropic;
- Google;
- DeepSeek;
- OpenRouter;
- Amazon Bedrock;
- Vertex AI.

Example:

```bash
python launch_scientist.py \
  --experiment seir \
  --model gpt-5.6-sol \
  --engine openalex
```

---

## Featured Experiments

### Airfoil Self-Noise

One experimental workflow applies the AI Scientist pipeline to the **Airfoil Self-Noise** regression problem.

The study investigates data-driven prediction of aerodynamic noise and explores whether alternative representations and modeling strategies can improve prediction quality.

The experimental workflow includes:

- baseline regression models;
- controlled train/test evaluation;
- RMSE, MAE, and R² evaluation;
- nonlinear regression models;
- automated experiment generation;
- automated analysis and scientific write-up.

One generated research direction explores a **smooth angle basis**, using spline-based representations and interactions to model nonlinear relationships involving angle of attack.

This experiment provides a useful test of the system on a conventional tabular scientific machine-learning problem where quantitative baselines and candidate improvements can be evaluated directly.

---

### Budget-Constrained SEIR Intervention Timing

The SEIR experiment investigates how finite intervention resources should be distributed over time during an epidemic.

A time-dependent SEIR model represents interventions as bounded reductions in transmission:

```text
β(t) = β₀(1 - u(t))
```

Interventions can be continuous or divided into multiple pulses.

Schedules are compared under a common integrated intervention cost, allowing the system to investigate:

- intervention timing;
- intensity;
- duration;
- pulse count;
- pulse separation;
- peak infectious prevalence;
- cumulative infections.

Rather than assuming that minimizing epidemic peak and minimizing total infections are equivalent objectives, the experiment constructs equal-cost Pareto comparisons between them.

The completed study found an important distinction between **epidemic flattening** and **long-term infection prevention**: optimized finite interventions could substantially reduce and delay epidemic peaks while producing much smaller reductions in eventual cumulative infections.

The experiment also evaluates robustness across epidemiological parameters and initial epidemic conditions.

---

### Additional Template-Based Research

The repository retains the template-driven architecture of The AI Scientist.

A research template can contain components such as:

```text
templates/<experiment>/
├── experiment.py
├── plot.py
├── ideas.json
├── seed_ideas.json
├── notes.txt
└── latex/
    └── template.tex
```

This allows new research problems to be introduced without rewriting the orchestration pipeline itself.

A template defines the experimental environment, while the AI Scientist proposes and evaluates modifications within that environment.

---

## Repository Structure

A simplified view of the repository is:

```text
.
├── ai_scientist/
│   ├── generate_ideas.py
│   ├── llm.py
│   ├── perform_experiments.py
│   ├── perform_review.py
│   ├── perform_writeup.py
│   └── ...
│
├── templates/
│   ├── seir/
│   ├── airfoil/
│   └── ...
│
├── example_papers/
├── launch_scientist.py
├── requirements.txt
├── LICENSE
└── README.md
```

The major responsibilities are separated between idea generation, LLM communication, experiment execution, manuscript generation, and review.

---

## Installation

A virtual environment is strongly recommended.

### Using `uv`

Create an environment:

```bash
uv venv --python 3.11
```

Activate it:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
uv pip install -r requirements.txt
```

---

## API Configuration

Configure the API credentials required by the model/provider you intend to use.

For OpenAI, for example:

```bash
export OPENAI_API_KEY="your-api-key"
```

Never commit API keys to the repository.

For persistent local development, environment variables can instead be loaded using your preferred shell configuration or secret-management mechanism.

---

## Running AI Scientist

General usage:

```bash
python launch_scientist.py --help
```

A typical experiment can be launched with:

```bash
python launch_scientist.py \
  --experiment seir \
  --model gpt-5.6-sol \
  --engine openalex
```

---

## Reusing Existing Ideas

Idea generation can be skipped when a template already contains the desired research ideas:

```bash
python launch_scientist.py \
  --experiment seir \
  --model gpt-5.6-sol \
  --skip-idea-generation \
  --engine openalex
```

Novelty checking can also be skipped:

```bash
python launch_scientist.py \
  --experiment seir \
  --model gpt-5.6-sol \
  --skip-idea-generation \
  --skip-novelty-check \
  --engine openalex
```

For example, to process a single existing idea and generate a LaTeX paper:

```bash
python launch_scientist.py \
  --experiment seir \
  --model gpt-5.6-sol \
  --skip-idea-generation \
  --skip-novelty-check \
  --num-ideas 1 \
  --writeup latex \
  --engine openalex
```

---

## Baseline Experiments

Before launching an autonomous research run, it is useful to verify that the experiment template itself works.

For example:

```bash
cd templates/seir

python experiment.py --out_dir=run_0
```

A valid baseline should produce the expected experimental output before the AI Scientist begins modifying the experiment.

This helps distinguish failures in the autonomous research process from failures already present in the template.

---

## Generated Research Artifacts

A completed research run may produce artifacts such as:

```text
run_1/
run_2/
run_3/
...
notes.txt
latex/template.tex
references
figures
PDF manuscript
review.txt
```

The exact contents depend on the experiment and which stages successfully complete.

Intermediate artifacts are deliberately retained where useful because they make it possible to inspect how the final scientific claims were produced.

---

## Design Principles

This fork places particular emphasis on several principles.

### Fail Explicitly

An invalid experiment, malformed review, missing result, or failed manuscript stage should not silently become scientific output.

### Ground Claims in Artifacts

Experimental claims should be traceable to completed runs and generated results.

### Separate Pipeline State from Scientific Meaning

Internal filenames, run IDs, and orchestration details should not accidentally appear as scientific concepts in a manuscript.

### Preserve Negative Results

An experiment does not need to outperform its baseline to be scientifically useful.

The system should report unsuccessful or weak improvements accurately rather than manufacture a positive result.

### Prefer Reproducibility Over Presentation

When a figure, metric, comparison, or citation cannot be verified, omitting it is preferable to fabricating it.

---

## Limitations

Automated scientific research remains experimental.

LLM-generated research can still contain:

- incorrect interpretations;
- incomplete literature coverage;
- inappropriate experimental designs;
- coding errors;
- statistical mistakes;
- unsupported assumptions;
- misleading causal conclusions.

Automated review is also not a substitute for expert peer review.

Generated manuscripts should therefore be treated as research artifacts requiring human inspection rather than automatically trusted scientific conclusions.

---

## Acknowledgements

This repository builds upon **The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery** by Chris Lu, Cong Lu, Robert Tjarko Lange, Jakob Foerster, Jeff Clune, and David Ha.

The original AI Scientist project developed by **Sakana AI** provided the foundation for automated idea generation, experimentation, manuscript writing, and scientific review used by this project.

This fork extends that foundation with additional experiment-execution safeguards, result validation, failure handling, manuscript-grounding controls, citation-search changes, review robustness, updated model support, and additional experimental workflows.

The original authors deserve full credit for the architecture and research that made these extensions possible.

---

## License

This repository retains the licensing requirements and attribution associated with the original AI Scientist project.

See [`LICENSE`](LICENSE) for the complete license terms.

Modifications and additional experimental work in this repository build upon the original implementation and do not remove or supersede the rights, notices, or attribution of the upstream project.

---

## Citation

If your work uses the original AI Scientist methodology, please cite the original work:

```bibtex
@article{lu2024aiscientist,
  title={The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery},
  author={Lu, Chris and Lu, Cong and Lange, Robert Tjarko and
          Foerster, Jakob and Clune, Jeff and Ha, David},
  journal={arXiv preprint arXiv:2408.06292},
  year={2024}
}
```

---

## Status

This repository is an experimental research system.

It is intended for exploring autonomous scientific experimentation and improving the reliability of AI-assisted research workflows. Generated experiments, analyses, reviews, and manuscripts should be independently inspected before being treated as scientifically validated results.