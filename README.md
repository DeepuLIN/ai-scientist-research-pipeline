# 🧪 AI Scientist Research Pipeline

### From research idea → executable experiments → validated evidence → scientific paper → automated peer review

An extended research automation pipeline built on **The AI Scientist** by Lu et al. / Sakana AI.

The original AI Scientist demonstrated an ambitious end-to-end workflow in which an LLM can generate research ideas, modify experimental code, execute experiments, produce a manuscript, and review the resulting paper.

This fork keeps that foundation while focusing on a different engineering question:

> **How can an autonomous research pipeline remain useful when experiments fail, outputs are incomplete, context becomes large, citations are missing, reviewers return malformed responses, or the generated manuscript begins drifting away from the actual evidence?**

The result is a more defensive research workflow centered around **experiment validation, evidence-grounded writing, citation integrity, failure recovery, review robustness, and modern LLM support**.

---

# 🔬 Research Pipeline

```text
                           ┌────────────────────┐
                           │   Research Idea    │
                           └─────────┬──────────┘
                                     │
                                     ▼
                           ┌────────────────────┐
                           │   Novelty Search   │
                           └─────────┬──────────┘
                                     │
                                     ▼
                           ┌────────────────────┐
                           │ Experiment Design  │
                           └─────────┬──────────┘
                                     │
                                     ▼
                           ┌────────────────────┐
                           │  Modify Research   │
                           │       Code         │
                           └─────────┬──────────┘
                                     │
                                     ▼
                           ┌────────────────────┐
                           │ Run Experiments    │
                           └─────────┬──────────┘
                                     │
                         ┌───────────┴───────────┐
                         │                       │
                       FAILED                  VALID
                         │                       │
                         ▼                       ▼
                  Retry / Recover         Validate Results
                                                 │
                                                 ▼
                                          Generate Plots
                                                 │
                                                 ▼
                                          Record Evidence
                                           in notes.txt
                                                 │
                                                 ▼
                                          Draft Manuscript
                                                 │
                                                 ▼
                                         Literature Search
                                       OpenAlex / Semantic
                                             Scholar
                                                 │
                                                 ▼
                                         Citation Integration
                                                 │
                                                 ▼
                                        Manuscript Refinement
                                                 │
                                                 ▼
                                           Generate PDF
                                                 │
                                                 ▼
                                          Automated Review
```

The important distinction is that the final paper is not intended to be merely another LLM response.

A complete research run leaves behind a trail of:

```text
research idea
    ↓
experiment code
    ↓
executed runs
    ↓
result artifacts
    ↓
notes / evidence
    ↓
figures
    ↓
manuscript source
    ↓
literature references
    ↓
PDF
    ↓
peer review
```

---

# 🚀 How This Fork Differs From The Original AI Scientist

This repository is **not a ground-up replacement for The AI Scientist**.

The upstream project provides the core architecture and research workflow. This fork modifies and extends several parts of that workflow to make it more suitable for longer-running, failure-prone experimental research.

## At a glance

| Area | Original foundation | Extensions in this fork |
|---|---|---|
| Idea generation | LLM-generated research ideas | Retained |
| Novelty search | Literature-based novelty checking | Retained with selectable scholar backend |
| Experiment coding | Autonomous code editing | Retained |
| Experiment execution | Automated experiment runs | Bounded runs, retries, timeout handling and failure cleanup |
| Failed runs | Agent receives errors | Stronger fail-closed behavior and artifact cleanup |
| Result reporting | Results passed into research workflow | Stronger grounding in completed artifacts |
| Scientific writing | Autonomous LaTeX manuscript generation | Evidence-grounding and anti-fabrication instructions |
| Figures | Automated plotting | Stronger figure provenance and placement rules |
| Citations | Automated literature/citation workflow | OpenAlex support and stricter citation integration |
| Related Work | Generated during write-up | Separated from citation discovery more explicitly |
| Review | Automated LLM peer review | Safer ensemble parsing and failure guards |
| Review reflection | Reflection-based refinement | Reflection prompt handling corrected |
| LLMs | Original provider/model set | Updated support for newer model families |
| Launcher | End-to-end orchestration | Improved import safety and execution structure |
| Failures | Primarily autonomous recovery | More explicit failure boundaries |
| Manuscript claims | LLM-driven synthesis | Experimental artifacts treated as source of truth |

---

# 🛠️ Major Engineering Changes

## 1. Fail-Closed Experiment Execution

One of the most important changes is how failed experiments are treated.

An autonomous researcher will inevitably generate broken code sometimes. A failed run should therefore never become indistinguishable from a successful scientific experiment.

The experiment runner uses bounded execution:

```text
MAX_ITERS = 4
MAX_RUNS  = 5
```

The agent has a limited number of opportunities to repair an experiment instead of entering an uncontrolled correction loop.

Execution also checks subprocess return codes and handles timeouts.

Conceptually:

```text
Generate modification
        │
        ▼
Run experiment
        │
    ┌───┴────┐
    │        │
 success   failure
    │        │
    ▼        ▼
 results   capture error
    │        │
    │        ▼
    │     cleanup
    │        │
    │        ▼
    │     retry
    │
    ▼
next experiment
```

Failed run directories can be removed rather than allowing partial artifacts to contaminate later analysis.

Long stderr output is also bounded before being returned to the coding agent, preventing a massive error trace from unnecessarily consuming model context.

---

# 🔁 2. Bounded Autonomous Experimentation

The original autonomous workflow is powerful, but research agents need explicit boundaries.

This fork constrains both:

- the total number of experimental runs;
- the number of repair attempts for a failed experiment.

The coding agent can still adapt its plan after observing experimental results, but the orchestration layer retains control over how long that process can continue.

This matters for both reliability and API/compute cost.

---

# 📊 3. Experimental Artifacts Become the Source of Truth

A central design principle of this fork is:

> **The manuscript should describe the experiments that actually happened, not the experiments the model remembers proposing.**

Completed experimental outputs are propagated into the scientific workflow.

`notes.txt` acts as an intermediate evidence layer:

```text
experiment.py
      │
      ▼
    run_1
    run_2
    run_3
      │
      ▼
 final_info.json
      │
      ▼
   notes.txt
      │
      ▼
 manuscript
```

The experiment agent is instructed to record:

- what was changed;
- which run produced the result;
- relevant measurements;
- observations needed for the paper;
- descriptions of generated plots.

That gives the writing agent a concrete evidence trail.

---

# 🛡️ 4. Anti-Fabrication Controls in Scientific Writing

LLMs are capable of producing extremely convincing scientific prose even when evidence is incomplete.

That is particularly dangerous in an autonomous research system.

The write-up prompts in this fork therefore explicitly prohibit inventing:

```text
results
metrics
figures
comparisons
experiments
statistical significance
unsupported interpretations
```

The manuscript is instructed to use:

- completed run outputs;
- `notes.txt`;
- verified generated figures;

as the source of truth for experimental claims.

If evidence is unavailable, omission is preferred over fabrication.

---

# 🖼️ 5. Stronger Figure Provenance

Scientific figures are treated as experimental artifacts rather than decorative content.

During manuscript generation, the writer is instructed to:

- use exact generated filenames;
- include only figures that actually exist;
- place them in scientifically appropriate sections;
- provide meaningful captions;
- assign unique LaTeX labels;
- reference them naturally in the manuscript;
- avoid inventing missing figures.

`notes.txt` can also record what a plot represents and which manuscript section it belongs to.

The intended relationship becomes:

```text
plot.py
   │
   ▼
actual figure
   │
   ▼
notes.txt description
   │
   ▼
scientifically appropriate section
```

---

# 📚 6. OpenAlex Literature Search

The literature-search layer supports both:

```text
OpenAlex
Semantic Scholar
```

The backend can be selected through:

```bash
--engine openalex
```

For example:

```bash
python launch_scientist.py \
    --experiment seir \
    --model gpt-5.6-sol \
    --engine openalex
```

OpenAlex is particularly useful for avoiding dependence on a single literature API and provides another route for automated citation discovery.

---

# 📖 7. Citation Discovery Happens Against the Draft

Rather than simply asking the model to populate a bibliography from memory, the citation stage examines the existing manuscript.

The process is approximately:

```text
existing manuscript
        │
        ▼
identify unsupported / uncited claim
        │
        ▼
generate literature query
        │
        ▼
search OpenAlex / Semantic Scholar
        │
        ▼
evaluate retrieved papers
        │
        ▼
select relevant paper
        │
        ▼
insert BibTeX
        │
        ▼
integrate citation into manuscript
```

The citation agent is instructed not to cite papers that were not recovered through the configured literature API.

It also checks for references already present in the bibliography to reduce duplicates.

---

# 🧾 8. Bibliography Integrity

The write-up pipeline performs additional citation consistency checks.

The manuscript and bibliography should agree on citation keys.

The system can detect situations such as:

```text
\cite{somePaper}
```

when `somePaper` does not exist in the bibliography.

The correction stage can then either:

- map the citation to an existing bibliography key; or
- remove the unsupported citation.

This reduces one of the most common failure modes in automatically generated scientific papers: plausible-looking but nonexistent references.

---

# ✍️ 9. Two-Stage Scientific Writing

The manuscript workflow separates initial scientific writing from later citation completion and refinement.

The first pass focuses on constructing the scientific argument from experimental evidence.

The citation stage then finds literature needed to support and contextualize that argument.

After citation discovery, the manuscript can undergo another quality pass.

Conceptually:

```text
EXPERIMENTS
     │
     ▼
INITIAL SCIENTIFIC DRAFT
     │
     ▼
CITATION DISCOVERY
     │
     ▼
RELATED LITERATURE
     │
     ▼
FINAL REFINEMENT
     │
     ▼
PDF
```

This separation reduces the temptation for the initial writing model to fabricate literature simply because a citation would make a paragraph sound more complete.

---

# 🧹 10. Quality-Triggered Manuscript Refinement

After the manuscript exists and citations have been added, sections can be checked again for structural or scientific issues.

Typical sections include:

```text
Abstract
Related Work
Introduction
Background
Method
Experimental Setup
Results
Conclusion
```

The refinement stage is intended to correct genuine problems rather than blindly rewrite the entire manuscript.

This helps preserve already-correct scientific content while still allowing late-stage problems to be repaired.

---

# 🧑‍⚖️ 11. More Defensive Automated Peer Review

The original AI Scientist includes automated peer review.

This fork strengthens the failure handling around that process.

Multiple reviewer responses may be generated and parsed into structured review objects.

Malformed model responses are filtered rather than automatically assumed to be valid.

Most importantly:

> **If every ensemble reviewer fails structured parsing, the pipeline now fails explicitly.**

Instead of eventually producing an unrelated `IndexError` or invalid meta-review, the system reports that all ensemble reviews failed JSON parsing.

---

# 📐 12. Safer Review Score Aggregation

Review ensembles can contain missing or malformed numerical scores.

The aggregation layer therefore needs to distinguish:

```text
valid scores
```

from:

```text
missing / unparsable scores
```

rather than blindly computing statistics over empty arrays.

This avoids situations where:

```python
np.mean([])
```

produces `NaN` and the result later fails during integer conversion or contaminates the meta-review.

---

# 🔄 13. Review Reflection Fixes

The review system supports multiple rounds of reflection.

A bug in the reflection workflow could leave placeholders such as:

```text
{current_round}
{num_reflections}
```

unformatted in the actual prompt.

This fork corrects the reflection prompt handling so that the reviewer receives the real reflection state rather than literal template placeholders.

---

# 🧠 14. Updated Model Support

The model layer has been expanded for newer LLM families and reasoning models.

Depending on configuration, the pipeline supports models/providers including:

- OpenAI
- Anthropic
- Google Gemini
- DeepSeek
- Amazon Bedrock
- Vertex AI
- OpenRouter-compatible endpoints

Newer OpenAI model configurations can therefore be used for different parts of the scientific workflow.

For example:

```bash
--model gpt-5.6-sol
```

The model abstraction handles differences between conventional chat models and reasoning-oriented API behavior.

---

# 🧩 15. Cleaner Launcher Behavior

The launcher has been hardened so importing it as a Python module does not accidentally execute the research pipeline.

The orchestration belongs behind an explicit program entry point:

```python
if __name__ == "__main__":
    ...
```

rather than allowing processing logic to remain at module scope.

This sounds small, but it matters for:

- testing;
- importing launcher functionality;
- notebooks;
- other Python tooling;
- future integration into larger systems.

---

# 💸 16. Better Control Over Expensive Research Runs

Autonomous research can consume substantial:

- API tokens;
- compute time;
- literature API requests;
- experiment runtime.

Several changes in this fork indirectly improve cost control:

```text
bounded experiment runs
bounded repair attempts
explicit completion
failure detection
citation termination
review failure guards
stage separation
```

Because stages are more clearly separated, completed artifacts can also be inspected without treating every failure as a reason to repeat the entire scientific workflow.

---

# 🧬 Research Examples

## ✈️ Airfoil Self-Noise

### Can an autonomous scientist discover better representations for aerodynamic noise prediction?

The Airfoil Self-Noise workflow studies a tabular scientific regression problem based on aerodynamic measurements.

The research environment evaluates models using metrics such as:

```text
RMSE
MAE
R²
```

Baseline models provide a quantitative reference before autonomous modifications are evaluated.

One generated research direction explored a **smooth angle basis**, using nonlinear representations of angle of attack together with regression interactions.

This experiment is useful for evaluating whether the autonomous pipeline can:

1. inspect an existing scientific ML problem;
2. formulate a concrete hypothesis;
3. modify executable experiment code;
4. run the experiment;
5. compare the result against a baseline;
6. report unsuccessful as well as successful changes;
7. turn the evidence into a scientific manuscript.

---

## 🦠 Budget-Constrained SEIR Intervention Timing

### When epidemic intervention resources are finite, when should they be deployed?

This experiment studies a time-dependent SEIR epidemic model.

Transmission is modified using an intervention control:

```text
β(t) = β₀ (1 - u(t))
```

Candidate interventions can vary in:

```text
timing
intensity
duration
number of pulses
pulse separation
```

while satisfying a common intervention-budget constraint.

This enables fairer comparisons between intervention schedules.

Two objectives are considered separately:

```text
                    FIXED BUDGET
                         │
              ┌──────────┴──────────┐
              │                     │
              ▼                     ▼
       MINIMIZE PEAK         MINIMIZE CUMULATIVE
         INFECTIONS              INFECTIONS
```

The generated experiments found an important distinction:

> finite optimized interventions could substantially flatten and delay the epidemic peak while producing much smaller changes in eventual cumulative infections.

The experiment therefore illustrates why intervention objectives should not automatically be treated as interchangeable.

---

# 🏗️ Repository Architecture

```text
.
├── ai_scientist/
│   │
│   ├── generate_ideas.py
│   │      Idea generation, novelty search,
│   │      literature search
│   │
│   ├── perform_experiments.py
│   │      Code modification, experiment execution,
│   │      retries and failure handling
│   │
│   ├── perform_writeup.py
│   │      Scientific writing, citation discovery,
│   │      manuscript validation and LaTeX generation
│   │
│   ├── perform_review.py
│   │      Automated peer review, reflection,
│   │      ensembles and structured scoring
│   │
│   └── llm.py
│          LLM/provider abstraction
│
├── templates/
│   ├── seir/
│   ├── ...
│
├── example_papers/
│
├── launch_scientist.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

# ⚡ Quick Start

## Clone

```bash
git clone https://github.com/DeepuLIN/ai-scientist-research-pipeline.git
cd ai-scientist-research-pipeline
```

## Create an environment with `uv`

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

---

# 🔑 API Configuration

For OpenAI:

```bash
export OPENAI_API_KEY="your-api-key"
```

Configure equivalent credentials for any other model provider you intend to use.

**Never commit API credentials to the repository.**

---

# ▶️ Running the Pipeline

See all available options:

```bash
python launch_scientist.py --help
```

Run an experiment:

```bash
python launch_scientist.py \
    --experiment seir \
    --model gpt-5.6-sol \
    --engine openalex
```

Reuse existing ideas:

```bash
python launch_scientist.py \
    --experiment seir \
    --model gpt-5.6-sol \
    --skip-idea-generation \
    --engine openalex
```

Reuse both existing ideas and existing novelty decisions:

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

# 🧪 Validate a Template Before Autonomous Execution

Before giving an experiment to the autonomous scientist, verify its baseline manually.

For example:

```bash
cd templates/seir
python experiment.py --out_dir=run_0
```

This separates:

```text
broken research template
```

from:

```text
autonomous agent produced a broken modification
```

which makes debugging substantially easier.

---

# 📦 Research Artifacts

A completed run can produce:

```text
results/<experiment>/<idea>/
│
├── run_1/
├── run_2/
├── run_3/
│
├── run_1.py
├── run_2.py
├── run_3.py
│
├── notes.txt
│
├── figures / plots
│
├── latex/
│   └── template.tex
│
├── <paper>.pdf
│
└── review.txt
```

The intended provenance chain is:

```text
Scientific claim
       │
       ▼
Manuscript result
       │
       ▼
notes.txt
       │
       ▼
final_info.json / experiment artifact
       │
       ▼
run_N.py
```

That traceability is one of the central goals of this fork.

---

# 🧩 Adding New Research Domains

The system remains template-driven.

A new research problem can be introduced through a structure such as:

```text
templates/my_experiment/
│
├── experiment.py
├── plot.py
├── ideas.json
├── seed_ideas.json
├── notes.txt
└── latex/
    └── template.tex
```

The orchestration layer can then operate on the new experimental environment without needing to be rewritten for every scientific domain.

---

# 🎯 Design Philosophy

### Evidence before prose

A beautifully written result without experimental support is still wrong.

### Failures are data

A failed experiment should be visible, recoverable, and excluded from scientific claims.

### Negative results are valid results

The agent is not required to outperform the baseline.

### Literature should be retrieved, not remembered

Citation discovery should use an actual scholarly search backend rather than rely exclusively on model memory.

### Internal pipeline state is not science

Run IDs, filenames, and orchestration artifacts should not accidentally become scientific terminology.

### Omission beats fabrication

If a figure, metric, experiment, comparison, or citation cannot be verified, leaving it out is preferable to inventing it.

---

# ⚠️ Limitations

This repository does **not** make autonomous scientific research trustworthy by default.

LLMs can still introduce:

- methodological errors;
- incorrect code;
- weak experimental designs;
- statistical mistakes;
- incomplete literature reviews;
- incorrect interpretations;
- unsupported assumptions;
- misleading conclusions.

Automated peer review is also not equivalent to expert human peer review.

The additional safeguards in this fork are intended to make failures more visible and reduce silent propagation of invalid information — **not to claim that the scientific process has been solved**.

---

# 🌱 Relationship to The AI Scientist

This project builds directly upon:

**The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery**

by Chris Lu, Cong Lu, Robert Tjarko Lange, Jakob Foerster, Jeff Clune, and David Ha.

The original project from **Sakana AI** introduced the core architecture for:

- automated idea generation;
- novelty assessment;
- autonomous experiment modification;
- experiment execution;
- manuscript generation;
- automated scientific review.

Those contributions form the foundation of this repository.

This fork focuses on extending that architecture with additional work around:

```text
experiment failure handling
bounded autonomous execution
result provenance
evidence-grounded manuscript generation
figure validation
citation integrity
OpenAlex literature search
review parsing robustness
review aggregation safeguards
reflection handling
modern model support
launcher safety
additional research templates
```

The intention is to explore how the original autonomous-scientist concept can be made more robust for practical experimental workflows.

---

# 🙏 Acknowledgements

Full credit for the original AI Scientist concept, architecture, and implementation belongs to the original authors and Sakana AI.

This repository would not exist without their work.

The upstream project remains the conceptual and technical foundation on which the modifications in this fork were developed.

---

# 📜 License

This repository retains the applicable license and attribution from the upstream AI Scientist project.

See [`LICENSE`](LICENSE) for the complete terms.

The modifications in this repository do not remove or supersede upstream copyright notices, attribution, or licensing requirements.

---

# 📖 Cite The AI Scientist

If you use the underlying AI Scientist methodology, please cite the original work:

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

<p align="center">
  <b>💡 Idea → 🧪 Experiment → 📊 Evidence → 📚 Literature → 📄 Paper → 🧑‍⚖️ Review</b>
</p>

<p align="center">
  <i>Exploring autonomous science while keeping experimental evidence in the loop.</i>
</p>