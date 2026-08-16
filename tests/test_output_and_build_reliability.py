import importlib
import importlib.util
import json
import subprocess
import sys
import types
from types import SimpleNamespace

import pytest

from ai_scientist import perform_experiments as experiments


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def valid_nested_results():
    return {
        "model": {
            "means": {"rmse": 1.0, "mae": 0.5, "r2": 0.75},
            "stds": {"rmse": 0.1, "mae": 0.1, "r2": 0.0},
        }
    }


def protocol():
    return {
        "baseline_run_number": 0,
        "baseline_required": True,
        "development_run_numbers": [1, 2, 3, 4],
        "final_run_number": 5,
        "final_evaluation_required": True,
        "final_metadata_filename": "experiment_metadata.json",
        "final_state_filename": "FINAL_EVALUATION_STATE.json",
        "required_metrics": ["rmse", "mae", "r2"],
        "expected_figure_filenames": ["final_test_model_comparison.png"],
    }


def write_protocol_run(root, run_number, phase="development", mismatch=False):
    run_name = f"run_{run_number}"
    run_dir = root / run_name
    run_dir.mkdir()
    write_json(run_dir / "final_info.json", valid_nested_results())
    write_json(
        run_dir / "experiment_metadata.json",
        {
            "phase": phase,
            "run_name": run_name,
            "final_evaluation": phase == "final_test",
            "test_labels_accessed": phase == "final_test",
        },
    )
    predictions = [1.0] if mismatch else [1.0, 2.0]
    write_json(
        run_dir / "evaluation_data.json",
        {
            "evaluation_split": "final_test" if phase == "final_test" else "validation",
            "y_true": [1.0, 2.0],
            "predictions": {"model": predictions},
            "primary_model": "model",
            "angle_of_attack": [0.0, 1.0],
            "frequency": [100.0, 200.0],
        },
    )
    return run_dir


def test_valid_legacy_scalar_schema():
    value = {"loss": {"means": 1.0, "stds": 0.2}}
    assert experiments.validate_final_info(value) is value


def test_valid_airfoil_nested_schema():
    value = valid_nested_results()
    assert experiments.validate_final_info(
        value, required_metrics={"rmse", "mae", "r2"}
    ) is value


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_json_constants_rejected(tmp_path, constant):
    path = tmp_path / "value.json"
    path.write_text('{"metric": ' + constant + "}", encoding="utf-8")
    with pytest.raises(experiments.OutputValidationError, match="not allowed"):
        experiments.load_json_strict(path)


def test_boolean_missing_and_empty_means_rejected():
    invalid_values = [
        {"metric": {"means": True}},
        {"metric": {}},
        {"model": {"means": {}}},
    ]
    for value in invalid_values:
        with pytest.raises(experiments.OutputValidationError):
            experiments.validate_final_info(value)


def test_negative_standard_deviation_rejected():
    with pytest.raises(experiments.OutputValidationError, match="negative"):
        experiments.validate_final_info(
            {"metric": {"means": 1.0, "stds": -0.1}}
        )


def test_airfoil_required_metrics_rejected():
    with pytest.raises(experiments.OutputValidationError, match="required metrics"):
        experiments.validate_final_info(
            {"model": {"means": {"rmse": 1.0, "mae": 0.5}}},
            required_metrics={"rmse", "mae", "r2"},
        )


def test_invalid_json_preserved_as_failed_evidence(tmp_path, monkeypatch):
    (tmp_path / "experiment.py").write_text("# synthetic\n", encoding="utf-8")
    preservation_calls = []
    real_preserve_failed_run = experiments.preserve_failed_run

    def counted_preservation(*args, **kwargs):
        preservation_calls.append((args, kwargs))
        return real_preserve_failed_run(*args, **kwargs)

    def fake_run(*args, **kwargs):
        run_dir = tmp_path / "run_1"
        run_dir.mkdir()
        (run_dir / "final_info.json").write_text(
            '{"metric":{"means":NaN}}', encoding="utf-8"
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(experiments.subprocess, "run", fake_run)
    monkeypatch.setattr(experiments, "preserve_failed_run", counted_preservation)
    return_code, message = experiments.run_experiment(tmp_path, 1)
    failure = tmp_path / "failed_run_1_attempt_001"
    assert return_code == 1
    assert "invalid final_info" in message
    assert (failure / "run_1" / "final_info.json").is_file()
    assert (failure / "run_1.py").is_file()
    assert len(preservation_calls) == 1


def test_prediction_length_mismatch_has_no_array_values(tmp_path):
    run_dir = write_protocol_run(tmp_path, 1, mismatch=True)
    with pytest.raises(experiments.OutputValidationError) as error:
        experiments.validate_protocol_run_outputs(
            run_dir, protocol(), "development", "run_1"
        )
    message = str(error.value)
    assert "match y_true length" in message
    assert "[1.0" not in message


def test_development_final_phase_mismatch_rejected(tmp_path):
    run_dir = write_protocol_run(tmp_path, 1, phase="final_test")
    with pytest.raises(experiments.OutputValidationError, match="phase"):
        experiments.validate_protocol_run_outputs(
            run_dir, protocol(), "development", "run_1"
        )


def test_plotting_nonzero_and_timeout_return_failure(tmp_path, monkeypatch):
    (tmp_path / "plot.py").write_text("# synthetic\n", encoding="utf-8")
    monkeypatch.setattr(
        experiments.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=2, stdout="out", stderr="err"),
    )
    assert experiments.run_plotting(tmp_path)[0] == 2

    def timeout(*args, **kwargs):
        raise experiments.TimeoutExpired(cmd="plot", timeout=1)

    monkeypatch.setattr(experiments.subprocess, "run", timeout)
    assert experiments.run_plotting(tmp_path, timeout=1)[0] == 1


class EditingCoder:
    def __init__(self, experiment_path, complete_after_first=False):
        self.experiment_path = experiment_path
        self.calls = 0
        self.complete_after_first = complete_after_first

    def run(self, prompt):
        self.calls += 1
        if self.complete_after_first and self.calls == 2:
            return "ALL_COMPLETED"
        if "plot.py" not in prompt:
            with open(self.experiment_path, "a", encoding="utf-8") as file:
                file.write(f"# edit {self.calls}\n")
        return "edited"


def test_exhausted_legacy_plot_repairs_return_false(tmp_path, monkeypatch):
    experiment_path = tmp_path / "experiment.py"
    experiment_path.write_text("# start\n", encoding="utf-8")
    (tmp_path / "plot.py").write_text("# plot\n", encoding="utf-8")
    monkeypatch.setattr(experiments, "run_experiment", lambda *a, **k: (0, "next"))
    monkeypatch.setattr(experiments, "run_plotting", lambda *a, **k: (1, "bad"))
    result = experiments.perform_experiments(
        {"Title": "t", "Experiment": "e"},
        tmp_path,
        EditingCoder(experiment_path),
        {},
    )
    assert result is False


def test_protocol_plot_failure_does_not_retry_final(tmp_path, monkeypatch):
    experiment_path = tmp_path / "experiment.py"
    experiment_path.write_text("# start\n", encoding="utf-8")
    (tmp_path / "plot.py").write_text("# plot\n", encoding="utf-8")
    write_json(tmp_path / "experiment_protocol.json", protocol())
    run_numbers = []

    def fake_experiment(folder, run_number, **kwargs):
        run_numbers.append(run_number)
        return 0, "next"

    monkeypatch.setattr(experiments, "run_experiment", fake_experiment)
    monkeypatch.setattr(experiments, "validate_final_postconditions", lambda *a: True)
    monkeypatch.setattr(experiments, "run_plotting", lambda *a, **k: (1, "bad"))
    result = experiments.perform_experiments(
        {"Title": "t", "Experiment": "e"},
        tmp_path,
        EditingCoder(experiment_path, complete_after_first=True),
        {},
    )
    assert result is False
    assert run_numbers == [1, 5]


def test_stale_png_alone_not_accepted(tmp_path, monkeypatch):
    (tmp_path / "plot.py").write_text("# plot\n", encoding="utf-8")
    write_protocol_run(tmp_path, 5, phase="final_test")
    stale = tmp_path / "final_test_model_comparison.png"
    stale.write_bytes(b"old")
    monkeypatch.setattr(
        experiments.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    code, message = experiments.run_plotting(
        tmp_path, protocol=protocol()
    )
    assert code == 1
    assert "did not create or refresh" in message


def load_writeup_module(monkeypatch):
    ideas = types.ModuleType("ai_scientist.generate_ideas")
    ideas.search_for_papers = lambda *a, **k: []
    llm = types.ModuleType("ai_scientist.llm")
    llm.get_response_from_llm = lambda *a, **k: ("", [])
    llm.extract_json_between_markers = lambda value: None
    llm.create_client = lambda value: (None, value)
    llm.AVAILABLE_LLMS = ["mock"]
    monkeypatch.setitem(sys.modules, "ai_scientist.generate_ideas", ideas)
    monkeypatch.setitem(sys.modules, "ai_scientist.llm", llm)
    sys.modules.pop("ai_scientist.perform_writeup", None)
    return importlib.import_module("ai_scientist.perform_writeup")


def test_latex_command_failure_and_timeout_propagate(tmp_path, monkeypatch):
    writeup = load_writeup_module(monkeypatch)
    latex = tmp_path / "latex"
    latex.mkdir()
    monkeypatch.setattr(
        writeup.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout="bad", stderr="err"),
    )
    with pytest.raises(writeup.LatexBuildError, match="return code 1"):
        writeup.compile_latex(latex, tmp_path / "paper.pdf")

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="pdflatex", timeout=1)

    monkeypatch.setattr(writeup.subprocess, "run", timeout)
    with pytest.raises(writeup.LatexBuildError, match="timed out"):
        writeup.compile_latex(latex, tmp_path / "paper.pdf", timeout=1)


def test_stale_pdf_rejected_and_successful_pdf_moved(tmp_path, monkeypatch):
    writeup = load_writeup_module(monkeypatch)
    latex = tmp_path / "latex"
    latex.mkdir()
    source_pdf = latex / "template.pdf"
    source_pdf.write_bytes(b"x" * 12_000)
    success = SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(writeup.subprocess, "run", lambda *a, **k: success)
    with pytest.raises(writeup.LatexBuildError, match="did not create"):
        writeup.compile_latex(latex, tmp_path / "stale.pdf")
    preserved = list(latex.glob("template.stale-*.pdf"))
    assert len(preserved) == 1
    assert preserved[0].read_bytes() == b"x" * 12_000

    calls = 0

    def successful_build(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            source_pdf.write_bytes(b"%PDF" + b"x" * 12_000)
        return success

    monkeypatch.setattr(writeup.subprocess, "run", successful_build)
    destination = tmp_path / "current.pdf"
    assert writeup.compile_latex(latex, destination) is True
    assert destination.stat().st_size > 10_000
    assert not source_pdf.exists()


def test_existing_target_pdf_is_never_reused(tmp_path, monkeypatch):
    writeup = load_writeup_module(monkeypatch)
    latex = tmp_path / "latex"
    latex.mkdir()
    destination = tmp_path / "paper.pdf"
    destination.write_bytes(b"old target")
    monkeypatch.setattr(
        writeup.subprocess,
        "run",
        lambda *a, **k: pytest.fail("compiler was invoked"),
    )
    with pytest.raises(writeup.LatexBuildError, match="Refusing to overwrite"):
        writeup.compile_latex(latex, destination)
    assert destination.read_bytes() == b"old target"


def test_review_not_started_after_writeup_failure(tmp_path, monkeypatch):
    writeup = load_writeup_module(monkeypatch)
    openai = types.ModuleType("openai")
    torch = types.ModuleType("torch")
    torch.cuda = SimpleNamespace(device_count=lambda: 0)
    monkeypatch.setitem(sys.modules, "openai", openai)
    monkeypatch.setitem(sys.modules, "torch", torch)
    aider = types.ModuleType("aider")
    coders = types.ModuleType("aider.coders")
    io = types.ModuleType("aider.io")
    models = types.ModuleType("aider.models")

    class Placeholder:
        def __init__(self, *args, **kwargs):
            pass

        @classmethod
        def create(cls, **kwargs):
            return cls()

    coders.Coder = io.InputOutput = models.Model = Placeholder
    for name, module in (
        ("aider", aider), ("aider.coders", coders),
        ("aider.io", io), ("aider.models", models),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    ideas = sys.modules["ai_scientist.generate_ideas"]
    ideas.generate_ideas = lambda *a, **k: []
    ideas.check_idea_novelty = lambda value, **k: value
    llm = sys.modules["ai_scientist.llm"]
    review = types.ModuleType("ai_scientist.perform_review")
    review.perform_review = lambda *a, **k: pytest.fail("review started")
    review.load_paper = lambda *a, **k: "paper"
    review.perform_improvement = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "ai_scientist.perform_review", review)
    spec = importlib.util.spec_from_file_location(
        "isolated_launcher", "launch_scientist.py"
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

    base = tmp_path / "base"
    (base / "run_0").mkdir(parents=True)
    (base / "experiment.py").write_text("# experiment\n")
    (base / "plot.py").write_text("# plot\n")
    write_json(base / "run_0" / "final_info.json", {"loss": {"means": 1.0}})
    monkeypatch.setattr(launcher, "perform_experiments", lambda *a, **k: True)
    monkeypatch.setattr(launcher, "perform_writeup", lambda *a, **k: False)
    result = launcher.do_idea(
        base,
        tmp_path / "results",
        {"Name": "idea", "Title": "title", "Experiment": "experiment"},
        "mock",
        None,
        "mock",
        "latex",
        False,
        SimpleNamespace(engine="openalex"),
    )
    assert result is False
