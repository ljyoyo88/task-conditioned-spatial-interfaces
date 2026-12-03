"""Secondary outcomes remain independent of task success and survive interruption."""
import csv
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from real_bc import deploy_bc
from real_bc.eval_summary import summarize
from real_bc.io_utils import file_sha256, read_json, write_json
from real_bc.trial_metrics import annotate_trial, initial_metrics, initialization_failure_metrics
from real_bc.tests.synthetic import generate
from real_bc.tests.test_real_pipeline import FakeClock, MockRobot, TrackingSafety, checkpoint_fixture
from real_bc.tests.lab_scripts import requires_lab_scripts


def record(identity="1", condition="low", arm="SG", outcome="wrong_place", **extra):
    return {"trial_id": identity, "run_id": "test", "dry_run": False, "seed": 17, "placement": identity,
            "condition": condition, "arm": arm, "outcome": outcome, "status": "complete", **extra}


def test_crossing_success_and_placement_failure_are_separate(tmp_path):
    row = record()
    answers = iter(["invalid", "y", "placement"])
    path = tmp_path / "trial.json"
    annotate_trial(row, path, prompt=lambda _: next(answers))
    saved = read_json(path)
    assert saved["outcome"] == "wrong_place" and saved["obstacle_crossing_success"] is True
    assert saved["failure_stage"] == "placement" and saved["secondary_metrics_status"] == "complete"
    assert saved["secondary_metrics_source"] == "operator" and saved["secondary_metrics_recorded_at_unix_s"] > 0
    summary = summarize([saved])["tables"]["low"]["SG"]
    assert summary["successes"] == 0 and summary["obstacle_crossing_successes"] == 1
    assert summary["obstacle_crossing_rate"] == 1 and summary["failure_stages"] == {"placement": 1}


@pytest.mark.parametrize("exception", [EOFError, KeyboardInterrupt])
def test_each_answer_is_saved_even_if_next_prompt_interrupted(tmp_path, exception):
    path = tmp_path / "trial.json"
    calls = []
    def prompt(question):
        calls.append(question)
        if len(calls) == 1:
            return "y"
        assert read_json(path)["obstacle_crossing_success"] is True
        raise exception()
    annotate_trial(record(outcome="aborted"), path, prompt=prompt, emit=lambda _: None)
    saved = read_json(path)
    assert saved["obstacle_crossing_success"] is True and saved["failure_stage"] == "unknown"
    assert saved["secondary_metrics_status"] == "interrupted" and saved["outcome"] == "aborted"


def test_none_and_initialization_failure_are_explicit(tmp_path):
    questions = []
    def stage_only(question):
        questions.append(question)
        return "grasp"
    none = annotate_trial(record(condition="none", outcome="miss_grasp"), tmp_path / "none.json", prompt=stage_only)
    assert len(questions) == 1 and questions[0].startswith("Failure stage")
    assert none["obstacle_crossing_success"] is None and not none["obstacle_crossing_applicable"]
    assert none["failure_stage"] == "grasp"
    failed = annotate_trial(record(outcome="initialization_failed"), tmp_path / "init.json",
                            prompt=lambda _: pytest.fail("No observed crossing before initialization"))
    assert failed["obstacle_crossing_success"] is False and failed["failure_stage"] == "initialization"
    success = annotate_trial(record(outcome="success"), tmp_path / "success.json", prompt=lambda _: "y")
    assert success["failure_stage"] == "none" and success["obstacle_crossing_success"] is True


def test_unknown_and_legacy_annotations_do_not_bias_rates(tmp_path):
    rows = [record("1", obstacle_crossing_success=True, failure_stage="placement"),
            record("2", outcome="miss_grasp", obstacle_crossing_success=False, failure_stage="grasp"),
            record("3", outcome="success"),  # legacy success is not evidence for this distinct metric
            record("4", condition="none", outcome="success", **initial_metrics("none")),
            record("5", condition="high", arm="S", outcome="initialization_failed",
                   **initialization_failure_metrics("high")),
            record("6", condition="high", outcome="drop", obstacle_crossing_success=True,
                   failure_stage="transport"),
            record("7", condition="high", dry_run=True, obstacle_crossing_success=True)]
    result = summarize(rows)
    low = result["tables"]["low"]["SG"]
    assert low["obstacle_crossing_attempts"] == 3 and low["obstacle_crossing_unknown"] == 1
    assert low["obstacle_crossing_successes"] == low["obstacle_crossing_failures"] == 1
    assert low["obstacle_crossing_rate"] is None and low["obstacle_crossing_wilson95"] == [None, None]
    assert result["tables"]["none"]["SG"]["obstacle_crossing_not_applicable"] == 1
    pooled = result["tables"]["pooled"]["SG"]
    assert pooled["obstacle_crossing_attempts"] == 4 and pooled["obstacle_crossing_successes"] == 2
    assert result["by_seed"]["17"]["high"]["S"]["obstacle_crossing_rate"] == 0
    assert result["dry_runs_excluded"] == 1
    for row in rows:
        folder = tmp_path / row["trial_id"]
        folder.mkdir()
        write_json(folder / "trial.json", row)
    out = tmp_path / "summary"
    process = subprocess.run([sys.executable, "-m", "real_bc.eval_summary", "--root", str(tmp_path),
                              "--out", str(out)], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    with (out / "summary.csv").open() as stream:
        table = {(r["condition"], r["arm"]): r for r in csv.DictReader(stream)}
    assert table["low", "SG"]["obstacle_crossing_rate"] == ""
    assert table["low", "SG"]["obstacle_crossing_unknown"] == "1"
    with (out / "failure_stages.csv").open() as stream:
        stages = list(csv.DictReader(stream))
    assert any(r["condition"] == "low" and r["arm"] == "SG" and r["failure_stage"] == "placement"
               and r["attempts"] == "1" for r in stages)


@pytest.mark.parametrize("extra", [{"obstacle_crossing_success": "false"}, {"obstacle_crossing_success": 1},
                                  {"failure_stage": "typo"}, {"obstacle_crossing_applicable": False}])
def test_invalid_annotations_are_not_silently_counted(extra):
    with pytest.raises(ValueError):
        summarize([record(**extra)])


def test_standalone_annotation_cli_for_interrupted_record(tmp_path):
    path = tmp_path / "trial.json"
    write_json(path, record(**initial_metrics("low")))
    process = subprocess.run([sys.executable, "-m", "real_bc.trial_metrics", "--trial", str(path)],
                              input="y\nplacement\n", capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert read_json(path)["failure_stage"] == "placement"


@pytest.mark.parametrize("forced_abort", [False, True])
def test_live_cli_asks_after_shutdown_even_for_forced_abort(tmp_path, monkeypatch, forced_abort, assumed_gate_for_unrelated_test):
    # Actual CLI/run_trial/Policy with mock robot, perception and clock only.
    root, checkpoint = checkpoint_fixture(tmp_path)
    perception = read_json(root / "ep_0001_low/perception.json")
    perception["frames"] = {}
    interfaces, boxes = tmp_path / "interfaces.json", tmp_path / "boxes.json"
    write_json(interfaces, {})
    write_json(boxes, {})
    monkeypatch.setattr(deploy_bc, "CommandBackend", lambda _: nullcontext(None))
    monkeypatch.setattr(deploy_bc, "initialize_scene", lambda *args, **kwargs: perception)
    robot, safety, clock = MockRobot(np.zeros(7)), TrackingSafety(), FakeClock()
    monkeypatch.setattr(deploy_bc, "load_live_robot", lambda _: (robot, safety))
    original = deploy_bc.run_trial
    def run(*args, **kwargs):
        kwargs.update(steps=2, clock=clock, sleep=clock.sleep)
        if forced_abort:
            kwargs["abort"] = lambda: len(robot.sent) >= 2  # startup ramp plus one policy command
        return original(*args, **kwargs)
    monkeypatch.setattr(deploy_bc, "run_trial", run)
    answers = iter(["y", *([] if forced_abort else ["wrong_place"]), "y", "placement", "mock annotation"])
    questions = []
    def prompt(question):
        questions.append(question)
        if not question.startswith("Confirm scene"):
            assert safety.shutdowns == 1
        return next(answers)
    monkeypatch.setattr("builtins.input", prompt)
    out = tmp_path / "trial"
    deploy_bc.main(["--perception-gate", str(assumed_gate_for_unrelated_test), "--checkpoint", str(checkpoint), "--out", str(out), "--condition", "low",
                    "--placement", "test", "--go", "--interfaces", str(interfaces), "--boxes", str(boxes),
                    "--target-mesh", "mock", "--obstacle-mesh", "mock"])
    row = read_json(out / "trial.json")
    assert row["outcome"] == ("aborted" if forced_abort else "wrong_place")
    assert row["obstacle_crossing_success"] is True and row["failure_stage"] == "placement"
    assert row["notes"] == "mock annotation" and row["secondary_metrics_status"] == "complete"
    assert any(q.startswith("Obstacle crossing") for q in questions)


@requires_lab_scripts
def test_supplied_follower_converter_matches_documented_six_frame_boundary(tmp_path):
    source = generate(tmp_path / "original", frames=32)
    write_json(source / "camera_info.json", {"synthetic": True})
    path = source / "ep_0000_none/lowdim.npz"
    with np.load(path) as f:
        arrays = dict(f)
    t = np.arange(32) * .1
    t[4:] += .07  # unequal spacing: interpolate by timestamps, not row number
    truth = np.stack([.1 * t + .02 * j for j in range(6)] + [.025 + .001 * t], axis=1)
    raw = truth.copy()
    raw[3:9, 0] = raw[2, 0]  # six repeat frames, repair this channel
    raw[3:10, 1] = raw[2, 1]  # seven, preserve as a hold
    raw[-4:, 2] = raw[-5, 2]  # short but no right endpoint, preserve
    raw[3:9, 6] = raw[2, 6]  # gripper is also processed independently
    arrays.update(state=raw, t=t)
    np.savez(path, **arrays)
    before = file_sha256(path)
    script = Path(__file__).parents[1] / "reference_lab/make_follower_targets.py"
    target = tmp_path / "follower"
    process = subprocess.run([sys.executable, str(script), str(source), str(target)], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    with np.load(target / "ep_0000_none/lowdim.npz") as f:
        np.testing.assert_array_equal(f["state"], raw)
        np.testing.assert_array_equal(f["master_action"], arrays["action"])
        next_index = np.minimum(np.arange(32) + 1, 31)
        np.testing.assert_allclose(f["action"][:, [0, 6]], truth[next_index][:, [0, 6]], atol=1e-7)
        np.testing.assert_allclose(f["action"][:, [1, 2]], raw[next_index][:, [1, 2]], atol=1e-7)
    assert file_sha256(path) == before
    meta = read_json(target / "ep_0000_none/meta.json")
    assert "t+1" in meta["action"] and "interpolation" in meta["action"]
