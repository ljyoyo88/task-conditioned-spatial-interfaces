"""Temporal alignment, safeguards, and deployment smoothness on mock robots."""
import json

import numpy as np
import pytest

from real_bc import deploy_bc
from real_bc.io_utils import read_json, write_json
from real_bc.policy import Policy
from real_bc.temporal_ensemble import TemporalEnsembler, nonnegative_ensemble_m
from real_bc.tests.test_real_pipeline import FakeClock, FakePolicy, MockRobot, TrackingSafety


def chunk(values):
    return np.repeat(np.asarray(values, dtype=np.float64)[:, None], 7, axis=1)


@pytest.mark.parametrize("m", [0.0, 0.1, 2.0])
def test_alignment_oldest_weight_first_expiry_and_valid_zero(m):
    ensemble = TemporalEnsembler(3, m)
    blocks = [chunk([1, 0, 4]), chunk([10, 20, 40]), chunk([100, 200, 400]), chunk([1000, 2000, 4000])]
    expected_candidates = [[1], [0, 10], [4, 20, 100], [40, 200, 1000]]
    for step, (block, candidates) in enumerate(zip(blocks, expected_candidates)):
        result, details = ensemble.update(block)
        weights = np.exp(-m * np.arange(len(candidates)))
        weights /= weights.sum()
        np.testing.assert_allclose(result, np.full(7, np.dot(candidates, weights)))
        np.testing.assert_allclose(details["ensemble_weights"], weights)
        assert details["ensemble_source_steps"] == list(range(max(0, step - 2), step + 1))
    assert len(ensemble._chunks) == 3


def test_horizon_one_and_large_m_are_finite():
    ensemble = TemporalEnsembler(1)
    for step in range(3):
        result, details = ensemble.update(chunk([step]))
        np.testing.assert_array_equal(result, np.full(7, step))
        assert details == {"ensemble_source_steps": [step], "ensemble_weights": [1.0]}
    ensemble = TemporalEnsembler(3, 1e308)
    for step in range(3):
        result, _ = ensemble.update(chunk([step] * 3))
    np.testing.assert_array_equal(result, np.zeros(7))


class ChunkPolicy(FakePolicy):
    """Use the real Policy.act cache when disabled; known full chunks otherwise."""
    act = Policy.act

    def __init__(self, blocks, *, arm="SG"):
        super().__init__()
        self.blocks = [np.asarray(block, dtype=np.float64) for block in blocks]
        self.config.horizon = self.config.n_action_steps = len(self.blocks[0])
        self.config.arm = arm
        self.queries = []

    def begin_episode(self, perception, condition):
        super().begin_episode(perception, condition)
        self._chunk, self._cursor = None, 0
        self.queries = []

    def predict_chunk(self, state):
        block = self.blocks[min(len(self.queries), len(self.blocks) - 1)]
        self.queries.append(np.asarray(state).copy())
        return block.copy()


def run_mock(path, policy, *, steps=4, safety=None, **kwargs):
    robot, clock = MockRobot([0] * 7), FakeClock()
    safety = safety or TrackingSafety()
    row = deploy_bc.run_trial(policy, robot, safety,
                              {"qc": {"perception_failed": False, "obstacle_bumped": False}},
                              path, {"condition": "none"}, go=True, steps=steps, outcome="success",
                              clock=clock, sleep=clock.sleep, emit=lambda _: None, **kwargs)
    records = [json.loads(line) for line in (path / "control.jsonl").read_text().splitlines()]
    return row, robot, safety, records


@pytest.mark.parametrize("arm", ["S", "SG"])
def test_fixed_policy_ensemble_reduces_maximum_command_step(tmp_path, arm):
    block = np.repeat(np.array([-.04, .04, -.04, .04])[:, None], 7, axis=1)
    block[:, 6] /= 10  # gripper units are meters, not radians
    off, on = ChunkPolicy([block], arm=arm), ChunkPolicy([block], arm=arm)
    # Deliberately leave temporal_ensemble and ensemble_m unspecified in the on case.
    disabled = run_mock(tmp_path / "off", off, steps=16, temporal_ensemble=False)
    enabled = run_mock(tmp_path / "on", on, steps=16)
    assert len(off.queries) == 4 and len(on.queries) == 16
    off_delta = np.abs(np.diff(np.stack(disabled[1].sent), axis=0))
    on_delta = np.abs(np.diff(np.stack(enabled[1].sent), axis=0))
    assert np.all(on_delta.max(axis=0) <= off_delta.max(axis=0) + 1e-8)
    assert on_delta[:, :6].max() < off_delta[:, :6].max()
    for row, robot, safety, records in (disabled, enabled):
        assert row["outcome"] == "success" and row["commands"] == 16
        assert safety.shutdowns == safety.ramps == 1
        delta = np.abs(np.diff(np.stack(robot.sent), axis=0))
        assert delta[:, :6].max() <= .05000001 and delta[:, 6].max() <= .00500001
    row, _, _, records = enabled
    assert row["temporal_ensemble"] and row["ensemble_m"] == .1 and row["horizon"] == 4
    assert row["prediction_interval_steps"] == 1
    assert disabled[0]["prediction_interval_steps"] == 4
    predictions = [record for record in records if record["phase"] == "prediction"]
    controls = [record for record in records if record["phase"] == "control"]
    for step, (prediction, control) in enumerate(zip(predictions, controls)):
        np.testing.assert_array_equal(prediction["raw_chunk"], block)
        np.testing.assert_array_equal(prediction["raw_command"], block[0])
        np.testing.assert_array_equal(on.queries[step], prediction["state"])
        np.testing.assert_array_equal(prediction["ensemble_command"], control["ensemble_command"])
        np.testing.assert_allclose(control["command"], enabled[1].sent[step + 1])
    assert predictions[1]["raw_command"] != predictions[1]["ensemble_command"]
    write_json(tmp_path / "smoothness.json", {
        "simulation_only": True, "arm": arm, "temporal_ensemble": True, "ensemble_m": .1,
        "max_joint_step_rad_off": float(off_delta[:, :6].max()),
        "max_joint_step_rad_on": float(on_delta[:, :6].max()),
        "max_gripper_step_m_off": float(off_delta[:, 6].max()),
        "max_gripper_step_m_on": float(on_delta[:, 6].max()),
        "steps": 16, "horizon": 4, "queries_off": len(off.queries), "queries_on": len(on.queries)})


def test_safeguards_apply_after_ensemble_not_to_new_raw_prediction(tmp_path):
    policy = ChunkPolicy([chunk([0, 0]), chunk([.4, .4])])
    row, robot, _, records = run_mock(tmp_path, policy, steps=2)
    assert row["outcome"] == "success" and row["commands"] == 2
    prediction = [record for record in records if record["phase"] == "prediction"][-1]
    assert prediction["raw_command"][0] == .4 > row["abort_rad"]
    expected = .4 * np.exp(-.1) / (1 + np.exp(-.1))
    assert prediction["ensemble_command"][0] == pytest.approx(expected)
    assert robot.sent[-1][0] == pytest.approx(.05)  # same post-ensemble per-step clamp
    assert robot.sent[-1][6] == pytest.approx(.005)


def test_ensemble_aborts_even_when_latest_raw_prediction_is_close(tmp_path):
    policy = ChunkPolicy([chunk([.2, .6]), chunk([0, 0])])
    row, robot, safety, records = run_mock(tmp_path, policy, steps=2)
    assert row["commands"] == 1 and row["outcome"] == "aborted"
    assert "pre_clamp_joint_jump_over_0.25_rad" in row["stop_reason"]
    prediction = [record for record in records if record["phase"] == "prediction"][-1]
    assert prediction["raw_command"][0] == 0
    assert prediction["ensemble_command"][0] - prediction["previous_command"][0] > .25
    assert len(robot.sent) == 2 and safety.shutdowns == 1  # ramp plus the first control step


def test_abort_uses_previous_command_not_stale_feedback(tmp_path):
    class StaleSafety(TrackingSafety):
        def read_state(self, robot):
            return np.zeros(7)

    policy = ChunkPolicy([chunk([.05, .3]), chunk([.2, .2])])
    row, _, _, records = run_mock(tmp_path, policy, steps=2, safety=StaleSafety())
    assert row["outcome"] == "success" and row["commands"] == 2
    prediction = [record for record in records if record["phase"] == "prediction"][-1]
    assert prediction["state"][0] == 0 and prediction["previous_command"][0] == .05
    assert prediction["ensemble_command"][0] > .25
    assert prediction["ensemble_command"][0] - prediction["previous_command"][0] < .25


@pytest.mark.parametrize("bad_block", [np.full((3, 6), .01), np.array([[0] * 7, [float("nan")] * 7, [0] * 7])])
def test_malformed_or_nonfinite_future_predictions_abort_and_are_logged(tmp_path, bad_block):
    row, robot, safety, records = run_mock(tmp_path, ChunkPolicy([bad_block]))
    assert row["outcome"] == "aborted" and row["commands"] == 0
    assert len(robot.sent) == 1 and safety.shutdowns == 1
    prediction = next(record for record in records if record["phase"] == "prediction")
    assert prediction["ensemble_command"] is None
    if not np.isfinite(bad_block).all():
        assert prediction["raw_chunk"][1] == [None] * 7 and not prediction["raw_finite"]


def test_ensemble_history_does_not_cross_trials(tmp_path):
    policy = ChunkPolicy([chunk([0, .1, .2])])
    first = run_mock(tmp_path / "first", policy, steps=4)
    second = run_mock(tmp_path / "second", policy, steps=4)
    np.testing.assert_array_equal(first[1].sent, second[1].sent)
    prediction = next(record for record in second[3] if record["phase"] == "prediction")
    assert prediction["ensemble_source_steps"] == [0] and prediction["ensemble_weights"] == [1]


@pytest.mark.parametrize("value", [-.1, float("nan"), float("inf")])
def test_invalid_ensemble_m_rejected_before_policy_or_hardware(tmp_path, monkeypatch, value):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        nonnegative_ensemble_m(value)

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid parameters must fail before constructing the policy")

    monkeypatch.setattr(deploy_bc, "Policy", forbidden)
    with pytest.raises(SystemExit) as exc:
        deploy_bc.main(["--checkpoint", "unused.pt", "--out", str(tmp_path / "trial"),
                        "--condition", "none", "--placement", "test", "--perception", "unused.json",
                        "--ensemble-m", str(value)])
    assert exc.value.code == 2 and not (tmp_path / "trial").exists()
