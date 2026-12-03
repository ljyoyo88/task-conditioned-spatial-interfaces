import numpy as np
import pytest

from real_bc.fresh_head import fresh_head_request
from real_bc.deploy_bc import limit_command
from real_bc.tests.test_temporal_ensemble import ChunkPolicy, run_mock


def test_head_zero_and_previous_final_command_define_smoothing():
    previous = np.array([0.01] * 6 + [0.06])
    chunk = np.array([[0.11] * 6 + [0.07], [-2.0] * 6 + [0.0]])
    request = fresh_head_request(chunk, previous)
    np.testing.assert_allclose(request, [0.06] * 6 + [0.065])
    command = limit_command(request, previous)
    np.testing.assert_allclose(command, request)
    # A floor-corrected last command must be the next filter's reference.
    corrected = command.copy()
    corrected[2] += 0.01
    np.testing.assert_allclose(fresh_head_request(chunk, corrected), (chunk[0] + corrected) / 2)


def test_smoothing_cannot_hide_raw_jump():
    chunk = np.zeros((15, 7))
    chunk[0, 1] = 0.251
    with pytest.raises(ValueError, match="raw_joint_jump"):
        fresh_head_request(chunk, np.zeros(7), 0.25)


def test_original_step_limits_still_apply_after_smoothing():
    chunk = np.full((15, 7), 0.2)
    request = fresh_head_request(chunk, np.zeros(7))
    np.testing.assert_allclose(limit_command(request, np.zeros(7)), [0.05] * 6 + [0.005])


@pytest.mark.parametrize("chunk", [[], np.zeros((7,)), np.zeros((15, 6)), np.full((15, 7), np.nan)])
def test_reject_malformed_or_nonfinite_chunks(chunk):
    with pytest.raises(ValueError):
        fresh_head_request(chunk, np.zeros(7))


@pytest.mark.parametrize("arm", ["S", "SG"])
def test_deployment_queries_every_step_logs_and_sends_filtered_head(tmp_path, arm):
    block = np.zeros((15, 7))
    block[0, 0] = 0.1
    block[0, 6] = 0.004
    block[1:, :6] = -2  # unused heads must never direct the arm
    policy = ChunkPolicy([block], arm=arm)
    row, robot, safety, records = run_mock(
        tmp_path, policy, steps=8, temporal_ensemble=False, fresh_head_smoothing=True)
    assert row["commands"] == 8 and len(policy.queries) == 8
    assert row["action_filter"] == "fresh_head_ema_0p5" and row["smoothing_alpha"] == 0.5
    assert row["prediction_interval_steps"] == 1 and not row["temporal_ensemble"]
    controls = [r for r in records if r["phase"] == "control"]
    predictions = [r for r in records if r["phase"] == "prediction"]
    for p, c in zip(predictions, controls):
        expected = (block[0] + np.array(c["previous_command"])) / 2
        np.testing.assert_allclose(c["smoothed_command"], expected)
        np.testing.assert_allclose(c["command"], expected)
        np.testing.assert_allclose(p["raw_chunk"], block)
        assert c["ensemble_command"] is None
    assert safety.shutdowns == 1


def test_deployment_aborts_before_send_when_smoothing_would_hide_jump(tmp_path):
    block = np.zeros((15, 7))
    block[0, 0] = 0.3
    row, robot, safety, records = run_mock(
        tmp_path, ChunkPolicy([block]), temporal_ensemble=False, fresh_head_smoothing=True)
    assert row["commands"] == 0 and row["outcome"] == "aborted"
    assert "fresh_head_raw_joint_jump_over_0.25_rad" in row["stop_reason"]
    assert safety.shutdowns == 1
    assert any(r["phase"] == "prediction" and r["raw_command"][0] == 0.3 for r in records)


def test_conflicting_cli_modes_rejected_before_policy_or_hardware(tmp_path, monkeypatch):
    from real_bc import deploy_bc
    monkeypatch.setattr(deploy_bc, "Policy", lambda *a, **kw: pytest.fail("policy constructed"))
    with pytest.raises(SystemExit) as exc:
        deploy_bc.main(["--checkpoint", "unused", "--out", str(tmp_path / "trial"),
                        "--condition", "none", "--placement", "test",
                        "--perception", "unused", "--fresh-head-smoothing"])
    assert exc.value.code == 2 and not (tmp_path / "trial").exists()
