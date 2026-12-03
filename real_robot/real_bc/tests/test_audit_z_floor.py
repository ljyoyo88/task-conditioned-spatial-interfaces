"""The demonstration audit uses the deployed guard, including diagnostic-only latches."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from real_bc import audit_z_floor, deploy_bc
from real_bc.io_utils import read_json
from real_bc.tests.test_real_pipeline import FakeClock, FakePolicy, MockRobot, TrackingSafety
from real_bc.tests.test_z_floor import LinearFK, floor_checkpoint
from real_bc.z_floor import ZFloorGuard


def trajectory():
    state = np.zeros((5, 7))
    state[:, 2] = [.04, .04, .02, .018, .019]  # z: 140,140,120,118,119 mm
    state[:, 6] = [.08, .069, .02, .02, .031]  # latch at 1, grasp at 2, release at 4
    return state


def episode():
    return SimpleNamespace(path=Path("ep_0001_none"), condition="none", state=trajectory(),
                           timestamps=np.arange(5)*.1, source_hashes={"lowdim.npz": "test"}, meta_missing=True)


def test_audit_invokes_actual_guard_and_records_early_latch_release_and_deficits(monkeypatch):
    assert audit_z_floor.ZFloorGuard is deploy_bc.ZFloorGuard is ZFloorGuard
    original = ZFloorGuard.observe
    calls = []
    def observed(self, state):
        calls.append(state.copy())
        return original(self, state)
    monkeypatch.setattr(ZFloorGuard, "observe", observed)
    row, frames = audit_z_floor.audit_episode(episode(), ZFloorGuard(100, LinearFK(), grasp_floor_enabled=True))
    assert len(calls) == 5
    np.testing.assert_array_equal(calls, trajectory())
    assert row["latches"][0]["latch_frame"] == 1 and row["latches"][0]["release_frame"] == 4
    assert row["latches"][0]["latch_z_mm"] == 140
    assert row["grasp_proxy_frame"] == 2 and row["grasp_proxy_z_mm"] == 120
    assert row["latches"][0]["latch_minus_grasp_z_mm"] == 20
    assert row["global"]["trigger_frames"] == 0
    assert row["grasp"] == {"trigger_frames": 2, "trigger_runs": 1, "max_deficit_mm": 17}
    assert not row["zero_trigger_pass"] and not row["alignment_pass"]
    assert frames[2]["floor_mm"] == 135 and frames[4]["floor_mm"] == 95


def test_default_disabled_grasp_keeps_diagnostics_and_does_not_change_commands():
    row, frames = audit_z_floor.audit_episode(episode(), ZFloorGuard(100, LinearFK()))
    assert row["zero_trigger_pass"] and row["effective"]["trigger_frames"] == 0
    assert row["grasp"]["trigger_frames"] == 2 and not row["alignment_pass"]
    assert all(frame["floor_mm"] == 95 for frame in frames)
    guard = ZFloorGuard(100, LinearFK())
    for q in trajectory()[:3]:
        guard.observe(q)
    command = trajectory()[2]
    corrected, diagnostic = guard.project(command, command)
    np.testing.assert_array_equal(corrected, command)
    assert not diagnostic["triggered"] and not diagnostic["grasp_floor_enabled"]
    assert diagnostic["grasp_floor_mm"] == 135 and diagnostic["grasp_floor_diagnostic_triggered"]
    assert diagnostic["grasp_floor_diagnostic_deficit_mm"] == 15


@pytest.mark.parametrize("enabled", [False, True])
def test_mock_deployment_distinguishes_enforcement_from_diagnostic_counts(tmp_path, enabled):
    start = np.array([0, 0, .04, 0, 0, 0, .08])
    closed = start.copy()
    closed[6] = .069
    requested = np.array([0, 0, .02, 0, 0, 0, .075])
    policy = FakePolicy(command=requested)
    policy.checkpoint.update(floor_checkpoint(100, LinearFK()), common_start_state=start.tolist())
    class Safety(TrackingSafety):
        reads = 0
        def read_state(self, robot):
            self.reads += 1
            return start.copy() if self.reads <= 5 else closed.copy()
    robot, safety, clock = MockRobot(start), Safety(), FakeClock()
    row = deploy_bc.run_trial(policy, robot, safety, {"qc": {"perception_failed": False, "obstacle_bumped": False}},
                              tmp_path, {"condition": "none"}, go=True, steps=1, outcome="success",
                              clock=clock, sleep=clock.sleep, fk=LinearFK(), grasp_z_floor=enabled)
    assert row["grasp_z_floor"] is enabled and row["commands"] == 1
    assert row["grasp_floor_diagnostic_triggers"] == 1 and row["z_floor_triggers"] == int(enabled)
    records = [json.loads(line) for line in (tmp_path / "control.jsonl").read_text().splitlines()]
    check = next(r for r in records if r["phase"] == "z_floor")
    assert check["grasp_floor_enabled"] is enabled and check["grasp_floor_mm"] == 135
    assert check["floor_mm"] == (135 if enabled else 95)
    if not enabled:
        np.testing.assert_allclose(robot.sent[-1], requested, atol=1e-8)


def test_grasp_enforcement_cannot_be_enabled_without_global_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy_bc, "Policy", lambda *_: pytest.fail("Must validate before policy/hardware"))
    with pytest.raises(SystemExit):
        deploy_bc.main(["--checkpoint", "unused", "--out", str(tmp_path), "--condition", "none",
                        "--placement", "new", "--perception", "unused", "--no-z-floor", "--grasp-z-floor"])


def test_audit_cli_exports_every_frame_and_does_not_hide_disabled_latch_failures(tmp_path, monkeypatch):
    data = tmp_path / "data"
    folder = data / "ep_0001_none"
    folder.mkdir(parents=True)
    np.savez(folder / "lowdim.npz", state=trajectory(), t=np.arange(5)*.1)
    # A discarded folder may contain an extra nested copy; neither is counted.
    (data / "ep_0002_low_DISCARDED/ep_0002_low").mkdir(parents=True)
    episodes, excluded = audit_z_floor.load_raw_episodes(data, 1)
    assert len(episodes) == len(excluded) == 1 and episodes[0].meta_missing
    monkeypatch.setattr(audit_z_floor, "load_piper_fk", LinearFK)
    for enabled in (False, True):
        out = tmp_path / str(enabled)
        monkeypatch.setattr("sys.argv", ["audit_z_floor", "--data-root", str(data), "--out", str(out),
                                         "--expected-episodes", "1", *(["--grasp-z-floor"] if enabled else [])])
        with pytest.raises(SystemExit) as stop:
            audit_z_floor.main()
        assert stop.value.code == int(enabled)
        report = read_json(out / "report.json")
        assert report["pass"] is not enabled and report["grasp_floor_enabled"] is enabled
        assert not report["diagnostic_latch_alignment_pass"]
        assert report["total"]["grasp"]["trigger_frames"] == 2
        assert report["total"]["effective"]["trigger_frames"] == (2 if enabled else 0)
        assert len((out / "frames/ep_0001_none.csv").read_text().splitlines()) == 6
        assert (out / "episodes.csv").is_file() and (out / "REPORT.md").is_file()
