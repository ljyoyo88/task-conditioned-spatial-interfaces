from dataclasses import replace
from itertools import product
import json

import numpy as np
import pytest
import torch

from real_bc import deploy_bc
from real_bc.calibrate_z_floor import calibrate_checkpoint
from real_bc.canonicalize_targets import prepare_dataset, summarize_rotations
from real_bc.config import TrainConfig
from real_bc.dataset import load_episodes
from real_bc.eval_summary import summarize
from real_bc.features import scene_from_perception, target_slot
from real_bc.io_utils import file_sha256, read_json, write_json
from real_bc.policy import Policy
from real_bc.target_symmetry import D2, D2_CAMERA, canonicalize_perception, canonicalize_target
from real_bc.tests.synthetic import ConstantFK, box_vertices, generate
from real_bc.tests.test_real_pipeline import FakeClock, MockRobot, TrackingSafety, checkpoint_fixture
from real_bc.train import train_one


def equivalent(pose, signs, center):
    c = np.eye(4)
    c[:3, 3] = center
    return pose @ c @ np.diag([*signs, 1]) @ np.linalg.inv(c)


def test_d2_orbit_unique_idempotent_center_preserving_including_chart_boundaries():
    rng = np.random.default_rng(17)
    rotations = [np.eye(3), np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])]
    rotations += [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(120)]
    center = np.array([.17, -.08, .045])
    corners = np.array(list(product((-.03, .03), (-.05, .05), (-.1, .1)))) + center
    for rotation in rotations:
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rotation, [.1, .02, .9]
        expected, _ = canonicalize_target(pose, center)
        for signs in D2.values():
            raw = equivalent(pose, signs, center)
            actual, audit = canonicalize_target(raw, center)
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
            np.testing.assert_allclose(canonicalize_target(actual, center)[0], actual, atol=1e-12, rtol=0)
            np.testing.assert_allclose(target_slot(actual, center)[:3], target_slot(raw, center)[:3], atol=1e-7)
            np.testing.assert_allclose(actual[:3, :3].T @ actual[:3, :3], np.eye(3), atol=1e-12)
            assert np.linalg.det(actual[:3, :3]) == pytest.approx(1)
            assert audit["z_toward_camera_projection"] >= 0 and audit["x_toward_camera_left_projection"] >= 0
            before = corners @ raw[:3, :3].T + raw[:3, 3]
            after = corners @ actual[:3, :3].T + actual[:3, 3]
            assert np.max(np.min(np.linalg.norm(before[:, None] - after[None], axis=2), axis=1)) < 1e-12


def test_perception_audit_idempotence_contract_and_no_policy_inputs():
    raw = {"T_target": np.eye(4).tolist(), "target_local_center_m": [.1, 0, 0]}
    result = canonicalize_perception(raw, D2_CAMERA)
    assert result["target_symmetry"]["group_element"] == "Ry_pi"
    assert "T_target_raw" not in raw  # caller's FP record is not mutated
    assert canonicalize_perception(result, D2_CAMERA) == result
    with pytest.raises(ValueError, match="feature contract"):
        scene_from_perception(result, "none")
    changed = {**raw, "policy_output": [999] * 7, "state": [-999] * 7, "outcome": "success"}
    np.testing.assert_array_equal(scene_from_perception(raw, "none", target_symmetry=D2_CAMERA).target,
                                  scene_from_perception(changed, "none", target_symmetry=D2_CAMERA).target)
    result["T_target"][0][3] += .01
    with pytest.raises(ValueError, match="saved raw pose"):
        canonicalize_perception(result, D2_CAMERA)
    bad = np.eye(4)
    bad[0, 0] = -1
    with pytest.raises(ValueError, match="proper rotation"):
        canonicalize_target(bad)


def source_fixture(tmp_path):
    root = generate(tmp_path / "source")
    for i, ep in enumerate(sorted(root.glob("ep_*"))):
        meta = read_json(ep / "meta.json")
        meta["action"] = "SYNTHETIC follower state at t+1 with time interpolation"
        write_json(ep / "meta.json", meta)
        perception = read_json(ep / "perception.json")
        perception["T_target"] = np.diag([*list(D2.values())[i], 1]).tolist()
        write_json(ep / "perception.json", perception)
    _, report = load_episodes(root, box_vertices())
    checkpoints = []
    for arm in ("S", "SG"):
        path = tmp_path / f"source_{arm}.pt"
        torch.save({"config": TrainConfig(arm=arm).to_dict(), "episodes": report["used"],
                    "obstacle_vertices_m": box_vertices().tolist()}, path)
        checkpoints.append(path)
    return root, checkpoints


def test_derived_data_hash_verification_and_paired_training_calibration(tmp_path):
    source, checkpoints = source_fixture(tmp_path)
    out = tmp_path / "v3"
    report = prepare_dataset(source, out, checkpoints, expected_episodes=3)
    assert report["statistics"]["all"]["after"] == {"-/+/-": 3}
    assert report["source_training_hashes_verified"]
    for ep in out.glob("ep_*"):
        for name in ("lowdim.npz", "meta.json"):
            assert file_sha256(ep / name) == file_sha256(source / ep.name / name)
        assert file_sha256(ep / "perception_raw.json") == file_sha256(source / ep.name / "perception.json")
    config = TrainConfig(updates=2, target_symmetry=D2_CAMERA)
    episodes, data_report = load_episodes(out, box_vertices(), config)
    results = []
    for arm in ("S", "SG"):
        results.append(train_one(episodes, data_report, tmp_path / "runs", replace(config, arm=arm)))
        final = tmp_path / f"runs/{arm}_seed17/final.pt"
        calibrated = final.with_name("final_z_floor.pt")
        calibration = calibrate_checkpoint(final, out, calibrated, fk=ConstantFK())
        assert calibration["min_flange_z_mm"] == 250
        policy = Policy(calibrated)
        assert policy.target_symmetry == D2_CAMERA and not policy.practice_only
        for ep in episodes:
            policy.begin_episode(read_json(source / ep.path.name / "perception.json"), ep.condition)
            np.testing.assert_array_equal(policy.scene.target, ep.scene.target)
            np.testing.assert_array_equal(policy.scene.obstacle, ep.scene.obstacle)
        with pytest.raises(ValueError, match="differ"):
            calibrate_checkpoint(final, source, final.with_name("bad.pt"), fk=ConstantFK())
    assert results[0]["initial_parameter_hash"] == results[1]["initial_parameter_hash"]
    assert results[0]["sampler_sequence_sha256"] == results[1]["sampler_sequence_sha256"]
    with pytest.raises(FileExistsError):
        prepare_dataset(source, out, checkpoints, expected_episodes=3)


def test_changed_source_hash_rejected_before_creating_output(tmp_path):
    source, checkpoints = source_fixture(tmp_path)
    path = source / "ep_0000_none/meta.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="hashes"):
        prepare_dataset(source, tmp_path / "bad", checkpoints, expected_episodes=3)
    assert not (tmp_path / "bad").exists()


def test_v2_override_and_full_go_path_with_mock_robot_keep_control_settings(tmp_path, monkeypatch, assumed_gate_for_unrelated_test):
    root, checkpoint = checkpoint_fixture(tmp_path)
    # Truly legacy file has no new configuration key.
    saved = torch.load(checkpoint, weights_only=True)
    del saved["config"]["target_symmetry"]
    torch.save(saved, checkpoint)
    legacy = Policy(checkpoint)
    assert legacy.target_symmetry == "none" and legacy.practice_only
    perception = read_json(root / "ep_0001_low/perception.json")
    perception["frames"] = {}  # Mock capture has no image overlays to review.
    interfaces = tmp_path / "interfaces.json"
    write_json(interfaces, {})
    boxes = tmp_path / "boxes.json"
    write_json(boxes, {})
    monkeypatch.setattr(deploy_bc, "initialize_scene", lambda *a, **k: perception)
    robot, safety, clock = MockRobot(saved["common_start_state"]), TrackingSafety(), FakeClock()
    monkeypatch.setattr(deploy_bc, "load_live_robot", lambda _: (robot, safety))
    monkeypatch.setattr(deploy_bc, "EnterAbort", lambda: lambda: False)
    monkeypatch.setattr(deploy_bc, "prompt_outcome", lambda: "miss_grasp")
    monkeypatch.setattr(deploy_bc, "annotate_trial", lambda row, path: row)
    monkeypatch.setattr("builtins.input", lambda *a: "y")
    original = deploy_bc.run_trial

    def short_mock(*args, **kwargs):
        kwargs.update(steps=4, clock=clock, sleep=clock.sleep)
        return original(*args, **kwargs)

    monkeypatch.setattr(deploy_bc, "run_trial", short_mock)
    output = tmp_path / "practice/trial_001"
    deploy_bc.main(["--checkpoint", str(checkpoint), "--out", str(output), "--go",
                    "--condition", "low", "--placement", "1", "--interfaces", str(interfaces),
                    "--boxes", str(boxes), "--target-mesh", "unused", "--obstacle-mesh", "unused",
                    "--perception-gate", str(assumed_gate_for_unrelated_test),
                    "--target-symmetry", D2_CAMERA, "--temporal-ensemble", "--ensemble-m", ".1",
                    "--z-floor", "--no-grasp-z-floor", "--floor-margin-mm", "5", "--abort-rad", ".25"])
    row = read_json(output / "trial.json")
    assert row["commands"] == 4 and row["practice_only"] and row["target_symmetry_override"]
    assert row["temporal_ensemble"] and row["ensemble_m"] == .1 and row["abort_rad"] == .25
    assert row["z_floor"] and not row["grasp_z_floor"] and row["floor_margin_mm"] == 5
    assert row["poses"]["T_target_raw"] == perception["T_target"]
    assert row["poses"]["T_target"] == canonicalize_perception(perception, D2_CAMERA)["T_target"]
    assert safety.shutdowns == 1 and len(robot.sent) == 5
    logs = [json.loads(line) for line in (output / "control.jsonl").read_text().splitlines()]
    predictions = [row for row in logs if row["phase"] == "prediction"]
    assert len(predictions) == 4 and np.asarray(predictions[-1]["raw_chunk"]).shape == (15, 7)
    result = summarize([row])
    assert result["attempts"] == 0 and result["practice_runs_excluded"] == 1


def test_saved_36_pose_audit_collapses_branches_without_changing_centres():
    from pathlib import Path
    source = Path(__file__).parents[1] / "verification/practice_1031_trial001_analysis/statistics.json"
    data = read_json(source)
    rows = [{**row, "perception": {"T_target": row["T_target"],
                                    "target_local_center_m": row["local_center"]}}
            for row in data["per_episode_geometry"]]
    stats = summarize_rotations(rows)
    assert stats["all"]["before"] == {"-/+/-": 27, "+/-/-": 8, "+/+/+": 1}
    assert stats["all"]["after"] == {"-/+/-": 36}
    assert stats["all"]["applied_group"] == {"I": 27, "Rz_pi": 8, "Ry_pi": 1}
    for row in stats["episodes"]:
        np.testing.assert_array_equal(np.asarray(row["T_target"])[:3, 3], np.asarray(row["T_target_raw"])[:3, 3])
