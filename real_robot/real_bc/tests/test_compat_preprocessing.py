"""Compatibility, deterministic runtime, and data-boundary regression checks."""
import ast
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from real_bc.config import TrainConfig
from real_bc.dataset import TrainingData, load_episodes, qc_reasons, trim_bounds
from real_bc.features import Normalizer
from real_bc.io_utils import read_json, write_json
from real_bc.perception_prep import assemble_perception
from real_bc.policy import Policy
from real_bc.runtime import configure_runtime
from real_bc.tests.synthetic import box_vertices, generate
from real_bc.train import train_one


def test_python310_syntax_and_no_new_stdlib_dependencies():
    root = Path(__file__).resolve().parents[1]
    forbidden = {"tomllib", "ExceptionGroup", "BaseExceptionGroup"}
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path), feature_version=(3, 10))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] not in forbidden for alias in node.names), path
            if isinstance(node, ast.ImportFrom):
                assert node.module != "tomllib", path
                if node.module in ("typing", "datetime", "builtins"):
                    assert all(alias.name not in forbidden | {"Self", "UTC"} for alias in node.names), path


@pytest.mark.parametrize("mha", [None, SimpleNamespace()])
def test_optional_fastpath_api_and_workspace_default(monkeypatch, mha):
    monkeypatch.setattr(torch.backends, "mha", mha, raising=False)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    result = configure_runtime()
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert result["mha_fastpath_control"].startswith("unavailable")


def test_cuda_env_validated_before_any_probe(monkeypatch):
    probes = []

    def available():
        probes.append(os.environ["CUBLAS_WORKSPACE_CONFIG"])
        return False  # no GPU calls in this test

    monkeypatch.setattr(torch.cuda, "is_available", available)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "bad")
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        configure_runtime("cuda:0")
    assert not probes
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        configure_runtime("cuda:0")
    assert probes == [":4096:8"]
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        configure_runtime("cuda:0")
    assert probes[-1] == ":16:8"


def held_trajectory():
    q = np.array([0.] * 7 + [.02, .04, .04, .04, .04, .06, .08] + [.08] * 6)
    state = np.zeros((len(q), 7), np.float32)
    state[:, 0], state[:, 6] = q, .02
    action = state.copy()
    action[:, :6] += .001
    return state, action, 1000 + np.arange(len(q)) / 30


def replace_lowdim(ep, state, action, timestamps):
    with np.load(ep / "lowdim.npz") as source:
        arrays = dict(source)
    arrays.update(state=state, action=action, t=timestamps,
                  cam_timestamp_ms=np.arange(len(state)) * 1000 / 30,
                  cam_frame_number=np.arange(len(state)))
    np.savez(ep / "lowdim.npz", **arrays)
    meta = read_json(ep / "meta.json")
    meta["n_frames"] = len(state)
    write_json(ep / "meta.json", meta)


def test_trim_edges_preserves_boundaries_interior_holds_and_chunk_masks(tmp_path):
    root = generate(tmp_path / "data")
    ep = root / "ep_0000_none"
    state, action, timestamps = held_trajectory()
    replace_lowdim(ep, state, action, timestamps)
    original = (ep / "lowdim.npz").read_bytes()
    config = TrainConfig(updates=2, threads=2, trim_min_frames=5)
    episodes, report = load_episodes(root, box_vertices(), config)
    trimmed = episodes[0]
    assert trimmed.trimming["start_index"] == 6 and trimmed.trimming["stop_index_exclusive"] == 14
    assert trimmed.trimming["removed_head_frames"] == trimmed.trimming["removed_tail_frames"] == 6
    np.testing.assert_array_equal(trimmed.state, state[6:14])
    np.testing.assert_array_equal(trimmed.action, action[6:14])
    np.testing.assert_array_equal(trimmed.timestamps, timestamps[6:14])
    assert np.count_nonzero(np.diff(trimmed.state[:, 0]) == 0) == 3  # interior hold kept
    assert (ep / "lowdim.npz").read_bytes() == original
    data = TrainingData(episodes, Normalizer.fit(episodes), config)
    assert data.lengths[0] == 8 and data.pads[7].tolist() == [False] + [True] * 14
    train_one(episodes, report, tmp_path / "runs", config)
    saved = torch.load(tmp_path / "runs/SG_seed17/final.pt", map_location="cpu", weights_only=True)
    assert saved["episodes"][0]["trimming"] == trimmed.trimming
    assert saved["config"]["trim_velocity_threshold_rad_s"] == .02
    np.testing.assert_allclose(saved["common_start_state"], np.median([e.state[0] for e in episodes], axis=0))
    assert saved["longest_demo_s"] == max(e.duration_s for e in episodes)


def test_trim_respects_gripper_commands_lag_threshold_and_short_holds():
    state, action, timestamps = held_trajectory()
    config = TrainConfig()
    gripper_action = action.copy()
    gripper_action[:7, 6] = np.linspace(.0, .02, 7)
    assert trim_bounds(state, gripper_action, timestamps, config)[0] == 0
    joint_action = action.copy()
    joint_action[:7, 1] = np.linspace(0, .1, 7)
    assert trim_bounds(state, joint_action, timestamps, config)[0] == 0
    # Only runs of at least the configured number of intervals are cropped.
    assert trim_bounds(state, action, timestamps, replace(config, trim_min_frames=7))[:2] == (0, 20)
    slow_time = 1000 + np.arange(len(state)) * 2.0
    with pytest.raises(ValueError, match="all_stationary"):
        trim_bounds(state, action, slow_time, config)
    assert trim_bounds(state, action, slow_time, replace(config, trim_velocity_threshold_rad_s=.005))[:2] == (6, 14)


def test_stationary_only_excluded_or_explicitly_retained(tmp_path):
    root = generate(tmp_path / "data")
    state = np.zeros((20, 7), np.float32)
    replace_lowdim(root / "ep_0000_none", state, state.copy(), np.arange(20) / 30)
    episodes, report = load_episodes(root, box_vertices())
    assert len(episodes) == 2 and "all_stationary" in report["excluded"][0]["reason"]
    episodes, report = load_episodes(root, box_vertices(), TrainConfig(trim_stationary=False))
    assert len(episodes) == 3 and not report["excluded"]
    assert episodes[0].trimming["kept_frames"] == 20


def test_bump_threshold_recomputes_old_qc_and_is_shared_with_perception(tmp_path):
    root = generate(tmp_path / "data")
    ep = root / "ep_0001_low"
    perception = read_json(ep / "perception.json")
    perception["T_obs_last"][0][3] += .015
    perception["qc"]["obstacle_bumped"] = True  # old 10 mm preprocessing flag
    write_json(ep / "perception.json", perception)
    assert len(load_episodes(root, box_vertices())[0]) == 2
    config = TrainConfig(obstacle_bump_threshold_m=.020)
    episodes, report = load_episodes(root, box_vertices(), config)
    assert len(episodes) == 3 and report["preprocessing"]["obstacle_bump_threshold_m"] == .020
    records = {name: {"pose": perception["T_" + name], "qc": {"failures": []}}
               for name in ("target", "obs_first", "obs_last")}
    assembled = assemble_perception(records, "low", box_vertices(), obstacle_bump_threshold_m=.020)
    assert assembled["obstacle_bump_threshold_m"] == .020 and not assembled["qc"]["obstacle_bumped"]
    assert assembled["obstacle_center_displacement_m"] == pytest.approx(.015)
    assert qc_reasons(assembled, obstacle_bump_threshold_m=.010, vertices=box_vertices()) == ["obstacle_bumped"]
    legacy = {"qc": {"perception_failed": False, "obstacle_bumped": True}}
    assert qc_reasons(legacy, obstacle_bump_threshold_m=.020) == ["obstacle_bumped"]


def test_preprocessing_cli_options_are_saved(tmp_path):
    root = generate(tmp_path / "data")
    state, action, timestamps = held_trajectory()
    replace_lowdim(root / "ep_0000_none", state, action, timestamps)
    result = subprocess.run([sys.executable, "-m", "real_bc.train", "--data-root", str(root),
        "--obstacle-mesh", str(root / "obstacle_vertices_m.npy"), "--out", str(tmp_path / "out"),
        "--check-data", "--trim-velocity-threshold", ".01", "--trim-gripper-velocity-threshold", ".001",
        "--trim-min-frames", "3", "--obstacle-bump-threshold-mm", "20"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = read_json(tmp_path / "out/dataset_report.json")
    assert report["preprocessing"] == {"trim_stationary": True, "trim_velocity_threshold_rad_s": .01,
        "trim_gripper_velocity_threshold_m_s": .001, "trim_min_frames": 3, "obstacle_bump_threshold_m": .020,
        "target_symmetry": "none"}
    assert report["used"][0]["trimming"]["kept_frames"] == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU unavailable; run on lab RTX 2080 Ti")
def test_cuda_deterministic_training_and_checkpoint_inference(tmp_path):
    config = TrainConfig(device="cuda:0", updates=3, threads=2)
    root = generate(tmp_path / "data")
    episodes, report = load_episodes(root, box_vertices(), config)
    first = train_one(episodes, report, tmp_path / "a", config)
    second = train_one(episodes, report, tmp_path / "b", config)
    assert first["final_parameter_hash"] == second["final_parameter_hash"]
    policy = Policy(tmp_path / "a/SG_seed17/final.pt", device="cuda:0")
    policy.begin_episode(read_json(episodes[0].path / "perception.json"), "none")
    a = policy.predict_chunk(episodes[0].state[0])
    b = policy.predict_chunk(episodes[0].state[0])
    np.testing.assert_array_equal(a, b)
    assert np.isfinite(a).all()
